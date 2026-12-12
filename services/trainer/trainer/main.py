import io
import json
import os
import sys
import time
import traceback
from datetime import UTC, datetime

import boto3
import joblib
import pandas as pd
from botocore.config import Config
from botocore.exceptions import ClientError

from trainer.train import train

REQUIRED = ["RUN_ID", "DATASET_URI", "S3_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY"]


# print one json log line
def log(level: str, msg: str, **fields) -> None:
    record = {
        "time": datetime.now(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "level": level,
        "service": "trainer",
        "msg": msg,
        **fields,
    }
    print(json.dumps(record), flush=True)


# return current utc time with z suffix
def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# split s3 uri into bucket and key
def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"bad s3 uri, expected s3:// : {uri}")

    rest = uri.removeprefix("s3://")

    if "/" not in rest:
        raise ValueError(f"no key in s3 uri: {uri}")

    bucket, key = rest.split("/", 1)
    if not bucket or not key:
        raise ValueError(f"empty bucket or key in s3 uri: {uri}")
    return bucket, key


# read env into config, fail on missing vars
def load_config() -> dict:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing env: {missing}")
    return {
        "run_id": os.environ["RUN_ID"],
        "dataset_uri": os.environ["DATASET_URI"],
        "s3_endpoint": os.environ["S3_ENDPOINT"],
        "s3_access_key": os.environ["S3_ACCESS_KEY"],
        "s3_secret_key": os.environ["S3_SECRET_KEY"],
        "models_bucket": os.environ.get("MODELS_BUCKET", "models"),
        "bootstrap": os.environ.get("BOOTSTRAP", "false").lower() == "true",
        "seed": int(os.environ.get("SEED", "42")),
        "base_dataset_uri": os.environ.get(
            "BASE_DATASET_URI", "s3://datasets/base/train.parquet"
        ),
        "base_fraction": float(os.environ.get("BASE_FRACTION", "0.3")),
    }


# create s3 client for minio
def make_s3(cfg: dict):
    return boto3.client(
        "s3",
        endpoint_url=cfg["s3_endpoint"],
        aws_access_key_id=cfg["s3_access_key"],
        aws_secret_access_key=cfg["s3_secret_key"],
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )


# check if an s3 object exists
def object_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


# upload bytes and check the stored size matches
def upload_checked(
    s3,
    bucket: str,
    key: str,
    body: bytes,
    content_type: str = "application/octet-stream",
) -> None:
    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType=content_type)
    size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
    if size != len(body):
        raise RuntimeError(f"size mismatch for {key}: sent {len(body)}, stored {size}")


# upload a dict as json
def put_json(s3, bucket: str, key: str, data: dict) -> None:
    upload_checked(
        s3, bucket, key, json.dumps(data, indent=2).encode(), "application/json"
    )


# point current.json at this run
def write_pointer(s3, bucket: str, run_id: str) -> None:
    prefix = f"runs/{run_id}"
    put_json(
        s3,
        bucket,
        "current.json",
        {
            "run_id": run_id,
            "model_uri": f"s3://{bucket}/{prefix}/model.joblib",
            "baseline_uri": f"s3://{bucket}/{prefix}/baseline_stats.json",
            "updated_at": now_utc(),
        },
    )
    log("INFO", "current_pointer_written", run_id=run_id)


# run_id from current.json, none if there is no champion yet
def current_run_id(s3, bucket: str):
    if not object_exists(s3, bucket, "current.json"):
        return None
    body = s3.get_object(Bucket=bucket, Key="current.json")["Body"].read()
    return json.loads(body)["run_id"]


# download parquet into a dataframe
def read_parquet(s3, uri: str) -> pd.DataFrame:
    bucket, key = parse_s3_uri(uri)
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pd.read_parquet(io.BytesIO(body))


# load the champion model from current.json, none if missing
def load_champion(s3, bucket: str):
    if not object_exists(s3, bucket, "current.json"):
        return None, None
    current = json.loads(
        s3.get_object(Bucket=bucket, Key="current.json")["Body"].read()
    )
    model_bucket, model_key = parse_s3_uri(current["model_uri"])
    body = s3.get_object(Bucket=model_bucket, Key=model_key)["Body"].read()
    return joblib.load(io.BytesIO(body)), current["run_id"]


# train one run and upload artifacts, metrics last
def run(cfg: dict, s3) -> None:
    run_id = cfg["run_id"]
    bucket = cfg["models_bucket"]
    prefix = f"runs/{run_id}"

    # bootstrap must not replace a champion picked by the gate
    if cfg["bootstrap"]:
        existing = current_run_id(s3, bucket)
        if existing is not None and existing != run_id:
            raise RuntimeError(f"bootstrap refused: current.json points to {existing}")

    if object_exists(s3, bucket, f"{prefix}/metrics.json"):
        # finish a bootstrap that crashed after metrics.json
        if cfg["bootstrap"] and not object_exists(s3, bucket, "current.json"):
            write_pointer(s3, bucket, run_id)
        log("INFO", "run_already_completed", run_id=run_id)
        return

    started = time.monotonic()

    df = read_parquet(s3, cfg["dataset_uri"])
    log("INFO", "dataset_loaded", run_id=run_id, rows=len(df))

    # bootstrap trains on the base data alone, there is no champion yet
    if cfg["bootstrap"]:
        base_df, champion, champion_run_id = None, None, None
    else:
        base_df = read_parquet(s3, cfg["base_dataset_uri"])
        champion, champion_run_id = load_champion(s3, bucket)
        log("INFO", "champion_loaded", run_id=run_id, champion_run_id=champion_run_id)

    model, metrics, baseline = train(
        df,
        seed=cfg["seed"],
        base_df=base_df,
        base_fraction=cfg["base_fraction"],
        champion=champion,
    )
    log(
        "INFO",
        "metrics_computed",
        run_id=run_id,
        candidate=metrics["candidate"],
        champion=metrics["champion"],
    )

    buf = io.BytesIO()
    joblib.dump(model, buf)
    upload_checked(s3, bucket, f"{prefix}/model.joblib", buf.getvalue())
    put_json(s3, bucket, f"{prefix}/baseline_stats.json", baseline)

    metrics.update(
        {
            "run_id": run_id,
            "champion_run_id": champion_run_id,
            "trained_on": cfg["dataset_uri"],
            "duration_sec": round(time.monotonic() - started, 1),
            "finished_at": now_utc(),
        }
    )
    put_json(s3, bucket, f"{prefix}/metrics.json", metrics)
    log("INFO", "artifacts_uploaded", run_id=run_id, prefix=f"s3://{bucket}/{prefix}/")

    if cfg["bootstrap"]:
        write_pointer(s3, bucket, run_id)


# run the trainer, exit 1 on any error
def main() -> int:
    try:
        cfg = load_config()
        log(
            "INFO",
            "trainer_start",
            run_id=cfg["run_id"],
            dataset_uri=cfg["dataset_uri"],
            bootstrap=cfg["bootstrap"],
            seed=cfg["seed"],
        )
        run(cfg, make_s3(cfg))
        log("INFO", "trainer_done", run_id=cfg["run_id"])
        return 0
    except Exception as e:  # noqa: BLE001
        log("ERROR", "trainer_failed", error=str(e), exc_info=traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
