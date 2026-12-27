# drift for the demo: labeled rows for retraining and traffic from one distribution
import argparse
import io
import json
import os

import boto3
import joblib
from botocore.config import Config
from datagen import DRIFT_CONCEPT, DRIFT_SHIFT, FEATURE_NAMES, generate
from sklearn.metrics import f1_score
from traffic_generator import make_rows, run

DATASETS_BUCKET = "datasets"
MODELS_BUCKET = "models"
INCOMING_KEY = "incoming/latest.parquet"
GATE_F1 = 0.80


# parse cli args
def parse_args():
    p = argparse.ArgumentParser(description="Simulate drift for the demo")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--traffic", action="store_true")
    p.add_argument("--target", default="http://localhost:8000")
    p.add_argument("--rps", type=float, default=10)
    p.add_argument("--duration", type=int, default=120)
    return p.parse_args()


# create s3 client, keys only from env
def make_s3():
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )


# upload labeled rows as the incoming dataset, return its uri
def upload_incoming(s3, df) -> str:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    s3.put_object(Bucket=DATASETS_BUCKET, Key=INCOMING_KEY, Body=buf.getvalue())
    return f"s3://{DATASETS_BUCKET}/{INCOMING_KEY}"


# load the model from current.json, return it with run_id
def load_current_model(s3, bucket: str) -> tuple:
    current = json.loads(
        s3.get_object(Bucket=bucket, Key="current.json")["Body"].read()
    )
    model_bucket, model_key = current["model_uri"].removeprefix("s3://").split("/", 1)
    body = s3.get_object(Bucket=model_bucket, Key=model_key)["Body"].read()
    return joblib.load(io.BytesIO(body)), current["run_id"]


# f1 of the model on labeled rows
def score(model, df) -> float:
    return float(f1_score(df["y"], model.predict(df[FEATURE_NAMES])))


# upload drifted rows, score the champion on them, then send traffic if asked
def main():
    args = parse_args()
    s3 = make_s3()

    # load the champion first: without it nothing must be overwritten
    model, run_id = load_current_model(s3, MODELS_BUCKET)

    df = generate(args.n, shift=DRIFT_SHIFT, concept=DRIFT_CONCEPT, seed=args.seed)
    uri = upload_incoming(s3, df)
    print(f"uploaded {len(df)} rows -> {uri}", flush=True)

    f1 = score(model, df)
    print(f"before: run_id={run_id} f1={f1:.3f}", flush=True)
    if f1 >= GATE_F1:
        print(
            f"warning: f1 >= {GATE_F1:.2f}, the champion is already trained on "
            "this drift, the demo will show nothing",
            flush=True,
        )

    if args.traffic:
        n = int(args.rps * args.duration)
        # another seed, so traffic does not repeat the training rows
        rows = make_rows(n, "shift", args.seed + 1)
        print(f"sending {n} drifted requests to {args.target}", flush=True)
        run(rows, args.target, args.rps)


if __name__ == "__main__":
    main()
