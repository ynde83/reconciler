import io
import json
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "scripts"))

from datagen import generate

from trainer.main import run, upload_checked

RUN = "runs/run-0002"


# fake s3 keeping bytes in memory and the order of uploads
class FakeS3:
    def __init__(self, objects=None, truncate=False):
        self.objects = dict(objects or {})
        self.truncate = truncate
        self.puts = []

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[(Bucket, Key)] = Body[:-1] if self.truncate else Body
        self.puts.append(Key)

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def json(self, key):
        return json.loads(self.objects[("models", key)])


# parquet bytes of a generated dataframe
def parquet(df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


# s3 with base and incoming datasets
def datasets():
    return {
        ("datasets", "base/train.parquet"): parquet(generate(5000, seed=42)),
        ("datasets", "incoming/latest.parquet"): parquet(
            generate(3000, shift=1.5, concept="v2", seed=7)
        ),
    }


# trainer config for one run
def cfg(run_id, dataset, bootstrap):
    return {
        "run_id": run_id,
        "dataset_uri": f"s3://datasets/{dataset}",
        "models_bucket": "models",
        "bootstrap": bootstrap,
        "seed": 42,
        "base_dataset_uri": "s3://datasets/base/train.parquet",
        "base_fraction": 0.3,
    }


def test_upload_checked_detects_size_mismatch():
    with pytest.raises(RuntimeError):
        upload_checked(FakeS3(truncate=True), "models", "x.json", b"{}")


def test_bootstrap_writes_pointer_and_metrics_last():
    s3 = FakeS3(datasets())
    run(cfg("run-0001", "base/train.parquet", True), s3)
    assert s3.puts[2] == "runs/run-0001/metrics.json"
    assert s3.puts[-1] == "current.json"
    assert s3.json("current.json")["run_id"] == "run-0001"
    assert s3.json("runs/run-0001/metrics.json")["champion_run_id"] is None


def test_bootstrap_refused_when_champion_exists():
    s3 = FakeS3(datasets())
    run(cfg("run-0001", "base/train.parquet", True), s3)
    with pytest.raises(RuntimeError):
        run(cfg("run-0009", "base/train.parquet", True), s3)
    assert s3.json("current.json")["run_id"] == "run-0001"


def test_bootstrap_rerun_repairs_missing_pointer():
    s3 = FakeS3(datasets())
    run(cfg("run-0001", "base/train.parquet", True), s3)
    del s3.objects[("models", "current.json")]
    run(cfg("run-0001", "base/train.parquet", True), s3)
    assert s3.json("current.json")["run_id"] == "run-0001"


def test_normal_run_keeps_pointer_and_records_champion():
    s3 = FakeS3(datasets())
    run(cfg("run-0001", "base/train.parquet", True), s3)
    run(cfg("run-0002", "incoming/latest.parquet", False), s3)
    metrics = s3.json(f"{RUN}/metrics.json")
    assert s3.json("current.json")["run_id"] == "run-0001"
    assert metrics["champion_run_id"] == "run-0001"
    assert metrics["candidate"] >= metrics["champion"] + 0.02
