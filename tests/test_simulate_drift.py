import io
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simulate_drift
from datagen import DRIFT_CONCEPT, DRIFT_SHIFT, FEATURE_NAMES, generate
from traffic_generator import make_rows

N_BASE = 5000
N_DRIFT = 3000
SEED = 7
MAX_DRIFT_F1 = 0.75
INCOMING = ("datasets", "incoming/latest.parquet")


# fake s3 keeping bytes in memory
class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


# labeled rows with the demo drift
def drifted():
    return generate(N_DRIFT, shift=DRIFT_SHIFT, concept=DRIFT_CONCEPT, seed=SEED)


# model trained on clean data
def clean_model():
    df = generate(N_BASE)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(df[FEATURE_NAMES], df["y"])


# put a joblib dump into fake s3
def put_joblib(s3, bucket, key, obj):
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())


# point current.json at a model
def put_pointer(s3, run_id, model_uri):
    body = json.dumps({"run_id": run_id, "model_uri": model_uri}).encode()
    s3.put_object(Bucket="models", Key="current.json", Body=body)


def test_upload_incoming_writes_labeled_parquet():
    s3 = FakeS3()
    df = drifted()
    assert simulate_drift.upload_incoming(s3, df) == "s3://" + "/".join(INCOMING)
    stored = pd.read_parquet(io.BytesIO(s3.objects[INCOMING]))
    assert "y" in stored
    pd.testing.assert_frame_equal(stored, df)


def test_labeled_rows_match_drifted_traffic(monkeypatch):
    s3 = FakeS3()
    put_joblib(s3, "models", "runs/run-0001/model.joblib", clean_model())
    put_pointer(s3, "run-0001", "s3://models/runs/run-0001/model.joblib")
    monkeypatch.setattr(simulate_drift, "make_s3", lambda: s3)
    argv = ["simulate_drift.py", "--n", str(N_DRIFT), "--seed", str(SEED)]
    monkeypatch.setattr(sys, "argv", argv)
    simulate_drift.main()
    labeled = pd.read_parquet(io.BytesIO(s3.objects[INCOMING]))
    pd.testing.assert_frame_equal(labeled, drifted())
    assert labeled[FEATURE_NAMES].values.tolist() == make_rows(N_DRIFT, "shift", SEED)


def test_load_current_model_follows_model_uri():
    s3 = FakeS3()
    put_joblib(s3, "models", "runs/run-0002/model.joblib", "decoy")
    put_joblib(s3, "archive", "v2/model.joblib", "champion")
    put_pointer(s3, "run-0002", "s3://archive/v2/model.joblib")
    loaded = simulate_drift.load_current_model(s3, "models")
    assert loaded == ("champion", "run-0002")


def test_clean_model_scores_low_on_drift():
    assert simulate_drift.score(clean_model(), drifted()) < MAX_DRIFT_F1


def test_no_champion_leaves_incoming_untouched(monkeypatch):
    s3 = FakeS3()
    monkeypatch.setattr(simulate_drift, "make_s3", lambda: s3)
    monkeypatch.setattr(sys, "argv", ["simulate_drift.py"])
    with pytest.raises(KeyError):
        simulate_drift.main()
    assert s3.objects == {}


def test_traffic_is_drifted_with_another_seed(monkeypatch):
    s3 = FakeS3()
    put_joblib(s3, "models", "runs/run-0001/model.joblib", clean_model())
    put_pointer(s3, "run-0001", "s3://models/runs/run-0001/model.joblib")
    sent = []
    monkeypatch.setattr(simulate_drift, "make_s3", lambda: s3)
    monkeypatch.setattr(simulate_drift, "run", lambda rows, *args: sent.extend(rows))
    argv = ["simulate_drift.py", "--traffic", "--rps", "10", "--duration", "5"]
    monkeypatch.setattr(sys, "argv", argv)
    simulate_drift.main()
    assert sent == make_rows(50, "shift", SEED + 1)
