import io
import json
import sys
from pathlib import Path

import joblib
from botocore.exceptions import ClientError

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "scripts"))

from datagen import generate
from trainer.main import load_champion
from trainer.train import FEATURES, mix_datasets, train

BASE = generate(5000, seed=42)
NEW = generate(3000, shift=1.5, concept="v2", seed=7)


# fake s3 with head and get
class FakeS3:
    def __init__(self, objects):
        self.objects = objects

    # raise 404 for missing keys
    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    # return stored bytes as a body stream
    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def test_mix_keeps_new_and_adds_base_share():
    mixed = mix_datasets(NEW, BASE, 0.3, seed=42)
    assert len(mixed) == 3000 + 1500
    assert mixed["is_new"].sum() == 3000


def test_no_champion_gives_null():
    _, metrics, _ = train(BASE)
    assert metrics["champion"] is None


def test_candidate_beats_champion_on_drift():
    champion, _, _ = train(BASE)
    _, metrics, _ = train(NEW, base_df=BASE, champion=champion)
    assert metrics["candidate"] >= 0.80
    assert metrics["candidate"] >= metrics["champion"] + 0.02


def test_same_seed_same_metrics():
    champion, _, _ = train(BASE)
    _, m1, _ = train(NEW, seed=42, base_df=BASE, champion=champion)
    _, m2, _ = train(NEW, seed=42, base_df=BASE, champion=champion)
    assert m1 == m2


def test_baseline_from_new_rows_only():
    _, _, baseline = train(NEW, base_df=BASE)
    # f3 is shifted by +1.5 in new data, base rows would pull the median towards 0
    f3_median_edge = baseline["features"]["f3"]["edges"][4]
    assert f3_median_edge > 1.2


def test_load_champion_missing():
    assert load_champion(FakeS3({}), "models") == (None, None)


def test_load_champion_present():
    model, _, _ = train(BASE)
    buf = io.BytesIO()
    joblib.dump(model, buf)
    current = {
        "run_id": "run-0001",
        "model_uri": "s3://models/runs/run-0001/model.joblib",
    }
    s3 = FakeS3(
        {
            ("models", "current.json"): json.dumps(current).encode(),
            ("models", "runs/run-0001/model.joblib"): buf.getvalue(),
        }
    )
    loaded, run_id = load_champion(s3, "models")
    assert run_id == "run-0001"
    assert list(loaded.predict(BASE[FEATURES].head(5))) == list(
        model.predict(BASE[FEATURES].head(5))
    )
