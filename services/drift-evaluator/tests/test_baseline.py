import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluator.baseline import load_baseline, parse_s3_uri


# fake s3 serving stored json
class FakeS3:
    def __init__(self, objects: dict):
        self.objects = objects

    # return a stored object as a body stream
    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(json.dumps(self.objects[(Bucket, Key)]).encode())}


def test_load_baseline_follows_pointer():
    s3 = FakeS3(
        {
            ("models", "current.json"): {
                "run_id": "run-0001",
                "baseline_uri": "s3://models/runs/run-0001/baseline_stats.json",
            },
            ("models", "runs/run-0001/baseline_stats.json"): {"features": {"f0": {}}},
        }
    )
    run_id, baseline = load_baseline(s3)
    assert run_id == "run-0001"
    assert "f0" in baseline["features"]


def test_load_baseline_rejects_bad_file():
    s3 = FakeS3(
        {
            ("models", "current.json"): {
                "run_id": "r",
                "baseline_uri": "s3://models/b.json",
            },
            ("models", "b.json"): {},
        }
    )
    with pytest.raises(ValueError):
        load_baseline(s3)


def test_parse_s3_uri_errors():
    with pytest.raises(ValueError):
        parse_s3_uri("http://x/y")
    with pytest.raises(ValueError):
        parse_s3_uri("s3://bucket")
