import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "scripts"))

from datagen import FEATURE_NAMES, generate
from evaluator.drift import DriftReport
from evaluator.explain import format_table, read_window

URI = "s3://datasets/incoming/latest.parquet"
REPORT = DriftReport({"f0": 0.02, "f3": 1.5, "f7": 0.9}, ["f3", "f7"], 1.2, False)


# fake s3 serving one parquet file
class FakeS3:
    def __init__(self, df):
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.objects = {("datasets", "incoming/latest.parquet"): buf.getvalue()}

    # return the stored bytes as a body stream
    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def test_window_is_the_last_rows():
    df = generate(1000, seed=1)
    window = read_window(FakeS3(df), URI, 200, FEATURE_NAMES)
    assert list(window) == FEATURE_NAMES
    assert window["f0"].tolist() == df["f0"].tolist()[-200:]


def test_table_is_sorted_by_psi():
    names = [line.split()[0] for line in format_table(REPORT)]
    assert names == ["feature", "f3", "f7", "f0"]


def test_table_marks_drifted_features():
    marked = [line.split()[0] for line in format_table(REPORT) if line.endswith("yes")]
    assert marked == ["f3", "f7"]
