# prints psi per feature for a dataset: python -m evaluator.explain
import argparse
import io
import os

import numpy as np
import pandas as pd

from evaluator.baseline import load_baseline, make_s3, parse_s3_uri
from evaluator.drift import DriftReport, check_drift


# parse cli args
def parse_args():
    p = argparse.ArgumentParser(description="PSI per feature against the champion")
    p.add_argument("--uri", default="s3://datasets/incoming/latest.parquet")
    p.add_argument("--rows", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--min-drifted", type=int, default=3)
    return p.parse_args()


# read the last rows of a parquet dataset as feature arrays
def read_window(s3, uri: str, rows: int, features: list[str]) -> dict[str, np.ndarray]:
    bucket, key = parse_s3_uri(uri)
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    # arrow threads may abort the process with 134 on a quick exit
    df = pd.read_parquet(io.BytesIO(body), use_threads=False).tail(rows)
    return {f: df[f].to_numpy() for f in features}


# build table lines, highest psi first
def format_table(report: DriftReport) -> list[str]:
    lines = [f"{'feature':<10}{'psi':>8}  drift"]
    ranked = sorted(report.psi_by_feature.items(), key=lambda kv: kv[1], reverse=True)
    for f, psi in ranked:
        mark = "yes" if f in report.drifted_features else ""
        lines.append(f"{f:<10}{psi:>8.3f}  {mark}".rstrip())
    return lines


# compare a dataset with the champion's baseline and print the verdict
def main() -> None:
    args = parse_args()
    s3 = make_s3(
        os.environ.get("S3_ENDPOINT", "http://localhost:9000"),
        os.environ["S3_ACCESS_KEY"],
        os.environ["S3_SECRET_KEY"],
    )
    run_id, baseline = load_baseline(s3, os.environ.get("MODELS_BUCKET", "models"))
    window = read_window(s3, args.uri, args.rows, list(baseline["features"]))
    report = check_drift(window, baseline, args.threshold, args.min_drifted)

    print(f"champion {run_id}, last {args.rows} rows of {args.uri}")
    print("\n".join(format_table(report)))
    verdict = "DRIFT" if report.is_drift else "ok"
    print(
        f"drifted {len(report.drifted_features)}, need {args.min_drifted}: "
        f"{verdict}, score {report.drift_score:.3f}"
    )


if __name__ == "__main__":
    main()
