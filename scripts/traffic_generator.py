# fake clients for model-api: sends normal or drifted rows at a fixed rate
import argparse
import time
from collections import Counter

import httpx
from datagen import FEATURE_NAMES, generate

# same drift as datasets/incoming/latest.parquet
SHIFT = 1.5
CONCEPT = "v2"

REPORT_EVERY_SEC = 10


# parse cli args
def parse_args():
    p = argparse.ArgumentParser(description="Traffic generator for model-api")
    p.add_argument("--rps", type=float, default=5)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--target", default="http://localhost:8000")
    p.add_argument("--drift", choices=["shift", "none"], default="none")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# build n feature rows without y
def make_rows(n, drift, seed):
    # keyword args: the second positional arg of generate is shift
    if drift == "shift":
        df = generate(n, shift=SHIFT, concept=CONCEPT, seed=seed)
    else:
        df = generate(n, seed=seed)
    return df[FEATURE_NAMES].values.tolist()


# post rows to /predict at a fixed rate and count responses
def run(rows, target, rps):
    counts = Counter()
    start = time.monotonic()
    last_report = start

    with httpx.Client(timeout=2) as http:
        for i, row in enumerate(rows):
            # request i goes out at start + i / rps, request time included
            send_at = start + i / rps
            time.sleep(max(0.0, send_at - time.monotonic()))

            try:
                r = http.post(f"{target}/predict", json={"features": row})
                counts[f"{r.status_code // 100}xx"] += 1
            except httpx.HTTPError:
                counts["error"] += 1

            now = time.monotonic()
            if now - last_report >= REPORT_EVERY_SEC:
                print(dict(counts), flush=True)
                last_report = now

    print("done:", dict(counts), flush=True)
    return counts


# generate rows and send them to model-api
def main():
    args = parse_args()
    n = int(args.rps * args.duration)
    rows = make_rows(n, args.drift, args.seed)
    print(f"sending {n} requests to {args.target}, drift={args.drift}", flush=True)
    run(rows, args.target, args.rps)


if __name__ == "__main__":
    main()
