# scripts

Helpers for local development and the demo. You run them by hand, they are not deployed.

| Script | What it does |
|---|---|
| `datagen.py` | Generates labeled rows (`f0`..`f9` and `y`), clean or drifted. The drift settings live here, the other scripts reuse them. Run directly, it saves a parquet file to disk |
| `upload_base.py` | Creates the `datasets` and `models` buckets, uploads the clean base dataset and a drifted incoming one |
| `simulate_drift.py` | Creates drift for the demo. Uploads labeled drifted rows to `s3://datasets/incoming/latest.parquet` and prints F1 of the current champion on them. With `--traffic` it also sends requests with the same drift to model-api |
| `traffic_generator.py` | Sends rows to model-api at a fixed rate and counts the responses. Normal rows by default, drifted with `--drift shift` |
| `nats_dev_setup.py` | Creates the `MLOPS` stream in NATS if it does not exist |

## Env

| Variable | Used by | Default |
|---|---|---|
| `S3_ACCESS_KEY` | `upload_base.py`, `simulate_drift.py` | none, required |
| `S3_SECRET_KEY` | `upload_base.py`, `simulate_drift.py` | none, required |
| `S3_ENDPOINT` | `upload_base.py`, `simulate_drift.py` | `http://localhost:9000` |
| `NATS_URL` | `nats_dev_setup.py` | `nats://localhost:4222` |

## Example

```bash
pip install -r scripts/requirements.txt
export S3_ACCESS_KEY=... S3_SECRET_KEY=...

# once: buckets and datasets, then train the first champion (see services/trainer/README.md)
python scripts/upload_base.py

# labeled data only
python scripts/simulate_drift.py

# labeled data and two minutes of drifted traffic
python scripts/simulate_drift.py --traffic --target http://localhost:8000
```

`simulate_drift.py` overwrites `incoming/latest.parquet` and prints the champion's score on it:

```
uploaded 3000 rows -> s3://datasets/incoming/latest.parquet
before: run_id=run-0001 f1=0.689
```

A champion trained on clean data gets about 0.69. If F1 is 0.80 or higher, the script warns that the champion has already learned this drift and the demo will show nothing.

## Repeat the demo

After a promotion the champion already knows this drift. To go back to the first one:

1. delete `current.json` from the `models` bucket
2. run the trainer with `BOOTSTRAP=true` and the old `RUN_ID` (`run-0001`), it only writes `current.json` back
3. restart drift-evaluator, it reads the baseline only on start

## What is simplified

In real life labels come late: first the model predicts, and the right answer is known hours or weeks later. Here there is no delay. The feedback is simulated by a ready dataset: the labeled rows are generated up front, with the same drift as the traffic but a different seed. So the demo shows how the system detects drift and retrains, not how long it would wait for labels.
