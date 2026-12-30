# drift-evaluator

FastAPI service. Keeps a sliding window of the last `WINDOW_SIZE` requests (sent by model-api), computes PSI per feature against the baseline of the current champion every `CHECK_INTERVAL` seconds and publishes a CloudEvent `mlops.drift.detected` to NATS JetStream when drift is confirmed by two checks in a row. After an event is published it stays silent for `COOLDOWN_SEC`. If NATS is down, the same event is retried every cycle and the silence starts only when it gets through.

On startup it reads `models/current.json` -> `baseline_uri` -> `baseline_stats.json`. If the baseline or NATS is unavailable the process exits with a JSON error line (`baseline_load_failed` / `nats_connect_failed`) and Kubernetes restarts it. The stream `MLOPS` must exist (`scripts/nats_dev_setup.py` or the `nats-init` Job).

## Env

| Variable | Default | Comment |
|---|---|---|
| `S3_ENDPOINT` | - (required) | with scheme, `http://minio:9000` |
| `S3_ACCESS_KEY` | - (required) | from Secret |
| `S3_SECRET_KEY` | - (required) | from Secret |
| `MODELS_BUCKET` | `models` | bucket with `current.json` |
| `NATS_URL` | `nats://localhost:4222` | |
| `WINDOW_SIZE` | `500` | window length |
| `MIN_SAMPLES` | `200` | no checks until the window has this many rows |
| `CHECK_INTERVAL` | `15` | seconds between checks |
| `PSI_THRESHOLD` | `0.2` | feature is drifted if PSI > threshold |
| `MIN_DRIFTED_FEATURES` | `3` | drift if at least this many features drifted |
| `COOLDOWN_SEC` | `300` | silence after an event |
| `DATASET_URI` | `s3://datasets/incoming/latest.parquet` | goes into the event as `data.dataset_uri` |

## Endpoints

Port 8080.

| Endpoint | |
|---|---|
| `POST /ingest` | `{"features": [10 floats]}` returns 202, 422 on bad length, NaN or Infinity |
| `GET /status` | `{"state", "window_fill", "last_psi", "drifted_features", "cooldown_remaining_sec", "baseline_run_id"}` |

States: `WARMUP` -> `OK` -> `SUSPECTED` -> `CONFIRMED` -> `COOLDOWN`.

## Build and run

```bash
docker build -t selfheal/drift-evaluator:0.1.0 services/drift-evaluator

docker run -d --name drift-evaluator --network selfheal -p 8080:8080 \
  -e S3_ENDPOINT=http://minio-dev:9000 -e S3_ACCESS_KEY=... -e S3_SECRET_KEY=... \
  -e NATS_URL=nats://nats-dev:4222 \
  selfheal/drift-evaluator:0.1.0

curl -s localhost:8080/status
```

Tests run without MinIO and NATS:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Notes

- the window lives in memory: a pod restart means a new warmup
- the window is not shared between replicas, run exactly one
- runs as uid 10001
- logs are one JSON object per line, one `drift_check` line per check
