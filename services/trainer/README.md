# trainer

Batch job. Reads a parquet dataset from S3, trains the model, uploads artifacts to MinIO and exits. In k8s it runs as a Job.

## Env

| Variable | Required | Default | Comment |
|---|---|---|---|
| `RUN_ID` | yes | | set by the controller |
| `DATASET_URI` | yes | | `s3://bucket/key.parquet` |
| `S3_ENDPOINT` | yes | | with scheme, `http://minio:9000` |
| `S3_ACCESS_KEY` | yes | | from Secret |
| `S3_SECRET_KEY` | yes | | from Secret |
| `MODELS_BUCKET` | no | `models` | |
| `BOOTSTRAP` | no | `false` | first run only: trains on `DATASET_URI` alone and writes `models/current.json`. Refused if `current.json` already points to another run |
| `SEED` | no | `42` | |
| `BASE_DATASET_URI` | no | `s3://datasets/base/train.parquet` | old data mixed into training, not used with `BOOTSTRAP=true` |
| `BASE_FRACTION` | no | `0.3` | share of `BASE_DATASET_URI` rows added to the new data |
| `FAIL_INJECT` | no | empty | failure test: `exception`, `badmodel` or `slow`. Any other value, or any value with `BOOTSTRAP=true`, is a config error |
| `FAIL_SLOW_SEC` | no | `600` | seconds to sleep before training when `FAIL_INJECT=slow` |

`FAIL_INJECT` modes:

- `exception`: raises right after `dataset_loaded`, nothing is uploaded, exit 1.
- `badmodel`: labels of the new rows are shuffled and inverted before training, so F1 is far below 0.80 (about 0.2). Artifacts are written and exit is 0, rejecting the model is the gate's job. The holdout labels are corrupted too, so the champion F1 in `metrics.json` is also wrong in this mode (about 0.4 instead of 0.7). Use it only to test the reject path.
- `slow`: sleeps `FAIL_SLOW_SEC` before training, to hit `activeDeadlineSeconds` of the Job.

Use a new `RUN_ID` for every failure test, otherwise a finished run only logs `run_already_completed` and exits 0.

## Output

Artifacts go to `s3://<MODELS_BUCKET>/runs/<RUN_ID>/`:

- `model.joblib`
- `baseline_stats.json`
- `metrics.json`, uploaded last. If it exists, the run is complete.

Every file is checked with `head_object` after upload, a size mismatch fails the run.

`metrics.json` has `candidate` and `champion` F1 measured on the same holdout, only on rows from `DATASET_URI` (the champion has seen the base rows). `champion_run_id` says which model was the champion, `null` on bootstrap. The trainer doesn't decide anything, the gate is in the controller.

In normal mode the trainer never touches `current.json`, promotion is the controller's job.

Running again with the same `RUN_ID` does nothing: logs `run_already_completed` and exits 0. A bootstrap that crashed between `metrics.json` and `current.json` writes the missing pointer on retry.

Exit codes:

- `0`: artifacts are written (model quality is not checked here).
- `1`: something broke (missing env, bad config, S3 unreachable, etc.), check the `trainer_failed` log line.
- `143`: got SIGTERM (pod deleted or `activeDeadlineSeconds` hit). The trainer logs `trainer_terminated` with `run_id` and exits. Usually `metrics.json` is not there yet and the run is incomplete. If SIGTERM came right after it was uploaded, the run is complete. Rerunning with the same `RUN_ID` is safe in both cases.

## Resources

Measured in Docker on x86-64 with 3000 new rows and 30% of the base data:

| Limits | Wall time | Result |
|---|---|---|
| `--cpus=1 --memory=1g` | 2.2-3.0 s | exit 0, peak RSS 233 MB |
| `--cpus=0.5 --memory=1g` | about 5 s | exit 0 |
| `--cpus=0.25 --memory=1g` | about 10 s | exit 0 |
| `--cpus=1 --memory=155m` | 2.3-2.8 s | exit 0 |
| `--cpus=1 --memory=150m` | | exit 137, OOMKilled |

Training itself takes about 0.05 s, the rest is imports and S3.

Recommended for the Job:

| | requests | limits |
|---|---|---|
| cpu | `250m` | `1` |
| memory | `256Mi` | `512Mi` |

`activeDeadlineSeconds: 300`. Three times the run time is about 10 s, which is too short: the deadline also covers scheduling the pod and pulling the ~760 MB image. Keep it below `FAIL_SLOW_SEC` (600 by default), otherwise the `slow` test finishes on its own and the Job succeeds.

`OMP_NUM_THREADS=1` is set in the image. Without it the math libraries start one thread per host CPU and ignore the container limit.

## Build and run

```bash
docker build -t selfheal/trainer:0.1.0 services/trainer

docker run --rm --network selfheal \
  -e RUN_ID=run-0001 -e DATASET_URI=s3://datasets/base/train.parquet -e BOOTSTRAP=true \
  -e S3_ENDPOINT=http://minio-dev:9000 -e S3_ACCESS_KEY=... -e S3_SECRET_KEY=... \
  selfheal/trainer:0.1.0
```

## Notes

- runs as uid 10001, doesn't listen on any port
- image is ~760 MB, about 590 MB of that is pip packages (pyarrow, scipy, pandas, botocore). Left as is for now
- keep `scikit-learn` and `joblib` pinned to the same versions as in model-api, otherwise the model may not load there
- drift-evaluator has to bin values the same way: `np.searchsorted(edges, x, side="right")`