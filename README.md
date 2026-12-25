## reconciler

self-healing mlops project

the idea is to detect data drift, retrain a model when needed and safely deploy a new version without breaking the current one

## what's inside

- `model-api` — fastapi service for model predictions
- `trainer` — trains a model and uploads artifacts to s3
- `drift-evaluator` — checks incoming data for drift using psi
- `k8s` — kubernetes manifests
- `scripts` — dataset and traffic generators
- `contracts` — json schemas for service communication

the project is still in development. the current focus is the basic model deployment and local infrastructure

## stack

- python / fastapi
- go (controller)
- docker
- kubernetes / kind
- rustfs (s3-compatible storage)
- nats jetstream

## local setup

you will need docker, kubectl, kind and python 3.11+

### 1. start kind

```bash
kind create cluster --name reconciler
```

### 2. start rustfs

```bash
docker volume create rustfs-data

docker run -d \
  --name rustfs \
  -p 9000:9000 \
  -p 9001:9001 \
  -e RUSTFS_ACCESS_KEY=minioadmin \
  -e RUSTFS_SECRET_KEY=minioadmin \
  -e RUSTFS_ADDRESS=:9000 \
  -e RUSTFS_CONSOLE_ADDRESS=:9001 \
  -e RUSTFS_CONSOLE_ENABLE=true \
  -v rustfs-data:/data \
  rustfs/rustfs:latest /data
```

storage api: `localhost:9000`

web console: `localhost:9001`

### 3. prepare the dataset

```bash
python -m venv .venv
.venv/bin/pip install -r services/trainer/requirements.txt

.venv/bin/python scripts/datagen.py --n 5000 --seed 42
```

open the rustfs console at `http://localhost:9001` and log in with `minioadmin` / `minioadmin`

create two buckets: `datasets` and `models`

upload `data/base/train.parquet` to the `datasets` bucket with the object key `base/train.parquet`

### 4. train the baseline

```bash
PYTHONPATH=services/trainer \
RUN_ID=sprint1-baseline \
DATASET_URI=s3://datasets/base/train.parquet \
S3_ENDPOINT=http://localhost:9000 \
S3_ACCESS_KEY=minioadmin \
S3_SECRET_KEY=minioadmin \
BOOTSTRAP=true \
.venv/bin/python -m trainer.main
```

the trainer saves the model, metrics and baseline statistics to s3

### 5. build and deploy model-api

```bash
docker build -t reconciler/model-api:dev \
  -f services/model-api/Dockerfile services/model-api

kind load docker-image reconciler/model-api:dev --name reconciler
```

create the secret:

```bash
kubectl create secret generic model-api-s3 \
  --from-literal=S3_ACCESS_KEY=minioadmin \
  --from-literal=S3_SECRET_KEY=minioadmin
```

apply kubernetes manifests:

```bash
kubectl apply -f k8s/model-api/
kubectl rollout status deployment/model-api
```

### 6. test the api

```bash
kubectl port-forward svc/model-api 8000:8000
```

available endpoints:

| method | endpoint | description |
| --- | --- | --- |
| GET | `/health` | health check |
| GET | `/ready` | model readiness |
| GET | `/model-info` | loaded model info |
| POST | `/predict` | make a prediction |

example:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]}'
```

check logs:

```bash
kubectl logs deployment/model-api
```

## notes

- local credentials are only for development
- model-api will not become ready if the model fails to load
- the current deployment uses a locally built image
- the s3 endpoint in the deployment is currently set to `172.18.0.1:9000` and may need to be changed on another machine

## status

the baseline training and model-api deployment are working in local kind

drift detection is implemented separately, while the controller and automated retraining flow are still under development
