# loads the champion's baseline stats from s3
import json

import boto3
from botocore.config import Config


# split s3 uri into bucket and key
def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"bad s3 uri, expected s3:// : {uri}")
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    if not bucket or not key:
        raise ValueError(f"empty bucket or key in s3 uri: {uri}")
    return bucket, key


# create s3 client for minio
def make_s3(endpoint: str, access_key: str, secret_key: str):
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )


# download a json object as a dict
def _get_json(s3, bucket: str, key: str) -> dict:
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


# read current.json and load the champion's baseline
def load_baseline(s3, models_bucket: str = "models") -> tuple[str, dict]:
    current = _get_json(s3, models_bucket, "current.json")
    bucket, key = parse_s3_uri(current["baseline_uri"])
    baseline = _get_json(s3, bucket, key)
    # fail early on a broken file
    if "features" not in baseline:
        raise ValueError("baseline_stats.json has no 'features'")
    return current["run_id"], baseline
