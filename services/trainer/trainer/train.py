import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [f"f{i}" for i in range(10)]
N_BINS = 10
HOLDOUT_SIZE = 0.2


# compute per-feature bin edges and shares
def compute_baseline(X_train: pd.DataFrame) -> dict:
    levels = np.linspace(0.1, 0.9, N_BINS - 1)
    features = {}
    for col in FEATURES:
        values = X_train[col].to_numpy()
        edges = np.unique(np.quantile(values, levels))
        idx = np.searchsorted(edges, values, side="right")
        counts = np.bincount(idx, minlength=len(edges) + 1)
        props = counts / len(values)
        features[col] = {"edges": edges.tolist(), "props": props.tolist()}
    return {"features": features}


# mix new data with a sample of base data, flag new rows
def mix_datasets(
    new_df: pd.DataFrame, base_df, base_fraction: float, seed: int
) -> pd.DataFrame:
    if base_df is None:
        return new_df.assign(is_new=True)
    samples = base_df.sample(frac=base_fraction, random_state=seed)
    table = pd.concat(
        [new_df.assign(is_new=True), samples.assign(is_new=False)], ignore_index=True
    )
    return table


# train a candidate and score it with the champion on one holdout
def train(
    df: pd.DataFrame,
    seed: int = 42,
    base_df=None,
    base_fraction: float = 0.3,
    champion=None,
) -> tuple[Pipeline, dict, dict]:
    mixed = mix_datasets(df, base_df, base_fraction, seed)

    train_part, test_part = train_test_split(
        mixed,
        test_size=HOLDOUT_SIZE,
        random_state=seed,
        stratify=mixed["y"],
    )
    X_train, y_train = train_part[FEATURES], train_part["y"]
    # score on new rows only: the champion was trained on the base rows
    new_test = test_part[test_part["is_new"]]
    X_test, y_test = new_test[FEATURES], new_test["y"]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(random_state=seed)),
        ]
    )
    pipe.fit(X_train, y_train)

    candidate_f1 = f1_score(y_test, pipe.predict(X_test))

    champion_f1 = (
        None if champion is None else float(f1_score(y_test, champion.predict(X_test)))
    )

    metrics = {
        "metric": "f1",
        "candidate": float(candidate_f1),
        "champion": champion_f1,
        "holdout_size": len(X_test),
        "seed": seed,
    }
    baseline = compute_baseline(X_train[train_part["is_new"]])

    return pipe, metrics, baseline


if __name__ == "__main__":
    import json
    import sys

    sys.path.insert(0, "scripts")
    from datagen import generate

    model, metrics, baseline = train(generate(5000))
    print(metrics)
    print(baseline["features"]["f0"])
    print(round(sum(baseline["features"]["f0"]["props"]), 6))
    json.dumps(baseline)
    print("json ok")
