"""Out-of-fold research baselines. Never evaluate on the training rows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io.arff import loadarff
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def evaluate(x, y, groups=None):
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    if groups is None:
        groups = np.unique(x, axis=0, return_inverse=True)[1]
    folds = list(
        StratifiedGroupKFold(5, shuffle=True, random_state=19).split(x, y, groups)
    )
    for a, b in folds:
        assert set(groups[a]).isdisjoint(groups[b])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=14,
        ),
    )
    pred = cross_val_predict(model, x, y, cv=folds)
    return dict(
        rows=len(y),
        groups=len(set(groups)),
        balanced_accuracy=round(balanced_accuracy_score(y, pred), 4),
        labels=np.unique(y).tolist(),
        confusion_matrix=confusion_matrix(y, pred).tolist(),
    )


def run():
    out = {}
    for name, key in [("voice", "name"), ("bensparx", "id")]:
        df = pd.read_csv("data/" + name + ".csv")
        groups = df.pop(key).str.rsplit("_", n=1).str[0].to_numpy()
        y = df.pop("status" if key == "name" else "class")
        out[name] = evaluate(df, y, groups)
    for name in ["skin", "heart"]:
        df = pd.read_csv("data/" + name + ".csv", header=None, na_values="?")
        y = df.pop(df.columns[-1])
        out[name] = evaluate(df, y > 0 if name == "heart" else y)
    df = pd.DataFrame(loadarff("data/retina.arff")[0])
    out["retina"] = evaluate(df, df.pop("Class").astype(int))
    df = pd.read_csv("data/diabetes.csv")
    y = df.pop("class") == "Positive"
    out["diabetes"] = evaluate(pd.get_dummies(df, dtype=int), y)
    rng = np.random.default_rng(42)
    lead = rng.integers(1, 90, 900)
    missed = rng.integers(0, 4, 900)
    reminder = rng.integers(0, 2, 900)
    target = rng.random(900) < 1 / (
        1 + np.exp(3 - 0.025 * lead - 0.65 * missed + reminder)
    )
    data = pd.DataFrame(
        dict(days=lead, previous=missed, reminded=reminder, missed=target.astype(int))
    )
    data.to_csv("examples/appointments.csv", index=False)
    out["appointments"] = evaluate(data, data.pop("missed"))
    return out


if __name__ == "__main__":
    results = run()
    Path("outputs/scores.json").write_text(json.dumps(results, indent=2))
    print(
        [
            (k, v["rows"], v["groups"], v["balanced_accuracy"])
            for k, v in results.items()
        ]
    )
