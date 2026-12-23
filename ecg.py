"""Binary N/V morphology and reconstruction error for pre-centred MLII beats."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

TRAIN = ["100", "101", "106", "108", "109", "111", "118", "119", "200", "201", "208", "209"]
TEST = ["212", "214", "215", "221", "222", "223", "231"]


def beats(folder, ids):
    import wfdb

    xs = []
    ys = []
    for record in ids:
        file = str(Path(folder) / record)
        r = wfdb.rdrecord(file)
        x = r.p_signal[:, r.sig_name.index("MLII")]
        a = wfdb.rdann(file, "atr")
        for i, s in zip(a.sample, a.symbol):
            if s in ("N", "V") and 72 <= i <= len(x) - 108:
                xs.append(x[i - 72 : i + 108])
                ys.append(int(s == "V"))
    return np.array(xs), np.array(ys)


def norm(x):
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 180
        or not np.isfinite(x).all()
        or np.any(x.std(1) < 1e-7)
    ):
        raise ValueError("Use one non-flat 180-sample beat per row.")
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def score(x, m):
    x = norm(x)
    z = x - m["mean"]
    basis = np.asarray(m["basis"])
    err = np.mean((z - z @ basis.T @ basis) ** 2, axis=1)
    return x @ m["coef"] + m["bias"], err


def predict(x):
    m = json.loads(Path("outputs/ecg_model.json").read_text())
    v, e = score(x, m)
    return dict(
        beats=len(x),
        N=int(sum(v <= 0)),
        V=int(sum(v > 0)),
        high_error=int(sum(e > m["threshold"])),
        mean_error=round(float(e.mean()), 4),
    )


def train(folder):
    raw, y = beats(folder, TRAIN)
    x = norm(raw)
    p = PCA(8, svd_solver="full").fit(x[y == 0])
    clf = LogisticRegression(max_iter=1500, class_weight="balanced").fit(x, y)
    m = dict(
        mean=p.mean_.tolist(),
        basis=p.components_.tolist(),
        coef=clf.coef_[0].tolist(),
        bias=float(clf.intercept_[0]),
    )
    m["threshold"] = float(np.quantile(score(raw[y == 0], m)[1], 0.95))
    xt, yt = beats(folder, TEST)
    v, e = score(xt, m)
    out = dict(
        training=len(y),
        held_out=len(yt),
        balanced_accuracy=round(balanced_accuracy_score(yt, v > 0), 4),
        error_auc=round(roc_auc_score(yt, e), 4),
        matrix=confusion_matrix(yt, v > 0).tolist(),
    )
    Path("outputs/ecg_model.json").write_text(json.dumps(m))
    Path("outputs/ecg.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    train(sys.argv[1])
