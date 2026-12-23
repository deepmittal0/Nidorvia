"""Image-level benchmark. Mirror lacks patient identifiers and named class mapping."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from vision import net, pixels


def train(path):
    torch.manual_seed(19)
    x = []
    y = []
    for batch in pq.ParquetFile(path).iter_batches(256):
        for r in batch.to_pylist():
            if r["label"] not in [0, 1]:
                raise ValueError("Expected binary labels")
            x.append(pixels(Image.open(io.BytesIO(r["image"]["bytes"]))))
            y.append(r["label"])
    idx = np.unique(np.asarray(x).reshape(len(x), -1), axis=0, return_index=True)[1]
    train, test = train_test_split(
        idx, train_size=5000, test_size=2000, stratify=np.array(y)[idx], random_state=13
    )
    X = torch.tensor(np.stack(x)).float() / 255
    Y = torch.tensor(y)
    model = net(2)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(4):
        for batch in torch.tensor(train)[torch.randperm(len(train))].split(96):
            optim.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(X[batch]), Y[batch])
            loss.backward()
            optim.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(X[i]) for i in torch.tensor(test).split(96)]).argmax(1)
    report = dict(
        training=len(train),
        held_out=len(test),
        balanced_accuracy=round(balanced_accuracy_score(Y[test], pred), 4),
        matrix=confusion_matrix(Y[test], pred).tolist(),
        labels={"0": "Class 0", "1": "Class 1"},
    )
    Path("outputs/malaria.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        "outputs/malaria.npz", **{k: v.numpy() for k, v in model.state_dict().items()}
    )
    print(report)


if __name__ == "__main__":
    train(sys.argv[1])
