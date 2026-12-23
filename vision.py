"""Compact research CNNs for the MedMNIST 224 mirror, downsampled to 28."""

import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from torch import nn

torch.set_num_threads(2)
tasks = {"mri": 4, "malaria": 2, "pneumoniamnist": 2, "retinamnist": 5, "dermamnist": 7}


def pixels(im):
    return (
        np.asarray(im.convert("RGB").resize((28, 28), Image.Resampling.BILINEAR))
        .transpose(2, 0, 1)
        .copy()
    )


def read(ds, split, folder):
    import pyarrow.parquet as pq

    f = pq.ParquetFile(
        Path(folder)
        / (f"mri-{split}.parquet" if ds == "mri" else f"{ds}_224-{split}.parquet")
    )
    x = []
    y = []
    for batch in f.iter_batches(128):
        for r in batch.to_pylist():
            x.append(pixels(Image.open(io.BytesIO(r["image"]["bytes"]))))
            y.append(int(np.ravel(r["label"])[0]))
    return torch.tensor(np.stack(x), dtype=torch.float32) / 255, torch.tensor(y)


def net(n):
    return nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.BatchNorm2d(12),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1),
        nn.BatchNorm2d(24),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(3),
        nn.Flatten(),
        nn.Linear(288, n),
    )


def train(ds, folder):
    import medmnist

    torch.manual_seed(27)
    x, y = read(ds, "train", folder)
    val, truth = read(ds, "test", folder)
    info = (
        dict(
            n_samples=dict(train=5120, test=1280),
            label=dict(enumerate(["Mild", "Moderate", "Non-demented", "Very mild"])),
        )
        if ds == "mri"
        else medmnist.INFO[ds]
    )
    assert (
        len(x) == info["n_samples"]["train"] and len(val) == info["n_samples"]["test"]
    )
    if ds == "pneumoniamnist":
        dev, dy = read(ds, "validation", folder)
    best = -1
    model = net(tasks[ds])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss(weight=torch.bincount(y).float().rsqrt())
    for epoch in range(6):
        for ids in torch.randperm(len(x)).split(96):
            opt.zero_grad()
            loss(model(x[ids]), y[ids]).backward()
            opt.step()
        if ds == "pneumoniamnist":
            model.eval()
            with torch.no_grad():
                quality = balanced_accuracy_score(dy, model(dev).argmax(1))
                if quality > best:
                    best = quality
                    chosen = copy.deepcopy(model.state_dict())
            model.train()
    if best >= 0:
        model.load_state_dict(chosen)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(batch) for batch in val.split(128)]).argmax(1)
    report = dict(
        training=len(x),
        held_out=len(val),
        labels=info["label"],
        balanced_accuracy=round(balanced_accuracy_score(truth, pred), 4),
        matrix=confusion_matrix(truth, pred).tolist(),
    )
    print(ds, report, flush=True)
    Path("outputs/" + ds + ".json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        "outputs/" + ds + ".npz",
        **{k: v.numpy() for k, v in model.state_dict().items()},
    )
    if ds == "pneumoniamnist":
        Image.fromarray((val[0, 0].numpy() * 255).round().astype("uint8")).save(
            "examples/xray.png"
        )


def infer(im, ds):
    model = net(tasks[ds])
    with np.load("outputs/" + ds + ".npz", allow_pickle=False) as state:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    model.eval()
    x = (torch.tensor(pixels(im)).float()[None] / 255).requires_grad_()
    logits = model(x)[0]
    idx = int(logits.argmax())
    logits[idx].backward()
    heat = x.grad[0].abs().mean(0).numpy()
    labels = json.loads(Path("outputs/" + ds + ".json").read_text())["labels"]
    return dict(
        dataset=ds,
        top_label=labels[str(idx)],
        uncalibrated_scores={
            labels[str(i)]: round(float(z), 4)
            for i, z in enumerate(logits.detach().softmax(0))
        },
    ), heat


if __name__ == "__main__":
    for ds in sys.argv[2:]:
        train(ds, sys.argv[1])
