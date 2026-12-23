"""Train a separate binary U-Net for a local lung or tumour dataset."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet


def load(root, split):
    files = sorted((root / split / "images").glob("*.png"))
    if not files:
        raise ValueError("Missing " + split + " PNG files")
    x = []
    y = []
    for path in files:
        im = Image.open(path).convert("L")
        mask = Image.open(root / split / "masks" / path.name).convert("L")
        if im.size != mask.size:
            raise ValueError("Image and mask sizes must agree")
        x.append(np.array(im.resize((128, 128))) / 255)
        y.append(np.array(mask.resize((128, 128), Image.Resampling.NEAREST)) > 0)
    return torch.tensor(np.stack(x)).float()[:, None], torch.tensor(
        np.stack(y)
    ).float()[:, None]


def fit(root):
    torch.manual_seed(4)
    torch.set_num_threads(2)
    x, y = load(root, "train")
    u, v = load(root, "test")
    if set(map(lambda z: z.numpy().tobytes(), x)) & set(
        map(lambda z: z.numpy().tobytes(), u)
    ):
        raise ValueError("Duplicate images across splits")
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(8, 16, 32),
        strides=(2, 2),
        num_res_units=1,
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss = DiceCELoss(sigmoid=True)
    for _ in range(12):
        for i in torch.randperm(len(x)).split(8):
            opt.zero_grad()
            loss(model(x[i]), y[i]).backward()
            opt.step()
    model.eval()
    out = root / "predictions"
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        p = torch.cat([model(b) > 0 for b in u.split(8)])
        for path, a in zip(sorted((root / "test/images").glob("*.png")), p):
            Image.fromarray(a[0].numpy().astype("uint8") * 255).save(out / path.name)
        print(
            "Pooled Dice", float(2 * (p * v).sum() / (p.sum() + v.sum()).clamp_min(1))
        )
    np.savez_compressed(
        out / "weights.npz", **{k: v.numpy() for k, v in model.state_dict().items()}
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
