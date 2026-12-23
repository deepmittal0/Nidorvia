"""Synthetic U-Net benchmark and optional local CT delegation."""

import sys
from pathlib import Path


def phantom():
    import json

    import numpy as np
    import torch
    from monai.losses import DiceCELoss
    from monai.networks.nets import UNet
    from PIL import Image

    torch.manual_seed(4)
    torch.set_num_threads(2)
    rng = np.random.default_rng(17)
    y, x = np.mgrid[-32:32, -32:32]
    masks = []
    for i in range(72):
        a, b = rng.integers(-10, 11, 2)
        masks.append((x - a) ** 2 + (y - b) ** 2 < rng.integers(6, 14) ** 2)
    mask = torch.tensor(np.stack(masks)).float()[:, None]
    data = mask * 0.6 + torch.randn_like(mask) * 0.13 + 0.2
    net = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(8, 16, 32),
        strides=(2, 2),
        num_res_units=1,
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    loss = DiceCELoss(sigmoid=True)
    for _ in range(8):
        for i in torch.randperm(64).split(8):
            opt.zero_grad()
            loss(net(data[i]), mask[i]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = net(data[64:]) > 0
        t = mask[64:]
        dice = float(2 * (p * t).sum() / (p.sum() + t.sum()))
        strip = torch.cat([data[64, 0], t[0, 0], p[0, 0]], 1).clamp(0, 1)
        Image.fromarray((strip.numpy() * 255).astype("uint8")).resize(
            (768, 256), Image.Resampling.NEAREST
        ).save("outputs/phantom.png")
        Path("outputs/phantom.json").write_text(
            json.dumps(
                dict(synthetic=True, training=64, held_out=8, dice=round(dice, 4))
            )
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        phantom()
    elif len(sys.argv) == 3:
        from totalsegmentator.python_api import totalsegmentator

        totalsegmentator(Path(sys.argv[1]), Path(sys.argv[2]), fast=True, device="cpu")
    else:
        raise SystemExit("python segment.py [input.nii.gz output_dir]")
