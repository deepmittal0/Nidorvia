"""Optional downloads for local research. Archives stay inert in ignored storage."""

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

from ecg import TEST, TRAIN

root = Path("external")


def download(url, name):
    dest = root / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_file():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    print("Downloading", url, flush=True)
    urllib.request.urlretrieve(url, part)
    if name.endswith(".zip") and not zipfile.is_zipfile(part):
        raise ValueError("Incomplete archive")
    part.replace(dest)
    return dest


def acquire(task):
    if task in ["dermamnist", "retinamnist", "pneumoniamnist"]:
        for split in ["train", "test"] + (
            ["validation"] if task == "pneumoniamnist" else []
        ):
            download(
                f"https://huggingface.co/datasets/danjacobellis/{task}_224/resolve/main/data/{split}-00000-of-00001.parquet",
                f"{task}_224-{split}.parquet",
            )
    elif task == "mri":
        for split, ref in [("train", "c08a401c53fe5312"), ("test", "44110b9df98c5585")]:
            download(
                f"https://huggingface.co/datasets/Falah/Alzheimer_MRI/resolve/main/data/{split}-00000-of-00001-{ref}.parquet",
                f"mri-{split}.parquet",
            )
    elif task == "malaria":
        download(
            "https://huggingface.co/datasets/dpdl-benchmark/malaria/resolve/main/data/train-00000-of-00001.parquet",
            "malaria.parquet",
        )
    elif task == "cough":
        download(
            "https://huggingface.co/datasets/DynamicSuperb/Covid19CoughAudioClassification_CoughVid/resolve/main/data/test-00000-of-00001.parquet",
            "cough.parquet",
        )
    elif task == "ecg":
        for rec in TRAIN + TEST:
            for ext in ["dat", "atr", "hea"]:
                download(
                    f"https://physionet.org/files/mitdb/1.0.0/{rec}.{ext}",
                    f"{rec}.{ext}",
                )
    else:
        sources = json.loads(Path("docs/sources.json").read_text())
        r = next((r for r in sources if r["repo"] == task), None)
        if not r:
            raise ValueError("Use a repository slug from docs/sources.json")
        ref = r["commit"] or "HEAD"
        archive = download(
            f"https://codeload.github.com/{task}/zip/{ref}",
            task.replace("/", "-") + "-" + ref + ".zip",
        )
        if task.startswith("TimKong21/"):
            with zipfile.ZipFile(archive) as z:
                name = next(
                    k
                    for k in z.namelist()
                    if k.endswith("/Snowflake_assets/Medical Appointment No Shows.csv")
                )
                (root / "visits.csv").write_bytes(z.read(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    for task in parser.parse_args().tasks:
        acquire(task)
