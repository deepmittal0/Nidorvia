"""Render a self-contained results viewer. Live inference requires app.py."""

import base64
import json
from pathlib import Path


def read(name):
    return json.loads(Path("outputs/" + name + ".json").read_text())


def uri(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


reports = read("scores")
for name in [
    "ecg",
    "visits",
    "pneumoniamnist",
    "retinamnist",
    "dermamnist",
    "mri",
    "malaria",
    "phantom",
    "cough",
]:
    reports[name] = read(name)
html = (
    Path("dashboard.template")
    .read_text()
    .replace("__DATA__", json.dumps(reports))
    .replace("__MASK__", uri("outputs/phantom.png"))
    .replace("__XRAY__", uri("examples/xray.png"))
)
Path("index.html").write_text(html)
