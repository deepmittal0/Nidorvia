"""Local-only research console."""

import base64
import csv
import io
import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from langgraph.graph import END, START, StateGraph
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from audio_features import extract
from ecg import predict

app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
Image.MAX_IMAGE_PIXELS = 8000000


class Intake(TypedDict):
    symptoms: list[str]
    route: str


def intake(s):
    if not s["symptoms"] or not set(s["symptoms"]) <= set(
        ["Cough", "Fever", "Fatigue", "Other", "Urgent concern"]
    ):
        raise ValueError()
    return {
        "route": "Urgent concern selected. Seek immediate local emergency help."
        if "Urgent concern" in s["symptoms"]
        else "Manual review required. Urgency was not assessed."
    }


graph = StateGraph(Intake)
graph.add_node("review", intake)
graph.add_edge(START, "review")
graph.add_edge("review", END)
workflow = graph.compile()


def labs(raw):
    rows = []
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        v, lo, hi = map(float, [r["value"], r["low"], r["high"]])
        if (
            not all(map(math.isfinite, [v, lo, hi]))
            or lo > hi
            or not r["test"].strip()
            or not r["unit"].strip()
        ):
            raise ValueError()
        desc = (
            f"{lo - v:g} below"
            if v < lo
            else f"{v - hi:g} above"
            if v > hi
            else "Within"
        )
        rows.append(
            f"{r['test']} · {v:g} {r['unit']} · {desc} supplied range ({lo:g}–{hi:g} {r['unit']})"
        )
    if not 1 <= len(rows) <= 100:
        raise ValueError()
    return dict(comparison=rows)


def picture(im):
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(task, raw):
    if task == "labs":
        return labs(raw)
    if task == "intake":
        return workflow.invoke({"symptoms": json.loads(raw)})
    if task == "audio":
        return extract(raw)
    if task == "ecg":
        x = np.loadtxt(io.BytesIO(raw), delimiter=",", ndmin=2)
        return predict(x)
    if task == "dicom":
        import pydicom

        d = pydicom.dcmread(io.BytesIO(raw))
        if (
            d.file_meta.TransferSyntaxUID.is_compressed
            or int(d.get("NumberOfFrames", 1)) != 1
            or d.SamplesPerPixel != 1
            or d.Rows * d.Columns > 8000000
        ):
            raise ValueError()
        a = d.pixel_array.astype(float)
        if d.PhotometricInterpretation == "MONOCHROME1":
            a = -a
        im = Image.fromarray(((a - a.min()) * 255 / max(1, np.ptp(a))).astype("uint8"))
        return dict(rows=d.Rows, columns=d.Columns, preview=picture(im))
    from vision import infer, tasks

    if task not in tasks:
        raise ValueError()
    im = Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]).convert("RGB")
    if np.asarray(im).std() < 1:
        raise ValueError()
    result, h = infer(im, task)
    heat = Image.fromarray((h / max(h.max(), 1e-10) * 255).astype("uint8")).resize(
        (224, 224)
    )
    result.update(preview=picture(im), gradient=picture(heat))
    return result


@app.get("/", response_class=HTMLResponse)
def index():
    return Path("index.html").read_text()


@app.post("/run/{task}")
async def run(task: str, request: Request):
    if request.headers.get("x-nidorvia") != "local":
        raise HTTPException(403)
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > 10_000_000:
            raise HTTPException(413)
        data.extend(block)
    try:
        return analyze(task, bytes(data))
    except Exception:
        raise HTTPException(
            422,
            "Unreadable or unsupported input. Check the format and model requirements.",
        ) from None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, access_log=False)
