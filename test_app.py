import io
import json
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def run(task, data):
    return client.post("/run/" + task, content=data, headers={"X-Nidorvia": "local"})


class TestConsole(unittest.TestCase):
    def test_index(self):
        self.assertIn("Nidorvia", client.get("/").text)

    def test_cnn(self):
        raw = Path("examples/xray.png").read_bytes()
        for task in ["pneumoniamnist", "dermamnist", "retinamnist", "mri", "malaria"]:
            with self.subTest(task=task):
                o = run(task, raw).json()
                self.assertAlmostEqual(
                    sum(o["uncalibrated_scores"].values()), 1, places=3
                )
                self.assertTrue(o["gradient"].startswith("data:image/png"))

    def test_labs(self):
        out = run("labs", Path("examples/report.csv").read_bytes()).json()["comparison"]
        self.assertTrue(
            all(word in line for word, line in zip(["above", "Within", "below"], out))
        )

    def test_invalid(self):
        for k in ["labs", "ecg", "intake", "audio", "dicom", "mri", "unknown"]:
            self.assertEqual(run(k, b"broken").status_code, 422)
        self.assertEqual(
            run("labs", b"test,value,unit,low,high\nx,NaN,g,3,1").status_code, 422
        )

    def test_api_guard(self):
        self.assertEqual(client.post("/run/audio", content=b"").status_code, 403)

    def test_ecg(self):
        self.assertEqual(
            run("ecg", ",".join(map(str, range(180))).encode()).json()["beats"], 1
        )
        self.assertEqual(run("ecg", b"0," * 179 + b"0").status_code, 422)

    def test_intake(self):
        for s, t in [("Cough", "Manual review"), ("Urgent concern", "emergency")]:
            self.assertIn(t, run("intake", json.dumps([s]).encode()).json()["route"])

    def test_audio(self):
        f = io.BytesIO()
        sf.write(
            f, np.sin(2 * np.pi * 440 * np.arange(8000) / 8000), 8000, format="WAV"
        )
        self.assertAlmostEqual(run("audio", f.getvalue()).json()["peak_hz"], 440)

    def test_dicom(self):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import (
            ExplicitVRLittleEndian,
            SecondaryCaptureImageStorage,
            generate_uid,
        )

        m = FileMetaDataset()
        m.TransferSyntaxUID = ExplicitVRLittleEndian
        m.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        m.MediaStorageSOPInstanceUID = generate_uid()
        d = FileDataset("", {}, file_meta=m, preamble=bytes(128))
        d.PatientName = "Hidden"
        d.Rows = d.Columns = 8
        d.SamplesPerPixel = 1
        d.PhotometricInterpretation = "MONOCHROME2"
        d.BitsAllocated = d.BitsStored = 8
        d.HighBit = 7
        d.PixelRepresentation = 0
        d.PixelData = bytes(range(64))
        f = io.BytesIO()
        d.save_as(f, enforce_file_format=True)
        r = run("dicom", f.getvalue())
        self.assertEqual(r.json()["rows"], 8)
        self.assertNotIn("Hidden", r.text)

    def test_reports(self):
        for f in Path("outputs").glob("*.json"):
            d = json.loads(f.read_text())
            if "matrix" in d:
                self.assertEqual(np.sum(d["matrix"]), d["held_out"])
        self.assertEqual(len(json.loads(Path("docs/sources.json").read_text())), 29)


if __name__ == "__main__":
    unittest.main()
