import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch


def extract(raw):
    with sf.SoundFile(io.BytesIO(raw)) as f:
        sr = f.samplerate
        if not 4000 <= sr <= 96000 or f.channels > 2 or not 0.1 <= len(f) / sr <= 60:
            raise ValueError("Expected 0.1–60 s mono/stereo audio")
        x = f.read(always_2d=True).mean(1)
    if not np.isfinite(x).all() or np.std(x) < 1e-7:
        raise ValueError("Empty or invalid signal")
    x -= x.mean()
    freq, p = welch(x, sr, nperseg=sr // 20)
    p /= p.sum()
    stats = dict(
        seconds=round(len(x) / sr, 3),
        peak_hz=round(float(freq[p.argmax()]), 1),
        centroid_hz=round(float(freq @ p), 2),
        rms=round(float(np.sqrt(np.mean(x * x))), 6),
    )
    for a, b in zip([0, 100, 250, 500, 1000, 2000], [100, 250, 500, 1000, 2000, 48001]):
        stats[f"power_from_{a}Hz"] = round(float(p[(freq >= a) & (freq < b)].sum()), 6)
    return stats


if __name__ == "__main__":
    import pyarrow.parquet as pq

    from benchmarks import evaluate

    x = []
    y = []
    skipped = 0
    labels = ["healthy", "symptomatic", "COVID-19"]
    for batch in pq.ParquetFile(sys.argv[1]).iter_batches(32):
        for r in batch.to_pylist():
            try:
                v = extract(r["audio"]["bytes"])
            except (ValueError, sf.LibsndfileError):
                skipped += 1
                continue
            x.append(list(v.values())[1:])
            y.append(labels.index(r["label"]))
    result = evaluate(x, y)
    result.update(skipped=skipped, names=labels)
    Path("outputs/cough.json").write_text(json.dumps(result, indent=2))
    print(result)
