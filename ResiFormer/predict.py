"""Score an external sensor CSV with artifacts from a completed run."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from data import make_run, tabular, windows
from models import new_model, score


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", default="resi_weighted")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timecol")
    p.add_argument("--header", type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    manifest = json.loads((a.run / "manifest.json").read_text())
    features = manifest["features"]
    window = manifest["settings"]["window"]
    metrics = pd.read_csv(a.run / "metrics.csv").set_index("model")
    if a.model not in metrics.index:
        raise ValueError(f"Model {a.model} not in {a.run / 'metrics.csv'}")
    threshold = float(metrics.loc[a.model, "threshold"])
    scaler = np.load(a.run / "scaler.npz")
    frame = tabular(a.input, a.header)
    missing = [c for c in features if c not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    timecol = a.timecol or ("datetime" if "datetime" in frame else manifest["settings"]["timecol"])
    run = make_run(a.input.name, frame[timecol], frame[features].ffill(), np.zeros(len(frame)))
    scaled = ((run.x - scaler["mean"]) / scaler["scale"]).astype(np.float32)
    x = windows(scaled, window)
    if a.model.startswith("resi_"):
        kind = "resi"
        mode = "weighted" if a.model == "resi_weighted" else "plain"
    elif a.model in ("no_attention", "no_spatial", "no_drift"):
        kind = a.model
        mode = "weighted"
    else:
        kind = a.model
        mode = "plain"
    pt = a.run / f"{kind}.pt"
    if pt.exists():
        m = new_model(kind, len(features), window, manifest["settings"]["seed"])
        m.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
        m.eval()
    else:
        m = joblib.load(a.run / f"{kind}.joblib")
    s = score(m, x, mode, manifest["settings"]["batch"], "cpu")
    out = pd.DataFrame(dict(
        timestamp=run.time[window - 1:], score=s, threshold=threshold, alarm=(s > threshold).astype(int)
    ))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"Scored {len(out)} windows with {a.model}; alarms={int(out.alarm.sum())}")


if __name__ == "__main__":
    main()
