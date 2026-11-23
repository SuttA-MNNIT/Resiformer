"""Audit stored counts, alarm rules, test membership and latency-weighted scores."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

def verify(directory,data=None):
    metrics=pd.read_csv(directory/"metrics.csv").set_index("model")
    splits=pd.read_csv(directory/"splits.csv")
    assert splits.run.is_unique
    test=splits.loc[splits.split=="test"].set_index("run")
    manifest=json.loads((directory/"manifest.json").read_text())
    sens=pd.read_csv(directory/"sensitivity.csv")
    events=pd.read_csv(directory/"events.csv")
    for model,row in metrics.iterrows():
        p=pd.read_csv(directory/f"predictions_{model}.csv.gz")
        assert set(p.run)==set(test.index)
        assert not p[["run","timestamp"]].duplicated().any()
        assert np.array_equal(p.alarm,p.score>p.threshold)
        for key,a,b in [("tp",1,1),("tn",0,0),("fp",0,1),("fn",1,0)]:
            assert ((p.label==a)&(p.alarm==b)).sum()==row[key]
        assert np.isclose(2*row.tp/(2*row.tp+row.fp+row.fn),row.f1)
        assert (p.groupby("run").size().sort_index()==test.windows.sort_index()).all()
        ev=events.loc[events.model==model]
        assert len(ev)==row.events and ev.detected.sum()==row.detected_events
        assert ev.new_alert.sum()==row.new_alert_events
        for t in sens[sens.model==model].itertuples():
            want=row.f1 if t.lambda_per_s==0 else row.f1*np.exp(-t.lambda_per_s*row.mean_delay_s)
            assert np.isclose(want,t.weighted_f1,equal_nan=True)
    if data and manifest["settings"]["dataset"]=="skab":
        for key,val in manifest["source_sha256"].items():
            assert hashlib.sha256((data/key).read_bytes()).hexdigest()==val,key
    print(f"Verified {len(metrics)} scoring variants and {len(test)} test runs in {directory}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--data",type=Path)
    a=p.parse_args();verify(a.run,a.data)

