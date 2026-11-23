"""Score a single chronological recording using a saved detector and threshold."""
import argparse
import json
from pathlib import Path
import torch
import joblib
import numpy as np
import pandas as pd
from data import make_run,tabular,windows
from models import new_model,score

def predict(run_dir,input_file,model_name,output,timecol,header):
    meta=json.loads((run_dir/"manifest.json").read_text())
    cfg=meta["settings"]
    features=meta["features"]
    if output.exists():raise FileExistsError(output)
    frame=tabular(input_file,header)
    f=frame[features].copy()
    if cfg["dataset"]=="swat":
        f=f.replace(r"^\s*$",np.nan,regex=True).ffill()
    r=make_run("inference",frame[timecol],f,np.zeros(len(f)),dayfirst=cfg["dataset"]=="swat")
    if len(r.x)<cfg["window"]:raise ValueError("Recording shorter than model window")
    scale=np.load(run_dir/"scaler.npz")
    # Mirror the float32 in-place arithmetic of sklearn StandardScaler.transform.
    x=r.x.copy()
    x-=scale["mean"];x/=scale["scale"]
    saved=pd.read_csv(run_dir/"metrics.csv").set_index("model")
    threshold=saved.loc[model_name,"threshold"]
    kind="resi" if model_name in ("resi_plain","resi_weighted") else model_name
    model=new_model(kind,len(features),cfg["window"],cfg["seed"])
    if isinstance(model,torch.nn.Module):
        model.load_state_dict(torch.load(run_dir/f"{kind}.pt",map_location="cpu",weights_only=True))
        model.eval()
    else:model=joblib.load(run_dir/f"{kind}.joblib")
    torch.set_num_threads(cfg["threads"])
    scores=score(model,windows(x,cfg["window"]),"weighted" if model_name=="resi_weighted" else "plain",cfg["batch"],"cpu")
    pd.DataFrame(dict(timestamp=r.time[cfg["window"]-1:],score=scores,threshold=threshold,
                      alarm=(scores>threshold).astype(int))).to_csv(output,index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path);p.add_argument("--input",required=True,type=Path)
    p.add_argument("--model",default="resi_weighted");p.add_argument("--output",required=True,type=Path)
    p.add_argument("--timecol",default="datetime");p.add_argument("--header",type=int,default=0)
    a=p.parse_args();predict(a.run,a.input,a.model,a.output,a.timecol,a.header)

