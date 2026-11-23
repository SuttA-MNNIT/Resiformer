"""Fit and compare offline detectors on measured sensor recordings."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path
import torch
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from data import digest, read_hai, read_skab, read_swat, windows
from models import fit_model, score
from evaluate import collect, summarize

BASES=["iforest","ocsvm","autoencoder","usad","two_pass","sensor_graph","no_attention","resi"]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["skab","swat","hai"],default="skab")
    p.add_argument("--data",type=Path,default=Path(__file__).parent/"data"/"skab")
    p.add_argument("--normal",type=Path);p.add_argument("--attack",type=Path)
    p.add_argument("--merged",type=Path,help="Combined 51-channel December 2015 SWaT CSV")
    p.add_argument("--score-batch",type=int,default=None,help="Offline scoring chunk size (default: training batch size)")
    p.add_argument("--timecol",default="Timestamp");p.add_argument("--labelcol",default="Normal/Attack")
    p.add_argument("--header",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=8);p.add_argument("--window",type=int,default=16)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--fit-cap",type=int,default=4096,help="Maximum number of training windows used by every detector")
    p.add_argument("--quantile",type=float,default=.99);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--repetitions",type=int,default=30)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--models",nargs="+",choices=BASES,default=BASES)
    return p.parse_args()

def dump(path,v):
    path.write_text(json.dumps(v,indent=2,default=str),encoding="utf-8")

def train(conf):
    if min(conf.epochs,conf.batch,conf.repetitions,conf.threads,conf.fit_cap)<1 or conf.window<2 or not 0<conf.quantile<1:
        raise ValueError("Invalid fitting or evaluation settings")
    if conf.out.exists() and any(conf.out.iterdir()):
        raise FileExistsError(f"Select an empty output directory: {conf.out}")
    conf.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(conf.threads);torch.manual_seed(conf.seed)
    if conf.device=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    if conf.dataset=="skab":
        cols,(tr,va,te)=read_skab(conf.data)
        source={f.relative_to(conf.data).as_posix():digest(f) for f in conf.data.rglob("*.csv")}
    elif conf.dataset=="hai":
        norm_p=conf.normal or (Path(__file__).parent/"data"/"hai"/"train1.csv.gz")
        att_p=conf.attack or (Path(__file__).parent/"data"/"hai"/"test2.csv.gz")
        cols,(tr,va,te)=read_hai(norm_p,att_p)
        source={"normal":digest(norm_p),"attack":digest(att_p)}
    elif conf.merged:
        from swat_merged import read_merged
        if conf.normal or conf.attack: raise ValueError("Select merged or separate inputs")
        cols,(tr,va,te)=read_merged(conf.merged,conf.timecol,conf.labelcol)
        source={"merged":digest(conf.merged)}
    else:
        if not conf.normal or not conf.attack:raise ValueError("Supply --normal and --attack SWaT files")
        cols,(tr,va,te)=read_swat(conf.normal,conf.attack,conf.timecol,conf.labelcol,conf.header)
        source={"normal":digest(conf.normal),"attack":digest(conf.attack)}
    scaler=StandardScaler().fit(np.concatenate([r.x[r.y==0] for r in tr]))
    meta=dict(settings=vars(conf),features=cols,source_sha256=source,python=sys.version,
              platform=platform.platform(),cpu=platform.processor(),torch=torch.__version__,
              numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
              device=conf.device,threads=torch.get_num_threads(),cpu_count=os.cpu_count())
    groups={}
    counts=[]
    for role,runs in [("train",tr),("calibration",va),("test",te)]:
        parts=[]
        for r in runs:
            if len(r.y)<conf.window:raise ValueError(f"Run {r.name} shorter than window")
            x=windows(scaler.transform(r.x).astype(np.float32),conf.window)
            only_normal=np.lib.stride_tricks.sliding_window_view(r.y,conf.window).max(axis=1)==0
            parts.append((r,x,only_normal))
            counts.append(dict(split=role,run=r.name,first=str(r.time[0]),last=str(r.time[-1]),
                               rows=len(r.y),positive=int(r.y.sum()),windows=len(x),normal_windows=int(only_normal.sum())))
        groups[role]=parts
    # Choose a common subset without materializing millions of large SWaT windows.
    contributors=[(x,np.flatnonzero(ok)) for _,x,ok in groups["train"]]
    bounds=np.cumsum([len(ids) for _,ids in contributors])
    total=int(bounds[-1])
    if total==0:raise ValueError("No fully normal training windows")
    rng=np.random.default_rng(conf.seed)
    chosen=np.sort(rng.choice(total,min(conf.fit_cap,total),replace=False))
    chunks=[]
    offset=0
    for (x,ids),end in zip(contributors,bounds):
        rel=chosen[(chosen>=offset)&(chosen<end)]-offset
        if len(rel): chunks.append(x[ids[rel]])
        offset=end
    train_x=np.concatenate(chunks)
    meta["fit_windows"]=len(train_x)
    np.save(conf.out/"fit_indices.npy",chosen)
    dump(conf.out/"manifest.json",meta)
    pd.DataFrame(counts).to_csv(conf.out/"splits.csv",index=False)
    np.savez(conf.out/"scaler.npz",mean=scaler.mean_,scale=scaler.scale_)
    result=[];events=[];sens=[];individual=[]
    for kind in conf.models:
        print(f"Fitting {kind} on {len(train_x)} windows",flush=True)
        m=fit_model(kind,train_x,conf.epochs,conf.batch,conf.seed,conf.device)
        if isinstance(m,torch.nn.Module):
            torch.save(m.state_dict(),conf.out/f"{kind}.pt")
        else:joblib.dump(m,conf.out/f"{kind}.joblib")
        modes=[("resi_weighted","weighted"),("resi_plain","plain")] if kind=="resi" else [(kind,"plain")]
        for name,mode in modes:
            validation=[]
            for _,x,normal in groups["calibration"]:
                validation.append(score(m,x,mode,conf.score_batch or conf.batch,conf.device)[normal])
            cal=np.concatenate(validation)
            if not len(cal):raise ValueError("No fully normal calibration windows")
            threshold=float(np.quantile(cal,conf.quantile))
            pred,ev,s,sen=collect(m,name,mode,[(r,x) for r,x,_ in groups["test"]],threshold,conf)
            s["parameters"]=sum(p.numel() for p in m.parameters()) if isinstance(m,torch.nn.Module) else np.nan
            s["calibration_windows"]=len(cal)
            pred.to_csv(conf.out/f"predictions_{name}.csv.gz",index=False)
            for run,group in pred.groupby("run"):
                individual.append(dict(model=name,run=run,**summarize(group)))
            result.append(s);events.extend(ev);sens.extend(sen)
            print(f"{name} F1={s['f1']:.4f}, {s['detected_events']}/{s['events']} events",flush=True)
    pd.DataFrame(result).to_csv(conf.out/"metrics.csv",index=False)
    pd.DataFrame(events,columns=["model","run","onset","last_positive","observed_rows","detected","delay_s","onset_already_active","new_alert","new_alert_delay_s"]).to_csv(conf.out/"events.csv",index=False)
    pd.DataFrame(sens).to_csv(conf.out/"sensitivity.csv",index=False)
    pd.DataFrame(individual).to_csv(conf.out/"per_run.csv",index=False)
if __name__=="__main__":
    train(parse())

