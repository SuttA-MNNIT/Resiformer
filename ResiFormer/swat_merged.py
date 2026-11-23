"""Load the combined December 2015 SWaT export at its measured one-second cadence."""
import numpy as np
import pandas as pd
from data import Run

BOUNDARY=pd.Timestamp("2015-12-28 10:00:00")
START=pd.Timestamp("2015-12-22 16:30:00")

def read_merged(path,timecol,labelcol):
    frames=[]
    for frame in pd.read_csv(path,chunksize=25000,encoding="utf-8-sig"):
        frame.columns=frame.columns.str.strip()
        if not frame.columns.is_unique: raise ValueError("Repeated header")
        ts=pd.to_datetime(frame.pop(timecol).str.strip(),format="%d/%m/%Y %I:%M:%S %p",errors="raise")
        labels=frame.pop(labelcol).str.strip().str.casefold().map({"attack":1,"normal":0})
        if labels.isna().any():raise ValueError("Unknown label")
        x=frame.astype("float32")
        columns=list(x.columns)
        x.insert(0,"__label",labels.astype("int8"));x.index=ts
        frames.append(x)
    f=pd.concat(frames);del frames
    if len(columns)!=51:raise ValueError("Expected the 51-channel SWaT process export")
    if f.groupby(level=0)["__label"].nunique().max()!=1:raise ValueError("Conflicting timestamp labels")
    # The earlier-starting normal export overlaps a second version after 16:30.
    # Select the later-listed copy at each timestamp and omit the initial drain interval.
    f=f.loc[~f.index.duplicated(keep="last")].sort_index().loc[START:]
    early=f.loc[f.index<BOUNDARY];later=f.loc[f.index>=BOUNDARY]
    if early.empty or later.empty or early["__label"].any():raise ValueError("Invalid normal or evaluation interval")
    pos=int(.8*len(early))
    columns=[c for c in columns if early[c].iloc[:pos].notna().any()]
    if not columns:raise ValueError("No observed training channels")
    def contiguous(name,part):
        elapsed=part.index.to_series().diff().dt.total_seconds()
        out=[]
        for n,(_,group) in enumerate(part.groupby(elapsed.gt(1).cumsum(),sort=False),1):
            values=group[columns].to_numpy(dtype="float32")
            if not np.isfinite(values).all():raise ValueError("Missing or infinite value in a retained channel")
            out.append(Run(f"{name}-{n:02d}",group.index.to_numpy(dtype="datetime64[ns]"),
                           values,group["__label"].to_numpy(dtype="int8")))
        return out
    return columns,(contiguous("train",early.iloc[:pos]),contiguous("calibration",early.iloc[pos:]),contiguous("evaluation",later))

