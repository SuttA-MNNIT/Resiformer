import time
from datetime import datetime
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from models import score

LAMBDAS=(0.,.1,.25,.5,1.)
def summarize(pred):
    y=pred.label.to_numpy()
    p=pred.alarm.to_numpy()
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    div=lambda n,d: float(n/d) if d else 0.
    return dict(n=len(y),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),
                average_precision=float(average_precision_score(y,pred.score)) if any(y) else np.nan,
                roc_auc=float(roc_auc_score(y,pred.score)) if len(np.unique(y))==2 else np.nan)

def events(run,alarms,window):
    full=np.zeros(len(run.y),dtype=bool)
    full[window-1:]=alarms
    rising=full & ~np.r_[False,full[:-1]]
    bounds=np.diff(np.r_[0,run.y,0])
    rows=[]
    for start,end in zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)):
        hits=np.flatnonzero(full[start:end])
        fresh=np.flatnonzero(rising[start:end])
        delay=float((run.time[start+hits[0]]-run.time[start])/np.timedelta64(1,"s")) if len(hits) else np.nan
        fresh_delay=float((run.time[start+fresh[0]]-run.time[start])/np.timedelta64(1,"s")) if len(fresh) else np.nan
        rows.append(dict(run=run.name,onset=str(run.time[start]),last_positive=str(run.time[end-1]),
                         observed_rows=int(end-start),detected=bool(len(hits)),delay_s=delay,
                         onset_already_active=bool(start>0 and full[start-1] and full[start]),
                         new_alert=bool(len(fresh)),new_alert_delay_s=fresh_delay))
    return rows

def profile(model,x,mode,device,repetitions):
    # Includes array/tensor conversion and host result retrieval; prebuilt scaled windows.
    k=min(64,len(x))
    for _ in range(5): score(model,x[:1],mode,1,device)
    single=[]
    for i in range(repetitions):
        j=i%len(x)
        t=time.perf_counter_ns()
        score(model,x[j:j+1],mode,1,device)
        single.append((time.perf_counter_ns()-t)*1e-6)
    for _ in range(3):score(model,x[:k],mode,k,device)
    start=time.perf_counter_ns()
    for _ in range(repetitions):score(model,x[:k],mode,k,device)
    elapsed=(time.perf_counter_ns()-start)*1e-9
    return dict(latency_p50_ms=float(np.median(single)),latency_p95_ms=float(np.percentile(single,95)),
                batch_size=k,batch_windows_per_s=k*repetitions/elapsed,repetitions=repetitions)

def collect(model,name,mode,parts,threshold,conf):
    preds=[];rows=[]
    for run,x in parts:
        s=score(model,x,mode,conf.score_batch or conf.batch,conf.device)
        alarm=s>threshold
        frame=pd.DataFrame(dict(model=name,run=run.name,timestamp=run.time[conf.window-1:],
                                label=run.y[conf.window-1:],score=s,threshold=threshold,alarm=alarm.astype(int)))
        preds.append(frame)
        for row in events(run,alarm,conf.window):rows.append(dict(model=name,**row))
    pooled=pd.concat(preds,ignore_index=True)
    result=dict(model=name,threshold=float(threshold),**summarize(pooled),events=len(rows),
                detected_events=sum(r["detected"] for r in rows))
    detected=[r["delay_s"] for r in rows if r["detected"]]
    result["mean_delay_s"]=float(np.mean(detected)) if detected else np.nan
    result["new_alert_events"]=sum(r["new_alert"] for r in rows)
    result.update(profile(model,parts[0][1],mode,conf.device,conf.repetitions))
    sensitivity=[dict(model=name,lambda_per_s=l,weighted_f1=(result["f1"] if l==0 else
                 result["f1"]*np.exp(-l*result["mean_delay_s"]))) for l in LAMBDAS]
    return pooled,rows,result,sensitivity

