"""Reproducible retrospective HDFS block anomaly benchmark (v2)."""
import argparse
import hashlib
import json
import platform
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
EVENT_RE = re.compile(r"E[0-9]+")
INPUT = ["BlockId", "Label", "Features", "TimeInterval", "Latency"]

def events(text):
    return EVENT_RE.findall(str(text))

def intervals(text):
    v = str(text).strip().strip("[]")
    if not v:
        return np.empty(0, dtype=np.float64)
    try:
        return np.array([float(x.strip()) for x in v.split(",")], dtype=np.float64)
    except ValueError:
        raise ValueError("Invalid TimeInterval field")

def load(path):
    # Type is outcome-dependent and intentionally never read as a predictor.
    d = pd.read_csv(path, usecols=INPUT, dtype={"BlockId": str, "Label": str})
    labels = d.Label.str.strip()
    if set(labels.unique()) != {"Success", "Fail"}:
        raise ValueError("Unexpected label values")
    if d.BlockId.isna().any() or not d.BlockId.is_unique:
        raise ValueError("Missing or duplicate block identifiers; resolve groups before splitting")
    return d, labels.eq("Fail").to_numpy(dtype=np.int8)

def split(y, n=None, reserve_pilot=False):
    idx = np.arange(len(y))
    if n is not None and n < len(idx):
        idx, _ = train_test_split(idx, train_size=n, stratify=y, random_state=SEED)
    if reserve_pilot:
        if n is not None or len(idx)<=50000: raise ValueError("Full run required for pilot reservation")
        pilot, eligible=train_test_split(idx,train_size=50000,stratify=y,random_state=SEED)
        final_train,rest=train_test_split(eligible,test_size=round(.30*len(idx)),stratify=y[eligible],random_state=SEED+1)
        tr=np.concatenate((pilot,final_train))
    else:
        tr, rest = train_test_split(idx, test_size=.30, stratify=y[idx], random_state=SEED)
    va, te = train_test_split(rest, test_size=.50, stratify=y[rest], random_state=SEED)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    return tr, va, te

def fit_vocab(texts, max_events=40):
    counts = Counter()
    for s in texts:
        counts.update(events(s))
    return [e for e, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_events]]

def extract(d, vocab):
    names = ["event_count", "unique_events", "repeat_fraction", "switch_fraction",
             "mean_gap", "std_gap", "max_gap", "total_gap", "zero_gap_fraction",
             "interval_count", "interval_count_mismatch", "unknown_fraction", "latency"]
    names += [f"count_{e}" for e in vocab]
    names += [f"fraction_{e}" for e in vocab]
    names += [f"first_{e}" for e in vocab] + [f"last_{e}" for e in vocab]
    X = np.zeros((len(d), len(names)), dtype=np.float32)
    mapping = {e:i for i,e in enumerate(vocab)}
    k = len(vocab)
    for i,(s,t,lat) in enumerate(zip(d.Features,d.TimeInterval,d.Latency)):
        seq = events(s)
        gaps = intervals(t)
        if not np.isfinite(gaps).all() or (gaps < 0).any() or not np.isfinite(lat) or lat < 0:
            raise ValueError(f"Invalid nonnegative timing data at row {i}")
        n = len(seq)
        cnt = Counter(seq)
        switches = sum(a != b for a,b in zip(seq,seq[1:]))
        X[i,:13] = [n,len(cnt),1-switches/(n-1) if n>1 else 0,
                    switches/(n-1) if n>1 else 0,
                    gaps.mean() if len(gaps) else 0, gaps.std() if len(gaps) else 0,
                    gaps.max() if len(gaps) else 0, gaps.sum() if len(gaps) else 0,
                    (gaps==0).mean() if len(gaps) else 0,len(gaps),
                    abs(n-len(gaps)),sum(c for e,c in cnt.items() if e not in mapping)/max(n,1),lat]
        for e,c in cnt.items():
            j=mapping.get(e)
            if j is not None:
                X[i,13+j]=c
                X[i,13+k+j]=c/max(n,1)
        if n:
            if seq[0] in mapping: X[i,13+2*k+mapping[seq[0]]]=1
            if seq[-1] in mapping: X[i,13+3*k+mapping[seq[-1]]]=1
    return X,names

def evaluate(y, scores, threshold):
    pred=(scores>threshold).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"threshold":float(threshold),"accuracy":accuracy_score(y,pred),
            "precision_anomaly":precision_score(y,pred,zero_division=0),
            "recall_anomaly":recall_score(y,pred,zero_division=0),
            "f1_anomaly":f1_score(y,pred,zero_division=0),
            "roc_auc":roc_auc_score(y,scores),"pr_auc_average_precision":average_precision_score(y,scores),
            "fpr":float(fp/max(1,fp+tn)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def calibrate(normal_scores, fpr):
    if not len(normal_scores): raise ValueError("No normal validation examples")
    return float(np.quantile(normal_scores,1-fpr,method="higher"))

def forest(name, X, columns, tr, va, te, y, names, fpr, out):
    # X is indexed by original row. Filter constants using NORMAL TRAIN only.
    train=tr[y[tr]==0]
    keep=np.array(columns)[np.ptp(X[train][:,columns],axis=0)>0]
    if not len(keep): raise ValueError("No variable training features")
    model=IsolationForest(n_estimators=100,max_samples=256,contamination="auto",random_state=SEED,n_jobs=2)
    model.fit(X[train][:,keep])
    v=-model.score_samples(X[va][:,keep])
    threshold=calibrate(v[y[va]==0],fpr)
    test=-model.score_samples(X[te][:,keep])
    joblib.dump({"model":model,"feature_names":[names[i] for i in keep],"indices":keep,"threshold":threshold},out/f"{name}.joblib")
    return evaluate(y[te],test,threshold),test,model,keep,v

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def explain(model, X, keep, te, y, scores, threshold, names, out):
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Anomaly-score transformation is nonlinear; TreeExplainer's raw output
    # represents expected isolation path-length, not probability or calibrated score.
    rng=np.random.default_rng(SEED)
    positions=rng.choice(len(te),min(1000,len(te)),replace=False)
    sample=X[te[positions]][:,keep]
    explainer=shap.TreeExplainer(model)
    vals=np.asarray(explainer.shap_values(sample))
    f_names=[names[i] for i in keep]
    summary=pd.Series(np.mean(np.abs(vals),axis=0),index=f_names,name="mean_abs_raw_path_shap").sort_values(ascending=False)
    summary.to_csv(out/"shap_summary.csv")
    case=pd.DataFrame(vals,columns=f_names)
    case.insert(0,"row_index",te[positions])
    case.insert(1,"true_label",y[te[positions]])
    case.insert(2,"anomaly_score",scores[positions])
    case.insert(3,"predicted_anomaly",(scores[positions]>threshold).astype(int))
    case.to_csv(out/"shap_local.csv",index=False)
    top=summary.head(15).sort_values()
    fig,ax=plt.subplots(figsize=(8,5))
    top.plot.barh(ax=ax,color="#22679C")
    ax.set_xlabel("Mean |SHAP| (raw expected path-length scale)")
    ax.set_title("Held-out Isolation Forest explanations")
    fig.tight_layout();fig.savefig(out/"shap_importance.png",dpi=180);plt.close(fig)
    return {"shap_version":shap.__version__,"samples":len(sample),"target":"raw tree path length; not probability or calibrated anomaly score"}

def plots(y, scores, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for name,s in scores.items():
        p,r,_=precision_recall_curve(y,s);fpr,tpr,_=roc_curve(y,s)
        ax[0].plot(r,p,label=f"{name}: AP={average_precision_score(y,s):.3f}")
        ax[1].plot(fpr,tpr,label=f"{name}: AUC={roc_auc_score(y,s):.3f}")
    ax[0].axhline(y.mean(),ls="--",color="gray")
    ax[1].plot([0,1],[0,1],ls="--",color="gray")
    ax[0].set(xlabel="Recall",ylabel="Precision",title="Held-out precision-recall")
    ax[1].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out ROC")
    for a in ax:a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"heldout_curves.png",dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data"/"Event_traces.csv")
    p.add_argument("--max-rows",type=int,default=None,help="Stratified pilot size; omit for full dataset")
    p.add_argument("--target-fpr",type=float,default=.01)
    p.add_argument("--no-shap",action="store_true")
    p.add_argument("--with-lstm",action="store_true")
    p.add_argument("--reserve-pilot",action="store_true",help="Reserve all prior 50k pilot blocks for development/train; final validation and test exclude them")
    p.add_argument("--output",type=Path,default=None)
    args=p.parse_args()
    if not 0<args.target_fpr<1: p.error("target-fpr must be between 0 and 1")
    out=args.output or ROOT/"experiments_v2"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True,exist_ok=False)
    t0=time.time()
    d,y=load(args.data)
    print(f"Loaded {len(d)} blocks; fail prevalence {y.mean():.4%}",flush=True)
    tr,va,te=split(y,args.max_rows,reserve_pilot=args.reserve_pilot)
    # Reindex selected records so pilot feature extraction does not process unused rows.
    chosen=np.concatenate((tr,va,te));d=d.iloc[chosen].reset_index(drop=True);y=y[chosen]
    ntr,nva=len(tr),len(va)
    tr=np.arange(ntr);va=np.arange(ntr,ntr+nva);te=np.arange(ntr+nva,len(d))
    vocab=fit_vocab(d.Features.iloc[tr[y[tr]==0]])
    X,names=extract(d,vocab)
    print(f"Extracted {X.shape[1]} features from {len(d)} selected blocks",flush=True)
    pd.DataFrame({"block_id":d.BlockId,"partition":np.repeat(["train","validation","test"],[len(tr),len(va),len(te)]),"label":y}).to_csv(out/"split_manifest.csv",index=False)
    (out/"feature_schema.json").write_text(json.dumps({"vocabulary":vocab,"features":names,"excluded":["BlockId","Label","Type"]},indent=2))
    # Sequence summaries without latency or timing, then full retrospective timing features.
    seq_cols=[0,1,2,3,11]+list(range(13,len(names)))
    full_cols=list(range(len(names)))
    results={};scoremap={};validation_scores={}
    for name,cols in [("if_sequence",seq_cols),("if_sequence_timing",full_cols)]:
        m,s,model,keep,v=forest(name,X,cols,tr,va,te,y,names,args.target_fpr,out)
        validation_scores[name]=v
        results[name]=m;scoremap[name]=s
        print(name,json.dumps(m),flush=True)
        if name=="if_sequence_timing": explain_args=(model,keep,s,m["threshold"])
    lat=np.log1p(X[:,names.index("latency")])
    med=np.median(lat[tr[y[tr]==0]])
    s=np.abs(lat-med)
    th=calibrate(s[va][y[va]==0],args.target_fpr)
    results["latency_baseline"]=evaluate(y[te],s[te],th)
    scoremap["latency_baseline"]=s[te]
    validation_scores["latency_baseline"]=s[va]
    results["always_normal"]=evaluate(y[te],np.zeros(len(te)),0)
    if args.with_lstm:
        from pipeline_v2.sequence_lstm import run_lstm
        m,s,v,history,train_n=run_lstm(d,y,tr,va,te,vocab,args.target_fpr,out)
        validation_scores["lstm_sequence"]=v
        pd.DataFrame({"epoch":range(1,len(history)+1),"loss":history}).to_csv(out/"lstm_learning_curve.csv",index=False)
        results["lstm_sequence"]=m;scoremap["lstm_sequence"]=s
    pd.DataFrame(results).T.to_csv(out/"metrics.csv")
    from sklearn.metrics import precision_recall_curve
    rows=[]
    for n,v in validation_scores.items():
        for target in (.01,.05,.10):
            th=calibrate(v[y[va]==0],target)
            rows.append({"model":n,"rule":f"validation_normal_fpr_{target:.2f}",**evaluate(y[te],scoremap[n],th)})
        precision,recall,thresholds=precision_recall_curve(y[va],v)
        f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])>0)
        th=float(np.nextafter(thresholds[np.argmax(f1)],-np.inf))
        rows.append({"model":n,"rule":"max_f1_on_validation",**evaluate(y[te],scoremap[n],th)})
    pd.DataFrame(rows).to_csv(out/"threshold_tradeoffs.csv",index=False)
    pred=pd.DataFrame({"block_id":d.BlockId.iloc[te].to_numpy(),"true_label":y[te]})
    for n,s in scoremap.items():
        pred[n+"_score"]=s
        pred[n+"_prediction"]=(s>results[n]["threshold"]).astype(int)
    pred.to_csv(out/"test_predictions.csv",index=False)
    plots(y[te],scoremap,out)
    shap_meta={"status":"not requested"}
    if not args.no_shap:
        try:
            model,keep,s,th=explain_args
            shap_meta=explain(model,X,keep,te,y,s,th,names,out)
        except Exception as exc:
            shap_meta={"status":"failed","error":repr(exc)}
            print("SHAP failed:",repr(exc),flush=True)
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"dataset_sha256":sha256(args.data),
              "python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__,
              "seed":SEED,"target_validation_normal_fpr":args.target_fpr,"pilot":args.max_rows,
              "partitions":{n:{"rows":len(ix),"fail":int(y[ix].sum())} for n,ix in [("train",tr),("validation",va),("test",te)]},
              "prior_pilot_reserved_to_train":args.reserve_pilot,"train_normal_only":True,"retrospective_block_classification":True,"type_excluded":True,"shap":shap_meta,
              "elapsed_seconds":time.time()-t0,"models":results,
              "limitation":"Stratified block-level random split, not temporal or external validation. Full trace and timing features cannot support an early-warning claim."}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Results:",out,flush=True)
    if shap_meta.get("status")=="failed": raise SystemExit(2)

if __name__=="__main__":
    main()
