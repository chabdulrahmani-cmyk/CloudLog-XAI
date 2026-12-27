"""HDFS thesis inference, separate from AWS CloudTrail analysis.

Original verified model artifacts and feature extractor are copied from the thesis.
No uploaded joblib or checkpoint is ever loaded. Labels and Type are never read for scoring.
"""
from pathlib import Path
from functools import lru_cache
import json,io,re
import numpy as np
import pandas as pd
import joblib
import shap
from threadpoolctl import threadpool_limits
from sklearn.ensemble._iforest import _average_path_length
from .hdfs_feature_reference import extract,events

MAX_HDFS_BYTES=60*1024*1024
MAX_HDFS_ROWS=5000
MODELS={"if_sequence_timing":"Isolation Forest + sequence/timing","if_sequence":"Isolation Forest + sequence","lstm_sequence":"LSTM Autoencoder (sequence)"}
POLICIES={"validation_normal_fpr_0.01":"1% normal-validation FPR (primary)","validation_normal_fpr_0.05":"5% normal-validation FPR","validation_normal_fpr_0.10":"10% normal-validation FPR","max_f1_on_validation":"Maximum F1 on validation"}
SEQ_PATTERN=re.compile(r"^\[\s*E[0-9]+(?:\s*,\s*E[0-9]+)*\s*\]$")
COLS=["BlockId","Features","TimeInterval","Latency"]
def read_hdfs(raw:bytes):
    if not raw or len(raw)>MAX_HDFS_BYTES:raise ValueError("Choose an HDFS CSV up to 60 MiB")
    try:
        d=pd.read_csv(io.BytesIO(raw),usecols=COLS,dtype={"BlockId":str,"Features":str,"TimeInterval":str},keep_default_na=False,nrows=MAX_HDFS_ROWS+1)
    except (ValueError,pd.errors.ParserError,UnicodeError) as e:
        raise ValueError("CSV requires BlockId, Features, TimeInterval and Latency columns") from e
    if not 1<=len(d)<=MAX_HDFS_ROWS:raise ValueError("Upload 1–5,000 HDFS block traces per analysis")
    if not d.BlockId.str.strip().astype(bool).all() or not d.BlockId.is_unique or d.BlockId.str.len().max()>256:raise ValueError("BlockId must be unique and nonempty (max 256 characters)")
    if not d.Features.map(lambda x:len(x)<=100000 and bool(SEQ_PATTERN.fullmatch(x))).all():raise ValueError("Features must be bracketed event tokens such as [E5,E22,E5]")
    if d.TimeInterval.str.len().max()>100000:raise ValueError("TimeInterval exceeds supported length")
    d.Latency=pd.to_numeric(d.Latency,errors="coerce")
    if not np.isfinite(d.Latency).all() or (d.Latency<0).any():raise ValueError("Latency must be finite and nonnegative")
    return d
def _json(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def _clean_frame(path):
    d=pd.read_csv(path);d=d.rename(columns={d.columns[0]:"model"}) if d.columns[0].startswith("Unnamed") else d
    return json.loads(d.to_json(orient="records"))
def catalog(asset):
    asset=Path(asset);m=_json(asset/"integration_manifest.json")
    return {"title":"Thesis Research | HDFS Block Anomaly Detection","scope":"Retrospective completed HDFS block traces; not CloudTrail identity events and not real-time early warning.",
            "manifest":m,"models":MODELS,"policies":POLICIES,"metrics":_clean_frame(asset/"metrics.csv"),"tradeoffs":_clean_frame(asset/"threshold_tradeoffs.csv"),
            "if_manifest":_json(asset/"if_manifest.json"),"lstm_manifest":_json(asset/"lstm_manifest.json"),
            "global_shap":_clean_frame(asset/"shap_summary.csv"),"replay":_json(asset/"replay_verification.json") if (asset/"replay_verification.json").exists() else None}
@lru_cache(maxsize=4)
def _if(asset,model):
    if model not in {"if_sequence_timing","if_sequence"}:raise ValueError("Unknown Isolation Forest")
    return joblib.load(Path(asset)/(model+".joblib"))
@lru_cache(maxsize=2)
def _lstm(asset):
    config=_json(Path(asset)/"lstm_config.json")
    with np.load(Path(asset)/"lstm_weights.npz",allow_pickle=False) as z: weights={k:z[k] for k in z.files}
    return config,weights
def threshold(asset,model,policy):
    if model not in MODELS or policy not in POLICIES:raise ValueError("Unsupported model or threshold policy")
    t=pd.read_csv(Path(asset)/"threshold_tradeoffs.csv")
    hits=t[(t.model==model)&(t.rule==policy)]
    if len(hits)!=1:raise ValueError("Missing verified threshold")
    return float(hits.threshold.iloc[0])
def _sigmoid(x):return 1/(1+np.exp(-np.clip(x,-50,50)))
def _step(x,h,c,w_ih,w_hh,b_ih,b_hh):
    gates=x@w_ih.T+b_ih+h@w_hh.T+b_hh
    i,f,g,o=np.split(gates,4,axis=1)
    c=_sigmoid(f)*c+_sigmoid(i)*np.tanh(g)
    h=_sigmoid(o)*np.tanh(c)
    return h,c
def lstm_scores(d,asset):
    config,w=_lstm(str(asset));vocab=config["vocabulary"];enc={e:i+2 for i,e in enumerate(vocab)}
    max_len=int(config["max_length"]);hidden=w["encoder.weight_hh_l0"].shape[1]
    sequences=[events(s) for s in d.Features]
    tokenlist=[seq if len(seq)<=max_len else seq[:max_len//2]+seq[-max_len//2:] for seq in sequences]
    scores=[];diagnostic=[]
    with threadpool_limits(limits=1):
        for start in range(0,len(sequences),128):
            batch=tokenlist[start:start+128];n=len(batch);lengths=np.array([len(x) for x in batch]);steps=max(1,int(lengths.max()))
            arr=np.zeros((n,steps),dtype=np.int64)
            for i,seq in enumerate(batch):arr[i,:len(seq)]=[enc.get(e,1) for e in seq]
            h=np.zeros((n,hidden),np.float32);c=h.copy()
            for t in range(steps):
                hn,cn=_step(w["embedding.weight"][arr[:,t]],h,c,w["encoder.weight_ih_l0"],w["encoder.weight_hh_l0"],w["encoder.bias_ih_l0"],w["encoder.bias_hh_l0"])
                active=(t<lengths)[:,None];h=np.where(active,hn,h);c=np.where(active,cn,c)
            z=h.copy();h=np.zeros_like(h);c=np.zeros_like(c);losses=np.zeros((n,steps),np.float32)
            for t in range(steps):
                h,c=_step(z,h,c,w["decoder.weight_ih_l0"],w["decoder.weight_hh_l0"],w["decoder.bias_ih_l0"],w["decoder.bias_hh_l0"])
                logits=h@w["head.weight"].T+w["head.bias"];mx=logits.max(axis=1)
                loss=mx+np.log(np.exp(logits-mx[:,None]).sum(axis=1))-logits[np.arange(n),arr[:,t]]
                losses[:,t]=np.where(t<lengths,loss,0)
            scores.extend(losses.sum(axis=1)/np.maximum(lengths,1))
            for i,seq in enumerate(batch):
                top=sorted(range(len(seq)),key=lambda j:float(losses[i,j]),reverse=True)[:5]
                diagnostic.append([{"position":int(j+1),"token":seq[j],"loss":float(losses[i,j])} for j in top])
    return np.asarray(scores,dtype=float),diagnostic
def score(d,asset,model,policy):
    asset=Path(asset);th=threshold(asset,model,policy);schema=_json(asset/"feature_schema.json")
    vocab=schema["vocabulary"];X,names=extract(d,vocab)
    if names!=schema["features"]:raise RuntimeError("Thesis feature schema mismatch")
    if not np.isfinite(X).all():raise ValueError("Invalid extracted feature values")
    if model.startswith("if_"):
        pack=_if(str(asset),model);model_obj=pack["model"];idx=pack["indices"];x=X[:,idx]
        if [names[i] for i in idx]!=pack["feature_names"]:raise RuntimeError("Thesis model feature order mismatch")
        scores=-model_obj.score_samples(x)
        exp=shap.TreeExplainer(model_obj);sv=-np.asarray(exp.shap_values(x,check_additivity=False));base=-float(np.asarray(exp.expected_value).reshape(-1)[0])
        c=float(_average_path_length(np.array([model_obj.max_samples_]))[0]);risk=base+sv.sum(axis=1)
        if not np.allclose(np.exp2(risk/c),scores,rtol=1e-6,atol=1e-6):raise RuntimeError("HDFS SHAP reconstruction mismatch")
        global_imp=[{"feature":names[k],"importance":float(abs(sv[:,j]).mean())} for j,k in enumerate(idx)]
        global_imp.sort(key=lambda a:a["importance"],reverse=True)
    else:
        scores,diagnostic=lstm_scores(d,asset);global_imp=[]
    rows=[]
    for i,r in enumerate(d.itertuples(index=False)):
        block=r.BlockId;seq=events(r.Features);s=float(scores[i]);flag=s>th
        row={"block_id":block,"score":s,"anomaly":bool(flag),"threshold":th,"event_count":len(seq),"latency":float(r.Latency),"sequence_preview":seq[:20],"model":model}
        status="Flagged as unusual" if flag else "Not flagged"
        if model.startswith("if_"):
            values=[{"feature":names[k],"value":float(x[i,j]),"shap":float(sv[i,j])} for j,k in enumerate(idx)];values.sort(key=lambda a:abs(a["shap"]),reverse=True)
            positives=[a for a in values if a["shap"]>0][:3];negatives=[a for a in values if a["shap"]<0][:2]
            def phrase(a):return f"{a['feature']} = {a['value']:.3g} (risk contribution {a['shap']:+.3f})"
            row.update(base_risk=base,risk=float(risk[i]),contributions=values,
                explanation=f"{status}. Score {s:.4f}; threshold {th:.4f}. Factors increasing risk: "+("; ".join(map(phrase,positives)) or "none")+". Factors decreasing risk: "+("; ".join(map(phrase,negatives)) or "none")+". SHAP explains model risk, not a proven fault or attack.")
        else:
            row.update(reconstruction=diagnostic[i],reconstruction_length=min(len(seq),128),truncated=len(seq)>128,
                explanation=f"{status}. Mean masked token reconstruction loss {s:.4f}; threshold {th:.4f}. The LSTM was trained on normal event sequences. Positions with high token loss were harder for the model to reconstruct. These are token-loss diagnostics, not SHAP or evidence of a specific attack.")
        rows.append(row)
    return rows,global_imp
