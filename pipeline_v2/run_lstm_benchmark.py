"""Run a true sequence LSTM and consolidate results on the locked final holdout."""
import argparse
import json
import platform
import time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline_v2.run import ROOT,load,sha256,plots,calibrate,evaluate
from pipeline_v2.sequence_lstm import run_lstm

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data"/"Event_traces.csv")
    p.add_argument("--output",type=Path,default=None)
    a=p.parse_args()
    b=a.baseline.resolve()
    manifest=json.loads((b/"manifest.json").read_text())
    if not manifest.get("prior_pilot_reserved_to_train"):raise ValueError("Baseline must use locked final holdout")
    if manifest["dataset_sha256"]!=sha256(a.data):raise ValueError("Dataset hash changed")
    d,y=load(a.data)
    splits=pd.read_csv(b/"split_manifest.csv",dtype={"block_id":str})
    order=pd.Index(d.BlockId).get_indexer(splits.block_id)
    if (order<0).any() or len(set(order))!=len(d):raise ValueError("Split id mismatch")
    d=d.iloc[order].reset_index(drop=True);y=y[order]
    if not np.array_equal(y,splits.label.to_numpy()):raise ValueError("Label mismatch")
    tr=np.flatnonzero(splits.partition.eq("train"));va=np.flatnonzero(splits.partition.eq("validation"));te=np.flatnonzero(splits.partition.eq("test"))
    assert len(tr)+len(va)+len(te)==len(d)
    vocab=json.loads((b/"feature_schema.json").read_text())["vocabulary"]
    out=a.output or b/"lstm_comparison"
    out.mkdir(exist_ok=False)
    t0=time.time()
    m,s,v,history,train_n=run_lstm(d,y,tr,va,te,vocab,manifest["target_validation_normal_fpr"],out)
    print("LSTM held-out metrics",json.dumps(m),flush=True)
    metrics=pd.read_csv(b/"metrics.csv",index_col=0)
    metrics.loc["lstm_sequence"]=pd.Series(m)
    metrics.to_csv(out/"combined_metrics.csv")
    old=pd.read_csv(b/"test_predictions.csv",dtype={"block_id":str})
    if not np.array_equal(old.block_id.to_numpy(),d.BlockId.iloc[te].to_numpy()) or not np.array_equal(old.true_label.to_numpy(),y[te]):raise ValueError("Test alignment mismatch")
    old["lstm_sequence_score"]=s;old["lstm_sequence_prediction"]=(s>m["threshold"]).astype(int)
    old.to_csv(out/"combined_test_predictions.csv",index=False)
    scores={c.removesuffix("_score"):old[c].to_numpy() for c in old if c.endswith("_score")}
    plots(y[te],scores,out)
    precision,recall,thresholds=precision_recall_curve(y[va],v)
    f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])>0)
    trade=pd.read_csv(b/"threshold_tradeoffs.csv")
    rows=[]
    for target in (.01,.05,.10):
        th=calibrate(v[y[va]==0],target)
        rows.append({"model":"lstm_sequence","rule":f"validation_normal_fpr_{target:.2f}",**evaluate(y[te],s,th)})
    th=float(np.nextafter(thresholds[np.argmax(f1)],-np.inf))
    rows.append({"model":"lstm_sequence","rule":"max_f1_on_validation",**evaluate(y[te],s,th)})
    trade=pd.concat([trade,pd.DataFrame(rows)],ignore_index=True)
    trade.to_csv(out/"combined_threshold_tradeoffs.csv",index=False)
    pd.DataFrame({"epoch":range(1,len(history)+1),"normal_train_reconstruction_loss":history}).to_csv(out/"lstm_learning_curve.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(range(1,len(history)+1),history,marker="o");ax.set(xlabel="Epoch",ylabel="Mean masked cross-entropy",title="LSTM normal training reconstruction loss");fig.tight_layout();fig.savefig(out/"lstm_learning_curve.png",dpi=180);plt.close(fig)
    models=metrics.drop(index="always_normal")
    fig,ax=plt.subplots(figsize=(9,5))
    models[["precision_anomaly","recall_anomaly","f1_anomaly","pr_auc_average_precision","roc_auc"]].plot.bar(ax=ax)
    ax.set(ylabel="Metric",ylim=(0,1),title="Held-out model comparison (1% validation normal FPR)")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"model_comparison.png",dpi=180);plt.close(fig)
    policy={"baseline":str(b),"dataset_sha256":manifest["dataset_sha256"],"python":platform.python_version(),"torch":torch.__version__,"device":"cpu","epochs":len(history),"train_normal_sample":train_n,"max_sequence_length":128,"long_traces":"first 64 and last 64 events","seed":42,"elapsed_seconds":time.time()-t0,"test_rows":len(te),"test_anomalies":int(y[te].sum()),"metrics":m}
    (out/"lstm_manifest.json").write_text(json.dumps(policy,indent=2))
    def table(frame,include_rule=False):
        heading="| Model |"+(" Rule |" if include_rule else "")+" Accuracy | Precision | Recall | F1 | AP (PR-AUC) | ROC-AUC | FPR | TP | FP | FN | TN |"
        sep="|"+"---|"*(13 if include_rule else 12)
        lines=[heading,sep]
        for idx,r in frame.iterrows():
            name=str(r["model"]) if include_rule else str(idx)
            row=[name]+([str(r["rule"])] if include_rule else [])+[f"{r[x]:.4f}" for x in ["accuracy","precision_anomaly","recall_anomaly","f1_anomaly","pr_auc_average_precision","roc_auc","fpr"]]+[str(int(r[x])) for x in ["tp","fp","fn","tn"]]
            lines.append("| "+" | ".join(row)+" |")
        return "\n".join(lines)
    shap=pd.read_csv(b/"shap_summary.csv") if (b/"shap_summary.csv").exists() else None
    summary=["# Corrected thesis experimental results", "", "## Data and protocol",
    "HDFS block event traces. Label and BlockId are excluded from predictors; Type is excluded because its missingness was perfectly associated with the observed label. Models are trained on normal data only. All 50,000 previously examined pilot blocks were reserved for development/training; final validation/test are disjoint from those blocks. Thresholds are calibrated on validation only; final test is held out.",
    f"Total blocks: {len(d):,}. Train: {len(tr):,} ({y[tr].sum():,} anomalies excluded from fitting); validation: {len(va):,} ({y[va].sum():,} anomalies); test: {len(te):,} ({y[te].sum():,} anomalies).",
    "## Primary operating point: 1% validation normal FPR",table(metrics),"",
    "## Secondary operating points: chosen using validation only",table(trade,True),"",
    "## Explainability and figures",
    "SHAP TreeExplainer was applied to a held-out sample. It explains raw expected isolation path-length rather than calibrated anomaly scores or probabilities. Feature attributions are associative, not causal. See the actual SHAP CSV and figure in the parent experiment folder.",
    "## LSTM design",f"Normal-only sequence reconstruction using an embedding, LSTM encoder, repeated latent vector and LSTM decoder; masked cross-entropy excludes padding. {train_n:,} normal training blocks, five epochs, max length 128 (first and last 64 for long traces). No label/Type input and no threshold tuning on test.",
    "## Limitations","Retrospective block-level detection, not a prospective real-time intrusion detector. Random stratified block partition rather than temporal/external validation. Report this explicitly. The LSTM sample cap and long-sequence truncation are limitations. These measured results replace the prior unsupported experimental plots; no fabricated numbers are used.",
    f"Dataset SHA-256: {manifest['dataset_sha256']}", "See combined test predictions, CSV metrics, threshold tradeoffs, manifests and real plots for complete reproducibility."]
    if shap is not None:summary.insert(summary.index("## LSTM design"),"Top raw-path SHAP features: "+", ".join(f"{row.iloc[0]} ({float(row.iloc[1]):.4f})" for _,row in shap.head(5).iterrows())+".")
    (out/"THESIS_RESULTS_V2.md").write_text("\n\n".join(summary),encoding="utf-8")
    print("Combined results written to",out,flush=True)

if __name__=="__main__":main()
