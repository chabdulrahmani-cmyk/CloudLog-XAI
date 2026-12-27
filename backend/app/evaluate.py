"""Fixed chronological train/validation/test experiment; test labels only joined after scoring."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score,recall_score,f1_score,precision_recall_curve,average_precision_score,roc_auc_score,auc,confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .parser import load_file
from .model import Detector
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data";OUT=ROOT/"research"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def calculate(name,y,score,pred):
    p,r,_=precision_recall_curve(y,score);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"model":name,"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"pr_auc":float(auc(r,p)),"average_precision":float(average_precision_score(y,score)),"roc_auc":float(roc_auc_score(y,score)),"fpr":float(fp/(fp+tn)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
def rule_score(x):
    return ((x.failed_logins_5m>=3).astype(int)+(x.privilege_change==1).astype(int)+((x.new_source_ip==1)&(x.unusual_hour==1)).astype(int)+(x.data_reads_5m>=10).astype(int)+((x.error_rate_5m>=.5)&(x.requests_per_user_5m>=5)).astype(int))
def run():
    OUT.mkdir(exist_ok=True)
    train,val,test=[load_file(DATA/f"{s}.json") for s in ["train","validation","final_test"]]
    assert train.timestamp.max()<val.timestamp.min()<val.timestamp.max()<test.timestamp.min()
    assert not set(train.event_id)&set(val.event_id) and not set(train.event_id)&set(test.event_id) and not set(val.event_id)&set(test.event_id)
    detector=Detector(.02).fit(train,val); x=detector.features.transform(test)
    scores=detector.score(x); flags=scores>detector.threshold; rules=rule_score(x); rule_flags=rules>=1
    shap_values,risk=detector.explain(x)
    test_scored=pd.DataFrame({"event_id":test.event_id,"if_score":scores,"if_anomaly":flags,"rule_score":rules,"rule_anomaly":rule_flags})
    # First use of held-out ground-truth labels.
    truth=pd.read_csv(DATA/"final_test_labels.csv")
    merged=test_scored.merge(truth,on="event_id",how="inner",validate="one_to_one")
    assert len(merged)==len(test)==len(truth)
    y=merged.label.to_numpy()
    metrics=[calculate("Isolation Forest",y,scores,flags),calculate("Rule baseline",y,rules,rule_flags)]
    scenario=[{"scenario":s,"total":len(g),"detected":int(g.if_anomaly.sum()),"recall":float(g.if_anomaly.mean()),"rule_detected":int(g.rule_anomaly.sum())} for s,g in merged[merged.label==1].groupby("scenario")]
    merged.to_csv(OUT/"cloudtrail_test_predictions.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"cloudtrail_metrics.csv",index=False)
    pd.DataFrame(scenario).to_csv(OUT/"cloudtrail_scenarios.csv",index=False)
    pd.DataFrame({"feature":x.columns,"mean_abs_shap":abs(shap_values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False).to_csv(OUT/"cloudtrail_shap.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for model,score in [("Isolation Forest",scores),("Rules",rules)]:
        p,r,_=precision_recall_curve(y,score);ax.plot(r,p,label=model)
    ax.axhline(y.mean(),color="gray",ls="--",label="Prevalence");ax.set(xlabel="Recall",ylabel="Precision",title="Held-out synthetic CloudTrail PR curves");ax.legend();fig.tight_layout();fig.savefig(OUT/"cloudtrail_pr.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));s=pd.DataFrame(scenario).set_index("scenario");s["rule_recall"]=s.rule_detected/s.total;s[["recall","rule_recall"]].plot.bar(ax=ax,color=["#217d85","#a1c5cb"]);ax.set(ylabel="Recall",ylim=(0,1.05),title="Synthetic scenario recall");ax.tick_params(axis="x",rotation=15);fig.tight_layout();fig.savefig(OUT/"cloudtrail_scenarios.png",dpi=160);plt.close(fig)
    manifest={"seed":42,"final_test_seed":73,"profile_events":detector.profile_events,"model_train_events":detector.model_train_events,"train":len(train),"validation":len(val),"test":len(test),"test_anomalies":int(y.sum()),"contamination":.02,"threshold":detector.threshold,"data_sha256":{p.name:sha(p) for p in [DATA/"train.json",DATA/"validation.json",DATA/"final_test.json",DATA/"final_test_labels.csv"]},"shap_sign":"positive increases negative expected path length; monotonic increase in anomaly score","rule":"one or more preset rules triggered; PR-AUC uses total rule count"}
    (OUT/"cloudtrail_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    research={"note":"Synthetic CloudTrail results do not establish real-world attack detection. HDFS results are imported unchanged from verified thesis experiments. Both use held-out predictions.","cloudtrail":{"description":f"{detector.profile_events:,} warm-up profile; {detector.model_train_events:,} model training; {len(val):,} validation; {len(test):,} test events including {int(y.sum())} injected labels. Fresh final test generated with seed 73; threshold calibrated on normal validation at 2%.","metrics":metrics,"scenario":scenario}}
    hdfs=OUT/"hdfs_verified_metrics.csv"
    if hdfs.exists():
        table=pd.read_csv(hdfs);hm=[]
        for _,r in table.iterrows():
            hm.append({"model":r.iloc[0],"precision":r.precision_anomaly,"recall":r.recall_anomaly,"f1":r.f1_anomaly,"pr_auc":None if pd.isna(r.pr_auc_trapezoidal) else r.pr_auc_trapezoidal,"roc_auc":r.roc_auc})
        research["hdfs"]={"description":"86,259 held-out HDFS blocks; preset 1% normal-validation false-positive target. Existing experiment, not retrained by CloudLog XAI.","source_sha256":sha(hdfs),"metrics":hm}
    (OUT/"research.json").write_text(json.dumps(research,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(metrics,indent=2));print(json.dumps(scenario,indent=2))
if __name__=="__main__":run()
