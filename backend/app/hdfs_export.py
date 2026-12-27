"""Build a read-only integration snapshot from the user's verified local thesis."""
from pathlib import Path
import hashlib,json,shutil
import pandas as pd
import numpy as np

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def prepare(original,project):
    import torch
    original=Path(original);project=Path(project)
    source=original/"experiments_v2"/"20261222T175312Z"
    comp=source/"lstm_comparison";out=project/"research"/"hdfs_module"
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((source/"manifest.json").read_text())
    data=original/"data"/"Event_traces.csv"
    assert m["dataset_sha256"]==digest(data),"Source dataset hash changed"
    files={source/"feature_schema.json":"feature_schema.json",source/"manifest.json":"if_manifest.json",
        source/"if_sequence.joblib":"if_sequence.joblib",source/"if_sequence_timing.joblib":"if_sequence_timing.joblib",
        source/"shap_summary.csv":"shap_summary.csv",source/"shap_importance.png":"shap_importance.png",
        comp/"lstm_manifest.json":"lstm_manifest.json",comp/"final_verified_metrics.csv":"metrics.csv",
        comp/"final_verified_threshold_tradeoffs.csv":"threshold_tradeoffs.csv",comp/"combined_test_predictions.csv":"full_heldout_predictions.csv",
        comp/"heldout_curves.png":"heldout_curves.png",comp/"confusion_matrices.png":"confusion_matrices.png",
        comp/"lstm_learning_curve.png":"lstm_learning_curve.png",comp/"model_comparison.png":"model_comparison.png",
        original/"reports"/"THESIS_RESULTS_FINAL_V2.pdf":"thesis_results.pdf",original/"reports"/"THESIS_RESULTS_FINAL_V2.docx":"thesis_results.docx"}
    for a,b in files.items():shutil.copy2(a,out/b)
    extractor=original/"pipeline_v2"/"run.py"
    shutil.copy2(extractor,project/"backend"/"app"/"hdfs_feature_reference.py")
    checkpoint=torch.load(comp/"lstm_sequence.pt",map_location="cpu",weights_only=True)
    weights={k:v.detach().cpu().numpy() for k,v in checkpoint["state_dict"].items()}
    np.savez_compressed(out/"lstm_weights.npz",**weights)
    (out/"lstm_config.json").write_text(json.dumps({"vocabulary":checkpoint["vocabulary"],"max_length":checkpoint["max_length"],"threshold":checkpoint["threshold"],"source_checkpoint_sha256":digest(comp/"lstm_sequence.pt")},indent=2))
    pred=pd.read_csv(comp/"combined_test_predictions.csv",dtype={"block_id":str})
    assert len(pred)==m["partitions"]["test"]["rows"] and pred.block_id.is_unique
    pick=pred.sample(n=1000,random_state=42).reset_index(drop=True)
    ids=set(pick.block_id)
    data_cols=["BlockId","Features","TimeInterval","Latency"]
    chunks=[c[c.BlockId.isin(ids)] for c in pd.read_csv(data,usecols=data_cols,dtype={"BlockId":str},chunksize=25000)]
    demo=pd.concat(chunks).set_index("BlockId").loc[pick.block_id].reset_index();assert len(demo)==1000
    demo.to_csv(out/"heldout_demo.csv",index=False)
    pick.to_csv(out/"heldout_demo_expected.csv",index=False)
    assets={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name not in {"integration_manifest.json","replay_verification.json"}}
    manifest={"source_experiment":"20261222T175312Z","dataset_sha256":m["dataset_sha256"],"partitions":m["partitions"],"demo":{"rows":len(pick),"known_failures":int(pick.true_label.sum()),"selection":"Uniform random sample of original locked test predictions (seed 42), all input labels removed."},"extractor_sha256":digest(extractor),"assets_sha256":assets,"model_origin":"Original trained Isolation Forest artifacts and original LSTM checkpoint parameters; no retraining."}
    (out/"integration_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(manifest["demo"]);print("Saved",len(assets),"verified local assets")
if __name__=="__main__":
    import sys
    prepare(sys.argv[1],sys.argv[2])
