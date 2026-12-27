"""Verify the integration against original saved held-out scores, not newly invented results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .hdfs_module import MODELS,read_hdfs,score
def verify(asset):
    asset=Path(asset);d=read_hdfs((asset/"heldout_demo.csv").read_bytes());truth=pd.read_csv(asset/"heldout_demo_expected.csv",dtype={"block_id":str}).set_index("block_id").loc[d.BlockId];result={}
    for model in MODELS:
        rows,_=score(d,asset,model,"validation_normal_fpr_0.01")
        new=np.array([r["score"] for r in rows]);expected=truth[model+"_score"].to_numpy()
        diff=np.abs(new-expected);pred=np.array([r["anomaly"] for r in rows],dtype=int);expected_pred=truth[model+"_prediction"].to_numpy()
        maxdiff=float(diff.max());different=int((pred!=expected_pred).sum())
        assert maxdiff< (2e-5 if model=="lstm_sequence" else 1e-8),(model,maxdiff)
        assert different==0,(model,different)
        result[model]={"rows":len(rows),"max_absolute_score_delta":maxdiff,"prediction_mismatches":different,"source":"locked held-out thesis predictions"}
        print(model,json.dumps(result[model]),flush=True)
    (asset/"replay_verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
if __name__=="__main__":
    import sys
    verify(sys.argv[1])
