from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from app.hdfs_module import read_hdfs,score,MODELS
from app.hdfs_chat import answer
ASSET=Path(__file__).resolve().parents[2]/"research"/"hdfs_module"

def test_parse_ignores_label_derived_columns():
    d=pd.read_csv(ASSET/"heldout_demo.csv").head(8)
    d["Label"]="Fail";d["Type"]="outcome-specific"
    parsed=read_hdfs(d.to_csv(index=False).encode())
    assert set(parsed.columns)=={"BlockId","Features","TimeInterval","Latency"}
    assert "Label" not in parsed and "Type" not in parsed
def test_invalid_block_input():
    with pytest.raises(ValueError):read_hdfs(b"BlockId,Features\nx,[E5]")
    with pytest.raises(ValueError):read_hdfs(b"BlockId,Features,TimeInterval,Latency\na,[invalid],[],0")
def test_three_original_models_replay():
    d=read_hdfs((ASSET/"heldout_demo.csv").read_bytes()).iloc[:20]
    expected=pd.read_csv(ASSET/"heldout_demo_expected.csv").set_index("block_id").loc[d.BlockId]
    for name in MODELS:
        rows,imp=score(d,ASSET,name,"validation_normal_fpr_0.01")
        assert np.allclose([r["score"] for r in rows],expected[name+"_score"].to_numpy(),atol=2e-5)
        assert [int(r["anomaly"]) for r in rows]==expected[name+"_prediction"].tolist()
        if name.startswith("if_"):
            assert imp and rows[0]["contributions"]
            assert abs(rows[0]["risk"]-rows[0]["base_risk"]-sum(x["shap"] for x in rows[0]["contributions"]))<1e-6
        else:assert not imp and rows[0]["reconstruction"] and "contributions" not in rows[0]
def test_demo_provenance():
    import json
    m=json.loads((ASSET/"integration_manifest.json").read_text());v=json.loads((ASSET/"replay_verification.json").read_text())
    assert m["partitions"]["test"]["rows"]==86259 and m["demo"]["rows"]==1000
    assert len(v)==3 and sum(a["prediction_mismatches"] for a in v.values())==0
def test_api_upload_and_context():
    from fastapi.testclient import TestClient
    from app.api import app
    client=TestClient(app);catalog=client.get("/api/thesis/catalog")
    assert catalog.status_code==200 and len(catalog.json()["models"])==3
    d=pd.read_csv(ASSET/"heldout_demo.csv").head(3);d["Label"]="Fail";d["Type"]="test"
    r=client.post("/api/thesis/upload",data={"model":"if_sequence_timing","policy":"max_f1_on_validation"},files={"file":("small.csv",d.to_csv(index=False).encode())})
    assert r.status_code==200,r.text
    run=r.json();assert run["total"]==3 and run["sample_metrics"] is None
    e=client.get(f'/api/thesis/runs/{run["id"]}/events').json()["events"][0]
    row=client.get(f'/api/thesis/runs/{run["id"]}/events/{e["block_id"]}').json()
    assert "ground_truth" not in row and row["contributions"]
    ans=client.post(f'/api/thesis/runs/{run["id"]}/chat',json={"question":"why is this unusual","block_id":e["block_id"]}).json()
    assert e["block_id"] in " ".join(ans["evidence"])
