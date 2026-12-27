"""Run the actual HTTP contract without binding a port, persisting a demo run."""
from fastapi.testclient import TestClient
from .api import app
from pathlib import Path
if __name__=="__main__":
    c=TestClient(app)
    response=c.post("/api/demo?contamination=0.02");response.raise_for_status();m=response.json();rid=m["id"]
    found=c.get(f"/api/runs/{rid}/events?anomaly=true&limit=10").json()
    assert found["count"]==m["anomalies"] and found["events"]
    r=c.get(f'/api/runs/{rid}/events/{found["events"][0]["event_id"]}').json()
    assert len(r["contributions"])==14
    assert abs(r["risk"]-r["base_risk"]-sum(v["shap"] for v in r["contributions"]))<1e-6
    for fmt in ["csv","pdf"]:
        res=c.get(f"/api/runs/{rid}/export.{fmt}");res.raise_for_status()
        assert res.content.startswith(b"%PDF") if fmt=="pdf" else b"event_id" in res.content[:100]
    assert c.get(f"/api/runs/{rid}").json()["total"]==m["total"]
    assert c.post("/api/upload",files={"file":("bad.json",b"[]")}).status_code==400
    print("API demo:",rid,m["total"],m["anomalies"],"filtered count",found["count"],"detail includes all SHAP features; both exports valid")
