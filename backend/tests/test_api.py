import os,tempfile,json,gzip
os.environ["CLOUDLOG_DB"]=os.path.join(tempfile.mkdtemp(),"test.sqlite3")
from fastapi.testclient import TestClient
from app.api import app
from app.parser import CloudTrailParser
def test_api_contract():
    c=TestClient(app)
    assert c.get("/api/health").json()["status"]=="ok"
    assert c.post("/api/upload",files={"file":("bad.json",b"[]")}).status_code==400
    assert c.get("/api/runs/nope").status_code==404
def test_valid_upload_formats_and_custom_reference():
    c=TestClient(app);p=CloudTrailParser()
    ref=[{"eventID":f"ref-{i}","eventTime":f"2025-01-{i//24+1:02d}T{i%24:02d}:00:00Z","eventName":"ListBuckets" if i%2 else "GetObject","user":"demo","sourceIPAddress":"192.0.2.1"} for i in range(144)]
    rows=[{"eventID":f"test-{i}","eventTime":f"2025-02-01T01:00:0{i}Z","eventName":"ConsoleLogin","user":"demo","sourceIPAddress":"203.0.113.1","errorCode":"Denied"} for i in range(4)]
    raw=json.dumps({"Records":rows}).encode();reference=json.dumps({"Records":ref}).encode()
    for name,body in [("sample.json",raw),("sample.json.gz",gzip.compress(raw)),("sample.csv",p.parse(raw,"x.json").to_csv(index=False).encode())]:
        response=c.post("/api/upload",data={"contamination":"0.05"},files={"file":(name,body),"reference":("ref.json",reference)})
        assert response.status_code==200,response.text
        m=response.json()
        assert m["total"]==4 and m["contamination"]==.05 and m["reference"].startswith("User-supplied")
        result=c.get(f'/api/runs/{m["id"]}/events?limit=2').json();assert len(result["events"])==2
        event=c.get(f'/api/runs/{m["id"]}/events/{result["events"][0]["event_id"]}').json()
        assert len(event["contributions"])==14
