from pathlib import Path
import sqlite3, json, os, uuid, csv, io
from contextlib import closing
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from .parser import CloudTrailParser, load_file, MAX_BYTES
from .model import Detector
from .chat import explain_question
from .llm_chat import enhance, cloud_cards
from pydantic import BaseModel, Field
ROOT=Path(os.environ.get("CLOUDLOG_ROOT",Path(__file__).resolve().parents[2]))
DATA=ROOT/"data"
DB=Path(os.environ.get("CLOUDLOG_DB",ROOT/"storage"/"cloudlog.sqlite3"))
DB.parent.mkdir(parents=True,exist_ok=True)
app=FastAPI(title="CloudLog XAI",version="1.0")
app.add_middleware(CORSMiddleware,allow_origins=["http://127.0.0.1:5173","http://localhost:5173"],allow_methods=["GET","POST"],allow_headers=["*"])
def conn():
    db=sqlite3.connect(DB,timeout=30)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db
def init():
    with closing(conn()) as db,db:
        db.executescript("""CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,meta TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events(run_id TEXT NOT NULL,event_id TEXT NOT NULL,ts TEXT NOT NULL,user TEXT NOT NULL,api TEXT NOT NULL,score REAL NOT NULL,anomaly INTEGER NOT NULL,body TEXT NOT NULL,PRIMARY KEY(run_id,event_id), FOREIGN KEY(run_id) REFERENCES runs(id));
        CREATE INDEX IF NOT EXISTS event_lookup ON events(run_id,anomaly,score);""")
init()
def load_run(run_id):
    with closing(conn()) as db:
        r=db.execute("SELECT meta FROM runs WHERE id=?",(run_id,)).fetchone()
    if r is None: raise HTTPException(404,"Unknown run")
    return json.loads(r["meta"])
def run_analysis(events, contamination, filename, reference=None):
    if reference is None:
        train=load_file(DATA/"train.json");val=load_file(DATA/"validation.json")
        source="Synthetic demonstration reference"
    else:
        if len(reference)<100: raise ValueError("Reference needs at least 100 known-normal events")
        if set(events.event_id)&set(reference.event_id): raise ValueError("Reference and analyzed logs contain overlapping event IDs")
        cut=int(len(reference)*.8);train=reference.iloc[:cut];val=reference.iloc[cut:]
        if val.timestamp.max()>=events.timestamp.min(): raise ValueError("Reference must end before the analyzed logs begin")
        source="User-supplied reference (assumed normal)"
    detector=Detector(contamination).fit(train,val)
    rows,importance=detector.analyze(events)
    # Hourly buckets are actual UTC timestamps.
    timeline={}
    for r in rows:
        hour=r["timestamp"][:13]+":00Z"
        p=timeline.setdefault(hour,{"time":hour,"normal":0,"anomalous":0})
        p["anomalous" if r["anomaly"] else "normal"]+=1
    rid=uuid.uuid4().hex
    n=sum(r["anomaly"] for r in rows)
    meta={"id":rid,"filename":Path(filename).name,"total":len(rows),"anomalies":n,"normal":len(rows)-n,"contamination":contamination,"threshold":detector.threshold,"reference":source,"train_events":len(train),"profile_events":detector.profile_events,"model_train_events":detector.model_train_events,"validation_events":len(val),"importance":importance,"timeline":list(timeline.values()),"users":events.user.nunique().item() if hasattr(events.user.nunique(),"item") else int(events.user.nunique())}
    with closing(conn()) as db,db:
        db.execute("INSERT INTO runs VALUES (?,?)",(rid,json.dumps(meta)))
        db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",[(rid,r["event_id"],r["timestamp"],r["user"],r["api"],r["score"],r["anomaly"],json.dumps(r)) for r in rows])
    return meta
@app.get("/api/health")
def health(): return {"status":"ok","name":"CloudLog XAI"}
@app.post("/api/demo")
def demo(contamination:float=Query(.02,ge=.001,le=.25)):
    return run_analysis(load_file(DATA/"final_test.json"),contamination,"synthetic-cloudtrail.json")
@app.get("/api/sample")
def sample(): return FileResponse(DATA/"sample.json.gz",filename="sample-cloudtrail.json.gz",media_type="application/gzip")
@app.post("/api/upload")
def upload(file:UploadFile=File(...), contamination:float=Form(.02), reference:UploadFile|None=File(None)):
    try:
        parser=CloudTrailParser()
        events=parser.parse(file.file.read(MAX_BYTES+1),file.filename or "")
        ref=parser.parse(reference.file.read(MAX_BYTES+1),reference.filename or "") if reference else None
        return run_analysis(events,contamination,file.filename or "upload",ref)
    except (ValueError,UnicodeError,OSError,TypeError,OverflowError) as exc: raise HTTPException(400,str(exc))
@app.get("/api/runs")
def runs():
    with closing(conn()) as db:
        return [json.loads(r["meta"]) for r in db.execute("SELECT meta FROM runs ORDER BY rowid DESC LIMIT 25")]
@app.get("/api/runs/{run_id}")
def summary(run_id:str): return load_run(run_id)
@app.get("/api/runs/{run_id}/events")
def events(run_id:str, anomaly:bool|None=None, q:str="", offset:int=Query(0,ge=0),limit:int=Query(50,ge=1,le=200)):
    load_run(run_id)
    where="run_id=?"; params=[run_id]
    if anomaly is not None: where+=" AND anomaly=?";params.append(int(anomaly))
    if q: where+=" AND (user LIKE ? OR api LIKE ? OR event_id LIKE ?)";params.extend(["%"+q+"%"]*3)
    with closing(conn()) as db:
        count=db.execute("SELECT COUNT(*) FROM events WHERE "+where,params).fetchone()[0]
        rows=db.execute("SELECT body FROM events WHERE "+where+" ORDER BY score DESC,event_id LIMIT ? OFFSET ?",params+[limit,offset]).fetchall()
    results=[]
    for row in rows:
        r=json.loads(row["body"]);r.pop("contributions");results.append(r)
    return {"count":count,"events":results}
@app.get("/api/runs/{run_id}/events/{event_id}")
def detail(run_id:str,event_id:str):
    with closing(conn()) as db:
        r=db.execute("SELECT body FROM events WHERE run_id=? AND event_id=?",(run_id,event_id)).fetchone()
    if r is None: raise HTTPException(404,"Unknown event")
    return json.loads(r["body"])
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    event_id: str | None = Field(default=None, max_length=512)
    history: list[str] = Field(default_factory=list, max_length=2)

@app.post("/api/runs/{run_id}/chat")
def chat(run_id: str, request: ChatRequest):
    run=load_run(run_id)
    event=detail(run_id,request.event_id) if request.event_id else None
    with closing(conn()) as db:
        top=db.execute("SELECT body FROM events WHERE run_id=? AND anomaly=1 ORDER BY score DESC,event_id LIMIT 1",(run_id,)).fetchone()
    highest=json.loads(top["body"]) if top else None
    base=explain_question(request.question,run,event,highest)
    selected=highest if highest and base.get("event_id")==highest["event_id"] else event
    return enhance(request.question,base,cloud_cards(run,selected),[x[:500] for x in request.history])

def all_rows(run_id):
    with closing(conn()) as db:
        return [json.loads(r["body"]) for r in db.execute("SELECT body FROM events WHERE run_id=? ORDER BY score DESC",(run_id,))]
def safe_cell(v):
    if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")): return "'"+v
    return v
@app.get("/api/runs/{run_id}/export.csv")
def export_csv(run_id:str):
    load_run(run_id); rows=all_rows(run_id)
    out=io.StringIO(); keys=["event_id","timestamp","user","source_ip","api","service","region","error","score","anomaly","explanation"]
    writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader()
    for r in rows: writer.writerow({k:safe_cell(r[k]) for k in keys})
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=cloudlog-results.csv"})
@app.get("/api/runs/{run_id}/export.pdf")
def export_pdf(run_id:str):
    m=load_run(run_id); rows=all_rows(run_id);buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=A4)
    width,height=A4; y=height-54
    def line(text,size=10,bold=False):
        nonlocal y
        font="Helvetica-Bold" if bold else "Helvetica"
        for part in simpleSplit(str(text),font,size,width-80):
            if y<50: c.showPage();y=height-54
            c.setFont(font,size);c.drawString(40,y,part);y-=size+5
    line("CloudLog XAI | Anomaly Detection Report",18,True)
    line(f'Events: {m["total"]}  |  Flagged: {m["anomalies"]}  |  Threshold: {m["threshold"]:.4f}',11)
    line(m["reference"]);line("Positive SHAP contributions increase negative expected path length (anomaly risk).")
    line("Anomaly detections",14,True)
    for r in rows:
        if not r["anomaly"]: continue
        line(f'{r["timestamp"]} | {r["api"]} | {r["user"]} | {r["score"]:.3f}',10,True)
        line(r["explanation"],9);y-=5
    if not m["anomalies"]:line("No anomalies flagged.")
    c.save();buf.seek(0)
    return StreamingResponse(buf,media_type="application/pdf",headers={"Content-Disposition":"attachment; filename=cloudlog-results.pdf"})
@app.get("/api/research/figure/{name}")
def figure(name:str):
    if name not in {"cloudtrail_pr.png","cloudtrail_scenarios.png","hdfs_shap.png","hdfs_curves.png","architecture.png"}: raise HTTPException(404,"Unknown figure")
    return FileResponse(ROOT/"research"/name,media_type="image/png")
@app.get("/api/research")
def research():
    path=ROOT/"research"/"research.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"note":"Evaluation pending"}
from .hdfs_api import router as thesis_router
app.include_router(thesis_router)
dist=ROOT/"frontend"/"dist"
if dist.exists(): app.mount("/",StaticFiles(directory=dist,html=True),name="frontend")
