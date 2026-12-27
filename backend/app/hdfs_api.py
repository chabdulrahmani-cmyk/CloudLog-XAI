"""Separate HDFS module API and SQLite store."""
from pathlib import Path
from contextlib import closing
import sqlite3,os,json,uuid,csv,io
from fastapi import APIRouter,File,Form,UploadFile,HTTPException,Query
from fastapi.responses import FileResponse,StreamingResponse
from .hdfs_module import MODELS,POLICIES,MAX_HDFS_BYTES,catalog,read_hdfs,score
ROOT=Path(os.environ.get("CLOUDLOG_ROOT",Path(__file__).resolve().parents[2]))
ASSET=ROOT/"research"/"hdfs_module"
DB=Path(os.environ.get("CLOUDLOG_DB",ROOT/"storage"/"cloudlog.sqlite3")).with_name("hdfs_module.sqlite3")
DB.parent.mkdir(parents=True,exist_ok=True)
router=APIRouter(prefix="/api/thesis",tags=["HDFS Thesis Research"])
def conn():
    db=sqlite3.connect(DB,timeout=30);db.row_factory=sqlite3.Row
    return db
with closing(conn()) as db,db:
    db.executescript("""CREATE TABLE IF NOT EXISTS hdfs_runs(id TEXT PRIMARY KEY,meta TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS hdfs_events(run_id TEXT NOT NULL,block_id TEXT NOT NULL,score REAL NOT NULL,anomaly INTEGER NOT NULL,body TEXT NOT NULL,PRIMARY KEY(run_id,block_id));
    CREATE INDEX IF NOT EXISTS hdfs_lookup ON hdfs_events(run_id,anomaly,score);""")
def meta(run_id):
    with closing(conn()) as db:r=db.execute("SELECT meta FROM hdfs_runs WHERE id=?",(run_id,)).fetchone()
    if r is None:raise HTTPException(404,"Unknown HDFS run")
    return json.loads(r["meta"])
def analyze(raw,model,policy,filename,demo=False):
    try:
        d=read_hdfs(raw);rows,imp=score(d,ASSET,model,policy)
    except (ValueError,UnicodeError,OSError) as e:raise HTTPException(400,str(e))
    metrics=None
    if demo:
        import pandas as pd
        from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,precision_recall_curve,auc
        truth=pd.read_csv(ASSET/"heldout_demo_expected.csv",dtype={"block_id":str}).set_index("block_id")
        y=truth.loc[[r["block_id"] for r in rows],"true_label"].to_numpy()
        pred=[r["anomaly"] for r in rows];scores=[r["score"] for r in rows];p,re,_=precision_recall_curve(y,scores)
        for i,r in enumerate(rows):r["ground_truth"]=int(y[i])
        metrics={"labelled_failures":int(y.sum()),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,scores)),"pr_auc":float(auc(re,p))}
    rid=uuid.uuid4().hex;flag=sum(r["anomaly"] for r in rows)
    m={"id":rid,"filename":Path(filename).name,"model":model,"policy":policy,"threshold":rows[0]["threshold"],"total":len(rows),"anomalies":flag,"normal":len(rows)-flag,"demo":demo,"importance":imp,"sample_metrics":metrics}
    with closing(conn()) as db,db:
        db.execute("INSERT INTO hdfs_runs VALUES (?,?)",(rid,json.dumps(m)))
        db.executemany("INSERT INTO hdfs_events VALUES (?,?,?,?,?)",[(rid,r["block_id"],r["score"],r["anomaly"],json.dumps(r)) for r in rows])
    return m
@router.get("/catalog")
def get_catalog():return catalog(ASSET)
@router.get("/assets/{name}")
def asset(name:str):
    allowed={"thesis_results.pdf","thesis_results.docx","metrics.csv","threshold_tradeoffs.csv","full_heldout_predictions.csv","heldout_demo.csv","heldout_curves.png","confusion_matrices.png","lstm_learning_curve.png","model_comparison.png","shap_importance.png","integration_manifest.json","replay_verification.json"}
    if name not in allowed:raise HTTPException(404,"Unknown thesis asset")
    return FileResponse(ASSET/name)
@router.post("/demo")
def demo(model:str="if_sequence_timing",policy:str="max_f1_on_validation"):
    return analyze((ASSET/"heldout_demo.csv").read_bytes(),model,policy,"heldout_demo.csv",True)
@router.post("/upload")
def upload(file:UploadFile=File(...),model:str=Form("if_sequence_timing"),policy:str=Form("max_f1_on_validation")):
    return analyze(file.file.read(MAX_HDFS_BYTES+1),model,policy,file.filename or "upload.csv")
@router.get("/runs")
def runs():
    with closing(conn()) as db:return [json.loads(r["meta"]) for r in db.execute("SELECT meta FROM hdfs_runs ORDER BY rowid DESC LIMIT 20")]
@router.get("/runs/{run_id}")
def summary(run_id:str):return meta(run_id)
@router.get("/runs/{run_id}/events")
def events(run_id:str,anomaly:bool|None=None,q:str="",offset:int=Query(0,ge=0),limit:int=Query(20,ge=1,le=100)):
    meta(run_id);where="run_id=?";args=[run_id]
    if anomaly is not None:where+=" AND anomaly=?";args.append(int(anomaly))
    if q:where+=" AND block_id LIKE ?";args.append("%"+q+"%")
    with closing(conn()) as db:
        count=db.execute("SELECT COUNT(*) FROM hdfs_events WHERE "+where,args).fetchone()[0]
        found=db.execute("SELECT body FROM hdfs_events WHERE "+where+" ORDER BY score DESC,block_id LIMIT ? OFFSET ?",args+[limit,offset]).fetchall()
    values=[]
    for r in found:
        row=json.loads(r["body"]);row.pop("contributions",None);row.pop("reconstruction",None);values.append(row)
    return {"count":count,"events":values}
@router.get("/runs/{run_id}/events/{block_id}")
def detail(run_id:str,block_id:str):
    with closing(conn()) as db:r=db.execute("SELECT body FROM hdfs_events WHERE run_id=? AND block_id=?",(run_id,block_id)).fetchone()
    if r is None:raise HTTPException(404,"Unknown HDFS block")
    return json.loads(r["body"])
from pydantic import BaseModel, Field
from .hdfs_chat import answer
from .llm_chat import enhance, thesis_cards
class ThesisChatRequest(BaseModel):
    question: str = Field(min_length=1,max_length=500)
    block_id: str | None = Field(default=None,max_length=256)
    history: list[str] = Field(default_factory=list,max_length=2)
@router.post("/runs/{run_id}/chat")
def chat(run_id:str,request:ThesisChatRequest):
    run=meta(run_id)
    block=detail(run_id,request.block_id) if request.block_id else None
    metadata=catalog(ASSET)
    base=answer(request.question,run,block,metadata)
    return enhance(request.question,base,thesis_cards(run,block,metadata),[x[:500] for x in request.history])
@router.get("/runs/{run_id}/export.csv")
def export(run_id:str):
    meta(run_id);out=io.StringIO();keys=["block_id","model","score","threshold","anomaly","event_count","latency","ground_truth","explanation"]
    w=csv.DictWriter(out,fieldnames=keys,extrasaction="ignore");w.writeheader()
    with closing(conn()) as db:
        for r in db.execute("SELECT body FROM hdfs_events WHERE run_id=? ORDER BY score DESC,block_id",(run_id,)):
            v=json.loads(r["body"])
            if v["block_id"].lstrip().startswith(("=","+","-","@")):v["block_id"]="'"+v["block_id"]
            w.writerow(v)
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=hdfs-thesis-analysis.csv"})
