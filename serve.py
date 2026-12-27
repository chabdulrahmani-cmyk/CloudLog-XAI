"""Run the packaged React build and FastAPI on one loopback-only HTTP origin."""
from pathlib import Path
import argparse,os,sys
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--port',type=int,required=True);p.add_argument('--llm-port',type=int,default=0)
a=p.parse_args()
if not 1<=a.port<=65535 or not 0<=a.llm_port<=65535:p.error('Invalid port.')
storage=Path(os.environ.get('CLOUDLOG_SUBMISSION_STORAGE',str(ROOT/'storage')))
storage.mkdir(parents=True,exist_ok=True)
os.environ.update({'CLOUDLOG_ROOT':str(ROOT),'CLOUDLOG_DB':str(storage/'cloudlog.sqlite3'),'CLOUDLOG_LLM_ENABLED':'true' if a.llm_port else 'false','CLOUDLOG_LLM_URL':f'http://127.0.0.1:{a.llm_port or 11434}','MPLCONFIGDIR':str(storage/'matplotlib'),'NUMBA_CACHE_DIR':str(storage/'numba'),'NUMBA_NUM_THREADS':'2','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
sys.path.insert(0,str(ROOT/'backend'))
if not (ROOT/'frontend'/'dist'/'index.html').is_file():
    raise SystemExit('Frontend production build missing. Use npm ci and npm run build in frontend/.')
from app.api import app
from fastapi.responses import JSONResponse
import uvicorn
@app.middleware('http')
async def local_only(request,call_next):
    hosts={f'127.0.0.1:{a.port}',f'localhost:{a.port}'}
    if request.headers.get('host') not in hosts:return JSONResponse({'detail':'Local host only'},status_code=403)
    origin=request.headers.get('origin')
    if origin and origin not in {'http://'+host for host in hosts}:return JSONResponse({'detail':'Cross-origin requests blocked'},status_code=403)
    if request.url.path=='/api/submission-health':
        return JSONResponse({'status':'ok','name':'CloudLog XAI Submission','llm':bool(a.llm_port)})
    return await call_next(request)
if __name__=='__main__':
    uvicorn.run(app,host='127.0.0.1',port=a.port,access_log=False,proxy_headers=False)

