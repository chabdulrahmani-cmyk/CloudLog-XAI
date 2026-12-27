"""Create an isolated Python 3.12 environment, run/test CloudLog XAI locally."""
from pathlib import Path
import argparse, hashlib, json, os, socket, subprocess, sys, tempfile, time, urllib.request, venv, webbrowser
ROOT=Path(__file__).resolve().parent
LOCK=ROOT/'requirements.txt'
VENV=ROOT/'.venv'
PY=VENV/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
MODEL='qwen3:4b-instruct-2507-q4_K_M'
def setup():
    if sys.version_info[:2]!=(3,12):
        raise SystemExit('Python 3.12 (64-bit) is required. Install from python.org and run with py -3.12 on Windows.')
    fingerprint=hashlib.sha256(LOCK.read_bytes()).hexdigest()
    stamp=VENV/'.cloudlog-requirements.sha256'
    if not PY.is_file():
        print('Creating .venv...',flush=True);venv.EnvBuilder(with_pip=True).create(VENV)
    if not stamp.exists() or stamp.read_text().strip()!=fingerprint:
        print('Installing pinned requirements (first setup requires internet)...',flush=True)
        subprocess.run([str(PY),'-m','pip','install','--disable-pip-version-check','--only-binary=:all:','-r',str(LOCK)],check=True)
        subprocess.run([str(PY),'-m','pip','check'],check=True)
        stamp.write_text(fingerprint+'\n',encoding='ascii')
    else: print('Dependency environment already prepared.',flush=True)
def port_available(preferred):
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',preferred))
        except OSError:s.bind(('127.0.0.1',0))
        return s.getsockname()[1]
def local_json(url,timeout=2):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(url,timeout=timeout) as r:return json.load(r)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group();m.add_argument('--setup-only',action='store_true');m.add_argument('--test',action='store_true');m.add_argument('--verify',action='store_true')
    p.add_argument('--qwen',action='store_true',help='Enable already downloaded Qwen3 through a local Ollama service')
    p.add_argument('--qwen-port',type=int,default=11434,help='Ollama loopback port, defaults to 11434')
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--no-browser',action='store_true')
    a=p.parse_args()
    if not 1<=a.port<=65535 or not 1<=a.qwen_port<=65535:p.error('Ports must be 1-65535.')
    setup()
    if a.setup_only:return
    env=os.environ.copy();env.update({'CLOUDLOG_LLM_ENABLED':'false','PYTHONNOUSERSITE':'1','PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1','CLOUDLOG_ROOT':str(ROOT)})
    if a.test:
        with tempfile.TemporaryDirectory(prefix='cloudlog-tests-') as tmp:
            env['CLOUDLOG_DB']=str(Path(tmp)/'test.sqlite3')
            subprocess.run([str(PY),'-m','pytest','-q','tests'],cwd=ROOT/'backend',env=env,check=True)
            subprocess.run([str(PY),'-m','pytest','-q','pipeline_v2/test_pipeline.py'],cwd=ROOT,env=env,check=True)
        return
    if a.qwen:
        try:model_tags=local_json(f'http://127.0.0.1:{a.qwen_port}/api/tags',5)
        except Exception:raise SystemExit('Local Ollama is not running. See README.md (optional Qwen3 setup). Run without --qwen for the evidence-based chatbot.')
        if not any(str(x.get('name',x.get('model',''))).lower()==MODEL.lower() for x in model_tags.get('models',[])):
            raise SystemExit(f'Qwen3 checkpoint not installed. Run: ollama pull {MODEL}')
    port=port_available(a.port)
    url=f'http://127.0.0.1:{port}'
    server=[str(PY),'-B',str(ROOT/'serve.py'),'--port',str(port),'--llm-port',str(a.qwen_port if a.qwen else 0)]
    with tempfile.TemporaryDirectory(prefix='cloudlog-verification-') as tmp:
        if a.verify:env['CLOUDLOG_SUBMISSION_STORAGE']=tmp
        proc=subprocess.Popen(server,cwd=ROOT,env=env)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError('Local server exited. See the traceback above.')
                try:
                    if local_json(url+'/api/submission-health')['name']=='CloudLog XAI Submission':break
                except (OSError,ValueError,KeyError):pass
                time.sleep(.5)
            else:raise RuntimeError('Local server did not become ready within 120 seconds.')
            print('\nCloudLog XAI ready:',url,flush=True)
            if a.verify:
                verify=[str(PY),'-B',str(ROOT/'scripts'/'verify_submission.py'),'--url',url,'--llm-port',str(a.qwen_port if a.qwen else 0)]
                if not a.qwen:verify.append('--core')
                subprocess.run(verify,cwd=ROOT,env=env,check=True)
            else:
                if not a.no_browser:webbrowser.open(url)
                print('Keep this window open. Press Ctrl+C to stop.',flush=True)
                proc.wait()
        except KeyboardInterrupt:print('\nStopping the local server.',flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main()

