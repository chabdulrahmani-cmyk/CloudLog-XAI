from pathlib import Path
import argparse,time,json,urllib.request,urllib.error,csv,io,math
parser=argparse.ArgumentParser()
parser.add_argument('--url',required=True); parser.add_argument('--llm-port',type=int,default=0); parser.add_argument('--core',action='store_true')
a=parser.parse_args()
root=Path(__file__).resolve().parents[1]
out=root/'verification'
out.mkdir(parents=True,exist_ok=True)
evidence={'base_url':a.url,'mode':'core' if a.core else 'complete','checks':[]}
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def req(path,body=None,method=None,timeout=240,origin=None):
    if body is not None: body=json.dumps(body).encode()
    h={'Content-Type':'application/json'}
    if origin:h['Origin']=origin
    with opener.open(urllib.request.Request(a.url+path,data=body,headers=h,method=method),timeout=timeout) as r:
        return r.read(),r.headers
def j(path,body=None,method=None,timeout=240):return json.loads(req(path,body,method,timeout)[0])
def ck(label,detail):
    evidence['checks'].append({'check':label,'result':'PASS','detail':detail})
    print('PASS',label,detail,flush=True)
    (out/('submission_core_verification.json' if a.core else 'submission_qwen_verification.json')).write_text(json.dumps(evidence,indent=2),encoding='utf-8')
try:
    h=j('/api/submission-health');assert h['status']=='ok' and h['llm']==(not a.core);ck('Submission server health',h['name'])
    html,_=req('/');assert b'CloudLog' in html and b'/assets/' in html
    import re
    path=re.search(rb'src="([^"]+\.js)"',html).group(1).decode()
    assert len(req(path)[0])>50000;ck('Built React frontend and JS served',path)
    try: req('/api/health',origin='https://example.invalid')
    except urllib.error.HTTPError as ex: assert ex.code==403
    else: raise AssertionError('Cross-site request was not blocked')
    ck('Cross-site request protection','403')
    result=j('/api/demo?contamination=0.02',method='POST')
    assert result['total']==4263 and result['anomalies']==327
    ck('CloudTrail synthetic replay',{'events':result['total'],'flags':result['anomalies'],'normal':result['normal']})
    rid=result['id']; rows=j('/api/runs/'+rid+'/events?anomaly=true&limit=1')['events']
    e=j('/api/runs/'+rid+'/events/'+rows[0]['event_id']);assert len(e['contributions'])==14 and e['anomaly']
    ck('CloudTrail event SHAP',{'event':e['event_id'],'score':e['score'],'contributions':len(e['contributions'])})
    assert len(req('/api/runs/'+rid+'/export.csv')[0])>10000 and req('/api/runs/'+rid+'/export.pdf')[0].startswith(b'%PDF')
    ck('CloudTrail CSV and PDF exports','valid response')
    cat=j('/api/thesis/catalog');assert len(cat['models'])==3;ck('Research catalog and HDFS model selector',list(cat['models']))
    assert len(j('/api/research')['hdfs']['metrics'])>=3
    for model in ['if_sequence_timing','if_sequence','lstm_sequence']:
        x=j('/api/thesis/demo?model='+model+'&policy=validation_normal_fpr_0.01',method='POST')
        assert x['total']==1000
        # compare all 1,000 decisions against the fixed original held-out predictions.
        with open(root/'research'/'hdfs_module'/'heldout_demo_expected.csv',newline='',encoding='utf-8-sig') as f:
            expected={v['block_id']:v for v in csv.DictReader(f)}
        raw=req('/api/thesis/runs/'+x['id']+'/export.csv')[0].decode()
        values=list(csv.DictReader(io.StringIO(raw)))
        assert len(values)==1000
        errors=0
        for v in values:
            predicted=int(v['anomaly'].lower() in ('true','1'))
            errors+=predicted!=int(expected[v['block_id']][model+'_prediction'])
        assert errors==0,(model,errors)
        ck('HDFS 1,000-block replay '+model,{'flags':x['anomalies'],'decision_mismatches':errors})
    # Upload actual local sample via multipart; genuine repeat run independent from demo.
    import httpx
    with httpx.Client(timeout=240,trust_env=False) as client:
        target=root/'data'/'sample.json.gz'
        with target.open('rb') as f:
            up=client.post(a.url+'/api/upload',files={'file':(target.name,f,'application/gzip')},data={'contamination':'0.02'});up.raise_for_status()
        assert up.json()['total']>0
        invalid=client.post(a.url+'/api/upload',files={'file':('broken.json',b'invalid')},data={'contamination':'0.02'})
        assert invalid.status_code==400
    ck('CloudTrail sample upload and invalid input rejection',{'events':up.json()['total'],'invalid_status':invalid.status_code})
    if not a.core:
        t=time.monotonic()
        # Confirm local model itself performs genuine generation first.
        url='http://127.0.0.1:'+str(a.llm_port)+'/api/generate'
        body=json.dumps({'model':'qwen3:4b-instruct-2507-q4_K_M','prompt':'Reply only with Ready.','stream':False,'think':False,'options':{'num_ctx':2048,'num_predict':12,'temperature':0}}).encode()
        with opener.open(urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'}),timeout=300) as r: gen=json.load(r)
        assert gen.get('done') and gen.get('response','').strip()
        ck('Bundled Qwen3 genuine local generation',{'model':gen.get('model'),'response':gen['response'],'seconds':round(time.monotonic()-t,2)})
    t=time.monotonic()
    answer=j('/api/runs/'+rid+'/chat',{'question':'Why was this event flagged?','event_id':e['event_id'],'history':[]})
    assert answer.get('answer') and answer.get('evidence')
    ck('Evidence-grounded CloudTrail chatbot',{'status':answer.get('llm_status'),'generated':bool(answer.get('llm_answer')),'seconds':round(time.monotonic()-t,2),'answer':answer.get('llm_answer') or answer['answer']})
    answer2=j('/api/thesis/runs/'+x['id']+'/chat',{'question':'Explain the thesis results','history':[]})
    assert answer2.get('answer') and answer2.get('evidence')
    ck('Evidence-grounded HDFS chatbot',{'status':answer2.get('llm_status'),'generated':bool(answer2.get('llm_answer')),'answer':answer2.get('llm_answer') or answer2['answer']})
    evidence['status']='PASS'
except Exception as ex:
    evidence['status']='FAIL';evidence['error']=repr(ex);raise
finally:
    (out/('submission_core_verification.json' if a.core else 'submission_qwen_verification.json')).write_text(json.dumps(evidence,indent=2),encoding='utf-8')

