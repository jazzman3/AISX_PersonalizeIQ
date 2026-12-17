"""Run against an empty, explicitly configured demo instance. Creates no real PII."""
import os, sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import httpx
import numpy as np
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1]/'.env')
from app.synthetic import dataset

def run():
    base=os.getenv('PERSONALIZEIQ_URL','http://127.0.0.1:8000'); token=os.environ['PERSONALIZEIQ_ADMIN_TOKEN']; client=httpx.Client(base_url=base,headers={'Authorization':'Bearer '+token},timeout=180)
    def get(path): r=client.get(path); r.raise_for_status(); return r.json()
    def post(path,data=None): r=client.post(path,json=data); r.raise_for_status(); return r.json()
    d=get('/api/dashboard')
    if not d['demo'] or d['training_events'] or d['catalog_items'] or d['versions']: raise SystemExit('Demo requires PERSONALIZEIQ_DEMO=true and an empty database')
    catalog,events=dataset(); post('/api/catalog',{'items':catalog})
    for i in range(0,len(events),1000): post('/api/events',{'events':events[i:i+1000]})
    a=post('/api/train',{'seed':42}); b=post('/api/train',{'seed':7})
    for m in (a,b):
        if not m['metrics']['promotion_gate']: raise RuntimeError('Synthetic model did not pass validation gate')
        post('/api/models/'+m['model_id']+'/promote',{})
    post('/api/models/'+a['model_id']+'/promote',{})
    eid=post('/api/experiments',{'control':a['model_id'],'treatment':b['model_id'],'traffic':.5})['experiment_id']
    rng=np.random.default_rng(123)
    for start in range(0,80,20):
        req=[{'user_id':f'u{u:03d}','channel':'web','k':5,'consent':True} for u in range(start,start+20)]
        results=post('/api/batch',{'requests':req})['results']
        for u,x in zip(range(start,start+20),results):
            for item in x['recommendations']:
                match=u%6==int(item['item_id'][1:])%6; click=bool(rng.random()<(.76 if match else .045)); conv=bool(click and rng.random()<(.45 if match else .12))
                post('/api/feedback',{'request_id':x['request_id'],'item_id':item['item_id'],'displayed':True,'clicked':click,'converted':conv})
    report=get('/api/dashboard'); report['audit']=get('/api/audit/verify'); report['synthetic_note']='Simulated behavior and outcomes, not customer data or commercial uplift.'
    print(json.dumps(report,indent=2)); client.close()
if __name__=='__main__':run()
