import os, sqlite3, hmac, hashlib, json, io, time, secrets, re, math
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal
import joblib
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, Header, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from app.ml import train, scores

class BodyLimit:
    def __init__(self,app,max_bytes): self.app=app; self.max_bytes=max_bytes
    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope['method'] not in ('POST','PUT','PATCH'):
            return await self.app(scope,receive,send)
        chunks=[]; total=0
        while True:
            msg=await receive()
            if msg['type']=='http.disconnect': return
            body=msg.get('body',b''); total+=len(body)
            if total>self.max_bytes:
                return await JSONResponse({'detail':'Request body exceeds 4 MiB'},status_code=413,headers={'Cache-Control':'no-store'})(scope,receive,send)
            chunks.append(body)
            if not msg.get('more_body',False): break
        consumed=False
        async def replay():
            nonlocal consumed
            if not consumed:
                consumed=True; return {'type':'http.request','body':b''.join(chunks),'more_body':False}
            return await receive()
        return await self.app(scope,replay,send)
app=FastAPI(title='AISX PersonalizeIQ',version='1.0.0')
app.add_middleware(BodyLimit,max_bytes=4*1024*1024)
@app.exception_handler(RequestValidationError)
async def validation_error(request,exc):
    # Do not echo submitted user identifiers, tokens, or arbitrary invalid inputs.
    return JSONResponse({'detail':'Invalid request','errors':[{'loc':e['loc'],'type':e['type']} for e in exc.errors()]},status_code=422)
@app.middleware('http')
async def security_headers(request:Request,call_next):
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['X-Frame-Options']='DENY'
    response.headers['Referrer-Policy']='no-referrer'
    return response
SCHEMA='''CREATE TABLE IF NOT EXISTS catalog(id TEXT PRIMARY KEY, category TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY, uid TEXT NOT NULL,item_id TEXT NOT NULL REFERENCES catalog(id),ts TEXT NOT NULL,channel TEXT NOT NULL,clicked INTEGER NOT NULL,converted INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS event_user ON events(uid);
CREATE TABLE IF NOT EXISTS blocked(uid TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY,created TEXT NOT NULL,metrics TEXT NOT NULL,artifact BLOB NOT NULL,digest TEXT NOT NULL,approved INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS served(request_id TEXT NOT NULL,item_id TEXT NOT NULL,uid TEXT NOT NULL,model TEXT NOT NULL,experiment TEXT,arm TEXT,ts TEXT NOT NULL,latency REAL NOT NULL,ctr REAL NOT NULL,converted_p REAL NOT NULL,displayed INTEGER NOT NULL DEFAULT 0,clicked INTEGER NOT NULL DEFAULT 0,converted INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(request_id,item_id));
CREATE INDEX IF NOT EXISTS served_uid ON served(uid);
CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,control TEXT NOT NULL,treatment TEXT NOT NULL,traffic REAL NOT NULL,active INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY,ts TEXT NOT NULL,role TEXT NOT NULL,action TEXT NOT NULL,detail TEXT NOT NULL,previous TEXT NOT NULL,digest TEXT NOT NULL);
'''
def now(): return datetime.now(timezone.utc).isoformat()
def error(code,msg): raise HTTPException(code,msg)
def secret():
    s=os.getenv('PERSONALIZEIQ_HMAC_KEY','');
    if len(s)<32: error(503,'Configure PERSONALIZEIQ_HMAC_KEY with at least 32 characters')
    return s.encode()
def uid(x): return hmac.new(secret(),b'user-id:'+x.encode(),hashlib.sha256).hexdigest()
def artifact_digest(blob):
    key=hmac.new(secret(),b'artifact-integrity-v1',hashlib.sha256).digest()
    return hmac.new(key,blob,hashlib.sha256).hexdigest()
@contextmanager
def db(write=False):
    path=Path(os.getenv('PERSONALIZEIQ_DB','data/personalize.db')); path.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=30); c.row_factory=sqlite3.Row
    try:
        c.execute('PRAGMA foreign_keys=ON'); c.execute('PRAGMA secure_delete=ON'); c.execute('PRAGMA journal_mode=WAL'); c.executescript(SCHEMA); c.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        # Detect accidental key rotation: do not silently change user identity mapping.
        fingerprint=hmac.new(secret(),b'personalizeiq-key-check',hashlib.sha256).hexdigest()
        row=c.execute("SELECT value FROM config WHERE key='key_fingerprint'").fetchone()
        if row and not hmac.compare_digest(row[0],fingerprint): error(503,'HMAC key mismatch; restore original secret')
        if not row: c.execute("INSERT INTO config VALUES('key_fingerprint',?)",(fingerprint,))
        yield c; c.commit()
    except BaseException: c.rollback(); raise
    finally: c.close()
def auth(authorization:str=Header(default='')):
    token=authorization.removeprefix('Bearer ') if authorization.startswith('Bearer ') else ''
    roles={r:os.getenv('PERSONALIZEIQ_'+r.upper()+'_TOKEN','') for r in ('admin','trainer','serving','viewer')}
    if any(len(v)<32 for v in roles.values()) or len(set(roles.values()))!=4: error(503,'Configure four distinct tokens of at least 32 characters')
    for role,v in roles.items():
        if hmac.compare_digest(token.encode(),v.encode()): return role
    error(401,'Invalid credentials')
def permit(*roles):
    def dep(role=Depends(auth)):
        if role not in roles: error(403,'Insufficient permissions')
        return role
    return dep
def audit(c,role,action,detail):
    prev=c.execute('SELECT digest FROM audit ORDER BY seq DESC LIMIT 1').fetchone(); p=prev[0] if prev else '0'*64; t=now(); d=json.dumps(detail,sort_keys=True,separators=(',',':')); digest=hashlib.sha256(json.dumps([t,role,action,d,p],separators=(',',':')).encode()).hexdigest(); c.execute('INSERT INTO audit(ts,role,action,detail,previous,digest) VALUES(?,?,?,?,?,?)',(t,role,action,d,p,digest))
def active(c):
    r=c.execute("SELECT value FROM config WHERE key='active'").fetchone(); return r[0] if r else None
def model(c,id):
    r=c.execute('SELECT * FROM models WHERE id=?',(id,)).fetchone()
    if not r: error(404,'Model not found')
    if not hmac.compare_digest(artifact_digest(r['artifact']),r['digest']): error(503,'Model integrity check failed')
    # Trusted local artifacts ONLY; never import externally supplied pickle/joblib files.
    return joblib.load(io.BytesIO(r['artifact']))
def allowed_user(c,u):
    if c.execute('SELECT 1 FROM blocked WHERE uid=?',(u,)).fetchone(): error(403,'Personalization consent revoked')
class Strict(BaseModel): model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
class Item(Strict):
    id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,80}$'); category:str=Field(pattern=r'^[A-Za-z0-9_-]{1,40}$')
class Catalog(Strict): items:list[Item]=Field(min_length=1,max_length=1000)
class Event(Strict):
    event_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,100}$'); user_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,100}$'); item_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,80}$'); timestamp:datetime; channel:Literal['web','email','sms','ads']; clicked:bool; converted:bool; consent:Literal[True]
    @field_validator('timestamp')
    @classmethod
    def valid_time(cls,v):
        if v.tzinfo is None or v>datetime.now(timezone.utc): raise ValueError('Timestamp must be timezone-aware and not in future')
        return v.astimezone(timezone.utc)
    @model_validator(mode='after')
    def check(self):
        if self.converted and not self.clicked: raise ValueError('Conversion requires click in this attribution model')
        return self
class Events(Strict): events:list[Event]=Field(min_length=1,max_length=5000)
class Train(Strict): seed:int=Field(default=42,ge=0,le=2147483647)
class Recommend(Strict): user_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,100}$'); channel:Literal['web','email','sms','ads']='web'; k:int=Field(default=10,ge=1,le=50); consent:Literal[True]
class Batch(Strict): requests:list[Recommend]=Field(min_length=1,max_length=50)
class Feedback(Strict): request_id:str=Field(pattern=r'^[a-f0-9]{32}$'); item_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,80}$'); displayed:Literal[True]; clicked:bool=False; converted:bool=False
    
class Experiment(Strict): control:str; treatment:str; traffic:float=Field(default=.5,gt=0,lt=1)
class Delete(Strict): user_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,100}$')
@app.get('/')
def home(): return FileResponse(Path(__file__).with_name('dashboard.html'),headers={'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'"})
@app.get('/dashboard.js',include_in_schema=False)
def dashboard_js(): return FileResponse(Path(__file__).with_name('dashboard.js'),media_type='application/javascript')
@app.get('/dashboard.css',include_in_schema=False)
def dashboard_css(): return FileResponse(Path(__file__).with_name('dashboard.css'),media_type='text/css')
@app.get('/health')
def health(): return {'status':'alive'}
@app.get('/ready')
def ready():
    with db() as c: c.execute('SELECT 1')
    return {'status':'ready','note':'database ready; model readiness checked at serving'}
@app.post('/api/catalog')
def catalog(data:Catalog,role=Depends(permit('admin','trainer'))):
    with db(True) as c:
        for i in data.items:
            old=c.execute('SELECT category FROM catalog WHERE id=?',(i.id,)).fetchone()
            if old and old[0]!=i.category: error(409,'Catalog category immutable; use new item ID')
            c.execute('INSERT OR IGNORE INTO catalog VALUES(?,?)',(i.id,i.category))
        audit(c,role,'catalog',{'count':len(data.items)})
    return {'accepted':len(data.items)}
@app.post('/api/events')
def ingest(data:Events,role=Depends(permit('admin','trainer'))):
    inserted=0
    with db(True) as c:
        for e in data.events:
            u=uid(e.user_id); allowed_user(c,u)
            if not c.execute('SELECT 1 FROM catalog WHERE id=?',(e.item_id,)).fetchone(): error(422,'Unknown catalog item')
            values=(e.event_id,u,e.item_id,e.timestamp.isoformat(),e.channel,int(e.clicked),int(e.converted)); old=c.execute('SELECT * FROM events WHERE event_id=?',(e.event_id,)).fetchone()
            if old:
                if tuple(old)!=values: error(409,'Conflicting duplicate event ID')
            else: c.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?)',values); inserted+=1
        audit(c,role,'ingest',{'inserted':inserted})
    return {'inserted':inserted,'duplicates':len(data.events)-inserted}
@app.post('/api/train')
def training(data:Train,role=Depends(permit('admin','trainer'))):
    with db(True) as c:
        counts=c.execute('SELECT COUNT(*),COUNT(DISTINCT uid) FROM events').fetchone(); n=c.execute('SELECT COUNT(*) FROM catalog').fetchone()[0]
        # Reference deployment bound to avoid excessive CPU/RAM; production batch worker required.
        if counts[0]>100000 or counts[1]*n>2000000 or n>2000 or counts[1]*n*4>2000000: error(422,'Local training capacity exceeded; use distributed batch worker')
        events=[dict(r) for r in c.execute('SELECT * FROM events ORDER BY ts,event_id')]; cat={r['id']:dict(r) for r in c.execute('SELECT * FROM catalog')}
        try: m,metrics=train(events,cat,data.seed)
        except ValueError as e: error(422,str(e))
        buf=io.BytesIO(); joblib.dump(m,buf,compress=3); artifact=buf.getvalue(); mid=secrets.token_hex(12)
        c.execute('INSERT INTO models VALUES(?,?,?,?,?,0)',(mid,now(),json.dumps(metrics,allow_nan=False),artifact,artifact_digest(artifact))); audit(c,role,'train',{'model':mid,'gate':metrics['promotion_gate']})
    return {'model_id':mid,'metrics':metrics}
@app.get('/api/models')
def models(role=Depends(permit('admin','trainer','viewer'))):
    with db() as c: return {'active':active(c),'models':[{'id':r['id'],'created':r['created'],'approved':bool(r['approved']),'metrics':json.loads(r['metrics'])} for r in c.execute('SELECT id,created,approved,metrics FROM models ORDER BY created DESC')]}
@app.post('/api/models/{mid}/promote')
def promote(mid:str,role=Depends(permit('admin'))):
    with db(True) as c:
        r=c.execute('SELECT metrics FROM models WHERE id=?',(mid,)).fetchone()
        if not r: error(404,'Model not found')
        if not json.loads(r[0])['promotion_gate']: error(409,'Validation quality gate failed')
        if c.execute('SELECT 1 FROM experiments WHERE active=1').fetchone(): error(409,'Stop active experiment before changing active model')
        model(c,mid); old=active(c); c.execute('UPDATE models SET approved=1 WHERE id=?',(mid,)); c.execute("INSERT OR REPLACE INTO config VALUES('active',?)",(mid,)); audit(c,role,'promote_or_rollback',{'previous':old,'active':mid})
    return {'active':mid,'previous':old}
@app.post('/api/experiments')
def experiment(data:Experiment,role=Depends(permit('admin'))):
    with db(True) as c:
        if data.control==data.treatment: error(422,'Distinct versions required')
        for mid in [data.control,data.treatment]:
            if not c.execute('SELECT 1 FROM models WHERE id=? AND approved=1',(mid,)).fetchone(): error(409,'Both versions must be approved')
        if c.execute('SELECT 1 FROM experiments WHERE active=1').fetchone(): error(409,'Stop current experiment first')
        eid=secrets.token_hex(12); c.execute('INSERT INTO experiments VALUES(?,?,?,?,1)',(eid,data.control,data.treatment,data.traffic)); audit(c,role,'experiment_start',{'id':eid})
    return {'experiment_id':eid}
@app.get('/api/experiments')
def list_experiments(role=Depends(permit('admin','trainer','viewer'))):
    with db() as c: return {'experiments':[dict(r) for r in c.execute('SELECT * FROM experiments ORDER BY rowid DESC')]}
@app.post('/api/experiments/{eid}/stop')
def stop(eid:str,role=Depends(permit('admin'))):
    with db(True) as c:
        if not c.execute('UPDATE experiments SET active=0 WHERE id=? AND active=1',(eid,)).rowcount: error(404,'Active experiment not found')
        audit(c,role,'experiment_stop',{'id':eid})
    return {'stopped':eid}
def recommend_one(c,data,cache):
    start=time.perf_counter(); u=uid(data.user_id); allowed_user(c,u); mid=active(c); exp=c.execute('SELECT * FROM experiments WHERE active=1').fetchone(); eid=arm=None
    if exp:
        eid=exp['id']; frac=int(hashlib.sha256((eid+u).encode()).hexdigest()[:16],16)/2**64; arm='treatment' if frac<exp['traffic'] else 'control'; mid=exp[arm]
    if not mid: error(409,'No approved active model')
    if mid not in cache: cache[mid]=model(c,mid)
    m=cache[mid]; s=scores(m,u,data.channel); order=np.argsort(-s['hybrid'],kind='stable')[:data.k]; rid=secrets.token_hex(16); latency=(time.perf_counter()-start)*1000; t=now()
    result=[]
    for i in order:
        item=m['items'][i]; p=float(s['ctr'][i]); q=float(s['conversion'][i]); result.append({'item_id':item,'score':float(s['hybrid'][i]),'ctr_probability':p,'conversion_probability':q}); c.execute('INSERT INTO served(request_id,item_id,uid,model,experiment,arm,ts,latency,ctr,converted_p) VALUES(?,?,?,?,?,?,?,?,?,?)',(rid,item,u,mid,eid,arm,t,latency,p,q))
    return {'request_id':rid,'model_id':mid,'experiment_id':eid,'arm':arm,'cold_start':u not in m['users'],'recommendations':result,'scoring_ms':latency}
@app.post('/api/recommend')
def recommend(data:Recommend,role=Depends(permit('admin','serving'))):
    with db(True) as c: return recommend_one(c,data,{})
@app.post('/api/batch')
def batch(data:Batch,role=Depends(permit('admin','serving'))):
    with db(True) as c:
        cache={}; return {'results':[recommend_one(c,x,cache) for x in data.requests]}
@app.post('/api/feedback')
def feedback(data:Feedback,role=Depends(permit('admin','serving'))):
    if data.converted and not data.clicked: error(422,'Conversion requires click')
    with db(True) as c:
        r=c.execute('SELECT * FROM served WHERE request_id=? AND item_id=?',(data.request_id,data.item_id)).fetchone()
        if not r: error(404,'Unknown recommendation')
        allowed_user(c,r['uid']); c.execute('UPDATE served SET displayed=1,clicked=max(clicked,?),converted=max(converted,?) WHERE request_id=? AND item_id=?',(int(data.clicked),int(data.converted),data.request_id,data.item_id))
    return {'recorded':True}
@app.post('/api/privacy/delete')
def delete(data:Delete,role=Depends(permit('admin'))):
    u=uid(data.user_id)
    with db(True) as c:
        c.execute('INSERT OR IGNORE INTO blocked VALUES(?)',(u,)); n=c.execute('DELETE FROM events WHERE uid=?',(u,)).rowcount; c.execute('DELETE FROM served WHERE uid=?',(u,)); count=c.execute('DELETE FROM models').rowcount; c.execute("DELETE FROM config WHERE key='active'"); c.execute('DELETE FROM experiments'); audit(c,role,'privacy_delete',{'events_removed':n,'models_invalidated':count})
    return {'events_removed':n,'models_invalidated':count,'retrain_required':True,'backup_purge_required':True}
@app.get('/api/features')
def feature_summary(role=Depends(permit('admin','trainer','viewer'))):
    with db() as c:
        mid=active(c)
        if not mid: return {'active':None}
        m=model(c,mid); return {'active':mid,'feature_version':'prefix-v1','cutoffs':m['cuts'],'known_users':len(m['users']),'items':len(m['items']),'feature_names':['popularity','category_affinity','collaborative_score','tower_score','user_ctr','user_activity','item_activity','channel_web','channel_email','channel_sms','channel_ads'],'segments':{k:v for k,v in m['segments'].items() if v>=10},'activity_segments':{k:v for k,v in m['activity_segments'].items() if v>=10},'note':'Aggregate segments suppressed below 10 users; no embedding exports'}
@app.get('/api/dashboard')
def dashboard(role=Depends(permit('admin','trainer','viewer'))):
    with db() as c:
        mid=active(c); r=c.execute('SELECT metrics FROM models WHERE id=?',(mid,)).fetchone(); metrics=json.loads(r[0]) if r else None
        requests=c.execute('SELECT request_id,max(latency) latency FROM served GROUP BY request_id').fetchall(); overall=c.execute('SELECT count(*) served,coalesce(sum(displayed),0) impressions,coalesce(sum(clicked),0) clicks,coalesce(sum(converted),0) conversions,avg(CASE WHEN displayed=1 THEN ctr END) predicted_ctr FROM served').fetchone(); online=dict(overall); n=online['impressions']; online['ctr']=online['clicks']/n if n else None; online['conversion_rate']=online['conversions']/n if n else None; online['requests']=len(requests); online['p95_scoring_ms']=float(np.percentile([x['latency'] for x in requests],95)) if requests else None
        arms=[]
        for x in c.execute('SELECT experiment,arm,count(DISTINCT uid) users,sum(displayed) impressions,sum(clicked) clicks,sum(converted) conversions FROM served WHERE experiment IS NOT NULL GROUP BY experiment,arm'):
            v=dict(x); v['ctr']=v['clicks']/v['impressions'] if v['impressions'] else None; v['conversion_rate']=v['conversions']/v['impressions'] if v['impressions'] else None; arms.append(v)
        drift=None
        if mid:
            m=model(c,mid); live=c.execute('SELECT sum(displayed),sum(clicked) FROM served WHERE model=?',(mid,)).fetchone(); drift={'reference_ctr':m['training_ctr'],'active_model_observed_ctr':live[1]/live[0] if live[0] else None,'absolute_shift':abs(live[1]/live[0]-m['training_ctr']) if live[0] else None,'alert':bool(live[0] and live[0]>=100 and abs(live[1]/live[0]-m['training_ctr'])>.10),'minimum_impressions':100,'note':'Outcome-rate shift proxy, not statistical proof of feature drift'}
        if mid:
            predictions=[r[0] for r in c.execute('SELECT ctr FROM served WHERE model=? AND displayed=1',(mid,))]
            if len(predictions)>=100:
                current=np.histogram(predictions,bins=np.linspace(0,1,11))[0].astype(float)+.5
                reference=np.array(m['reference_prediction_bins'],dtype=float)+.5
                current/=current.sum(); reference/=reference.sum(); psi=float(np.sum((current-reference)*np.log(current/reference)))
                drift['prediction_psi']=psi; drift['psi_alert']=psi>.25
            else: drift['prediction_psi']=None; drift['psi_alert']=False
        daily=[dict(r) for r in c.execute("SELECT substr(ts,1,10) day,count(DISTINCT request_id) requests,sum(displayed) impressions,sum(clicked) clicks,sum(converted) conversions FROM served GROUP BY day ORDER BY day DESC LIMIT 30")]
        return {'demo':os.getenv('PERSONALIZEIQ_DEMO','').lower()=='true','active':mid,'metrics':metrics,'online':online,'experiments':arms,'drift':drift,'daily':list(reversed(daily)),'catalog_items':c.execute('SELECT count(*) FROM catalog').fetchone()[0],'training_events':c.execute('SELECT count(*) FROM events').fetchone()[0],'versions':c.execute('SELECT count(*) FROM models').fetchone()[0]}
@app.get('/api/audit/verify')
def verify(role=Depends(permit('admin'))):
    with db() as c:
        p='0'*64; n=0
        for r in c.execute('SELECT * FROM audit ORDER BY seq'):
            d=hashlib.sha256(json.dumps([r['ts'],r['role'],r['action'],r['detail'],p],separators=(',',':')).encode()).hexdigest()
            if r['previous']!=p or r['digest']!=d: return {'valid':False,'checked':n}
            p=d; n+=1
        return {'valid':True,'checked':n,'head':p}
