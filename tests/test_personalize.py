import sqlite3, json, io
import numpy as np
import pytest
from app.ml import _rank_metrics, train
from app.synthetic import dataset
from app.main import uid
from conftest import headers

def rec(c,user='u001',role='serving',k=5,consent=True): return c.post('/api/recommend',headers=headers(role),json={'user_id':user,'channel':'web','k':k,'consent':consent})
def post(c,path,body,role='admin'):return c.post(path,json=body,headers=headers(role))
def get(c,path,role='viewer'):return c.get(path,headers=headers(role))
def feedback(c,x,item,clicked=True,converted=False): return post(c,'/api/feedback',{'request_id':x['request_id'],'item_id':item,'displayed':True,'clicked':clicked,'converted':converted},'serving')

def test_rank_metric_math():
    r,items=_rank_metrics(np.array([4.,3.,2.,1.]),{0,2},k=2); assert r[0]==.5 and r[1]==.5 and r[3]==1 and items=={0,1}; assert 0<r[2]<1

def test_health_and_dashboard_shell(empty):
    assert empty.get('/health').json()['status']=='alive'; assert empty.get('/ready').status_code==200
    assert 'PersonalizeIQ' in empty.get('/').text; assert empty.get('/dashboard.js').status_code==200; assert 'Content-Security-Policy' in empty.get('/').headers

def test_auth_and_separation(empty):
    assert empty.get('/api/dashboard').status_code==401; assert get(empty,'/api/dashboard','serving').status_code==403
    assert post(empty,'/api/train',{},'viewer').status_code==403; assert rec(empty,role='viewer').status_code==403

def test_missing_secrets(empty,monkeypatch):
    monkeypatch.delenv('PERSONALIZEIQ_VIEWER_TOKEN'); assert get(empty,'/api/dashboard','admin').status_code==503

def test_body_limit(empty):
    r=empty.post('/api/events',headers=headers('admin'),content=b'x'*(4*1024*1024+1)); assert r.status_code==413

def test_validation_redacts_input(empty):
    r=post(empty,'/api/events',{'events':[{'user_id':'person@example.com'}]}); assert r.status_code==422; assert 'person@example.com' not in r.text

def test_requires_approved_model(empty): assert rec(empty).status_code==409

def test_catalog_immutable(empty):
    assert post(empty,'/api/catalog',{'items':[{'id':'item','category':'books'}]}).status_code==200
    assert post(empty,'/api/catalog',{'items':[{'id':'item','category':'games'}]}).status_code==409

def test_insufficient_training_data(empty): assert post(empty,'/api/train',{}).status_code==422

def test_chronological_evaluation(instance):
    c,ids,events,p=instance; d=get(c,'/api/models').json(); m=next(x['metrics'] for x in d['models'] if x['id']==ids[0]); assert m['split_counts']=={'prefix':4000,'supervised':2500,'validation':1500,'test':2000}; assert m['cutoffs']==sorted(m['cutoffs']); assert m['ranking_pairs']>0
    assert m['validation']['ranking']['hybrid']['ndcg_at_10']>=m['validation']['ranking']['popularity']['ndcg_at_10']; assert m['promotion_gate']
    for split in ('validation','test'):
        assert set(m[split]['ranking'])=={'popularity','content','collaborative','two_tower','learning_to_rank','hybrid'}
        for model in m[split]['ranking'].values(): assert all(0<=x<=1 for x in model.values())
        assert 0<=m[split]['classification']['ctr']['auc']<=1

def test_pseudonymization(instance):
    c,ids,events,p=instance
    with sqlite3.connect(p) as db:
        rows=db.execute('SELECT DISTINCT uid FROM events').fetchall(); assert len(rows)==80; assert all(len(u[0])==64 for u in rows); assert (uid('u001'),) in rows

def test_duplicate_event_idempotent(instance):
    c,ids,events,p=instance; r=post(c,'/api/events',{'events':[events[0]]}); assert r.json()=={'inserted':0,'duplicates':1}
    changed=dict(events[0],channel='email' if events[0]['channel']!='email' else 'web'); assert post(c,'/api/events',{'events':[changed]}).status_code==409

def test_consent_and_label_validation(instance):
    c,ids,events,p=instance; e=dict(events[0],event_id='new',consent=False); assert post(c,'/api/events',{'events':[e]}).status_code==422
    assert rec(c,consent=False).status_code==422
    assert post(c,'/api/events',{'events':[dict(events[0],event_id='new',clicked=False,converted=True)]}).status_code==422

def test_atomic_bad_batch(instance):
    c,ids,events,p=instance; a=dict(events[0],event_id='new1'); b=dict(events[1],event_id='new2',item_id='unknown'); assert post(c,'/api/events',{'events':[a,b]}).status_code==422
    assert get(c,'/api/dashboard').json()['training_events']==10000

def test_recommendation_probabilities_and_order(instance):
    c,ids,events,p=instance; r=rec(c); assert r.status_code==200,r.text; x=r.json(); assert x['model_id']==ids[0] and not x['cold_start']; items=x['recommendations']; assert len(items)==5 and len({i['item_id'] for i in items})==5
    assert [i['score'] for i in items]==sorted([i['score'] for i in items],reverse=True)
    assert all(0<=i['conversion_probability']<=i['ctr_probability']<=1 for i in items)

def test_cold_start_and_batch(instance):
    c,ids,events,p=instance; x=rec(c,'newuser').json(); assert x['cold_start']
    r=post(c,'/api/batch',{'requests':[{'user_id':u,'consent':True,'k':3} for u in ['newuser','u002']]},'serving'); assert r.status_code==200; assert len(r.json()['results'])==2

def test_feedback_requires_actual_display_and_is_idempotent(instance):
    c,ids,events,p=instance; x=rec(c).json(); assert get(c,'/api/dashboard').json()['online']['impressions']==0
    item=x['recommendations'][0]['item_id']; assert feedback(c,x,item).status_code==200; assert feedback(c,x,item,True,True).status_code==200; assert feedback(c,x,item,False,False).status_code==200
    d=get(c,'/api/dashboard').json()['online']; assert d['impressions']==1 and d['clicks']==1 and d['conversions']==1 and d['ctr']==1

def test_feedback_unknown_or_invalid(instance):
    c,ids,events,p=instance; x=rec(c).json(); assert feedback(c,x,'not_an_item').status_code==404
    assert feedback(c,x,x['recommendations'][0]['item_id'],False,True).status_code==422

def test_feature_store_metadata_and_suppression(instance):
    c,ids,events,p=instance; f=get(c,'/api/features').json(); assert f['feature_version']=='prefix-v1'; assert f['known_users']==80; assert all(v>=10 for v in f['segments'].values()); assert 'user_cf' not in f and 'tower_u' not in f

def test_registry_rollback_and_permissions(instance):
    c,ids,events,p=instance; assert post(c,f'/api/models/{ids[1]}/promote',{},'trainer').status_code==403
    assert post(c,f'/api/models/{ids[1]}/promote',{}).status_code==200; assert rec(c).json()['model_id']==ids[1]
    assert post(c,f'/api/models/{ids[0]}/promote',{}).status_code==200; assert rec(c).json()['model_id']==ids[0]

def test_gate_failure_blocks_promotion(instance):
    c,ids,events,p=instance
    with sqlite3.connect(p) as db:
        x=json.loads(db.execute('SELECT metrics FROM models WHERE id=?',(ids[1],)).fetchone()[0]); x['promotion_gate']=False; db.execute('UPDATE models SET metrics=? WHERE id=?',(json.dumps(x),ids[1]))
    assert post(c,f'/api/models/{ids[1]}/promote',{}).status_code==409

def test_experiment_sticky_assignment_and_stop(instance):
    c,ids,events,p=instance; r=post(c,'/api/experiments',{'control':ids[0],'treatment':ids[1],'traffic':.5}); assert r.status_code==200; eid=r.json()['experiment_id']
    a=rec(c,'u002').json(); b=rec(c,'u002').json(); assert a['arm']==b['arm'] and a['model_id']==b['model_id'] and a['experiment_id']==eid
    assert post(c,f'/api/models/{ids[1]}/promote',{}).status_code==409
    assert feedback(c,a,a['recommendations'][0]['item_id']).status_code==200; assert get(c,'/api/dashboard').json()['experiments'][0]['impressions']==1
    assert post(c,f'/api/experiments/{eid}/stop',{}).status_code==200; assert rec(c).json()['arm'] is None

def test_experiment_rejects_invalid_versions(instance):
    c,ids,events,p=instance; assert post(c,'/api/experiments',{'control':ids[0],'treatment':ids[0]}).status_code==422; assert post(c,'/api/experiments',{'control':ids[0],'treatment':'no'}).status_code==409

def test_privacy_delete_revokes_and_invalidates(instance):
    c,ids,events,p=instance; x=rec(c,'u001').json(); r=post(c,'/api/privacy/delete',{'user_id':'u001'}); assert r.status_code==200; assert r.json()['events_removed']>0 and r.json()['models_invalidated']==2
    assert rec(c,'u001').status_code==403 and rec(c,'u002').status_code==409; assert get(c,'/api/models').json()['models']==[]; assert feedback(c,x,x['recommendations'][0]['item_id']).status_code==404
    e=next(e for e in events if e['user_id']=='u001'); assert post(c,'/api/events',{'events':[e]}).status_code==403
    with sqlite3.connect(p) as db: assert db.execute('SELECT count(*) FROM events WHERE uid=?',(uid('u001'),)).fetchone()[0]==0

def test_artifact_tamper_rejected(instance):
    c,ids,events,p=instance
    with sqlite3.connect(p) as db: db.execute('UPDATE models SET artifact=? WHERE id=?',(b'not a trusted artifact',ids[0]))
    assert rec(c).status_code==503

def test_key_rotation_detected(instance,monkeypatch):
    c,ids,events,p=instance; monkeypatch.setenv('PERSONALIZEIQ_HMAC_KEY','another-'+('x'*40)); assert rec(c).status_code==503

def test_audit_chain_and_tampering(instance):
    c,ids,events,p=instance; assert get(c,'/api/audit/verify','admin').json()['valid']; assert get(c,'/api/audit/verify').status_code==403
    with sqlite3.connect(p) as db: db.execute("UPDATE audit SET detail='tampered' WHERE seq=1")
    assert not get(c,'/api/audit/verify','admin').json()['valid']

def test_monitoring_no_fabricated_metrics(instance):
    c,ids,events,p=instance; d=get(c,'/api/dashboard').json(); assert d['demo'] and d['online']['ctr'] is None and d['online']['p95_scoring_ms'] is None; assert d['drift']['prediction_psi'] is None
    rec(c); d=get(c,'/api/dashboard').json(); assert d['online']['requests']==1 and d['online']['p95_scoring_ms']>=0 and d['online']['ctr'] is None
