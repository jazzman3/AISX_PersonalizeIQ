import os, sqlite3
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.synthetic import dataset
TOKENS={r:r+'-test-only-'+('x'*40) for r in ('admin','trainer','serving','viewer')}
def headers(role): return {'Authorization':'Bearer '+TOKENS[role]}
def setup_env(monkeypatch,path):
    monkeypatch.setenv('PERSONALIZEIQ_DB',str(path)); monkeypatch.setenv('PERSONALIZEIQ_HMAC_KEY','synthetic-test-key-only-'+('k'*40)); monkeypatch.setenv('PERSONALIZEIQ_DEMO','true')
    for r,v in TOKENS.items(): monkeypatch.setenv('PERSONALIZEIQ_'+r.upper()+'_TOKEN',v)
@pytest.fixture(scope='session')
def trained(tmp_path_factory):
    p=tmp_path_factory.mktemp('base')/'base.db'; patch=pytest.MonkeyPatch(); setup_env(patch,p)
    try:
        with TestClient(app) as client:
            cat,events=dataset(); h=headers('admin'); assert client.post('/api/catalog',json={'items':cat},headers=h).status_code==200
            for i in range(0,len(events),1000): assert client.post('/api/events',json={'events':events[i:i+1000]},headers=h).status_code==200
            ids=[]
            for seed in (42,7):
                r=client.post('/api/train',json={'seed':seed},headers=h); assert r.status_code==200,r.text; d=r.json(); assert d['metrics']['promotion_gate']; ids.append(d['model_id']); assert client.post('/api/models/'+ids[-1]+'/promote',json={},headers=h).status_code==200
            assert client.post('/api/models/'+ids[0]+'/promote',json={},headers=h).status_code==200
        return p,ids,events
    finally: patch.undo()
@pytest.fixture
def instance(trained,tmp_path,monkeypatch):
    p,ids,events=trained; dest=tmp_path/'db.sqlite'
    with sqlite3.connect(p) as a,sqlite3.connect(dest) as b: a.backup(b)
    setup_env(monkeypatch,dest)
    with TestClient(app) as client: yield client,ids,events,dest
@pytest.fixture
def empty(tmp_path,monkeypatch):
    setup_env(monkeypatch,tmp_path/'empty.db')
    with TestClient(app) as c: yield c
