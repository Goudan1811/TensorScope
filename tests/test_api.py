import io
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tensorscope import server
from tensorscope.store import TensorStore,Tensor

@pytest.fixture
def client(tmp_path,monkeypatch):
    for d in ['imports','cache']: (tmp_path/d).mkdir()
    store=TensorStore(tmp_path)
    a=np.arange(64,dtype=np.float32).reshape(8,8);np.save(tmp_path/'a.npy',a)
    store.add(Tensor('a','test','a.npy',[8,8],'float32',['r','c']))
    monkeypatch.setattr(server,'STORE',store);monkeypatch.setattr(server,'DATA',tmp_path)
    return TestClient(server.app)

def test_api_tile_and_scalar(client):
    r=client.get('/api/tile/a?row=2&col=3&rows=1&cols=2')
    assert r.status_code==200
    assert np.frombuffer(r.content,dtype='<f4').tolist()==[19.,20.]
    assert client.get('/api/scalar/a?row=2&col=3').json()['value']=='19'
    assert client.get('/api/scalar/a?row=99').status_code==422
    assert client.get('/api/tile/absent').status_code==404
    assert client.get('/api/tile/a?rows=10000').status_code==422

def test_origin_and_host_protection(client):
    assert client.post('/api/cache/clear',headers={'Origin':'https://example.org'}).status_code==403
    assert client.get('/api/status',headers={'Host':'example.org'}).status_code==403
    assert client.post('/api/cache/clear').status_code==200

def test_import_and_settings(client):
    buf=io.BytesIO();np.save(buf,np.arange(15,dtype=np.float16).reshape(3,5))
    r=client.post('/api/import?name=test.npy',content=buf.getvalue(),headers={'Content-Type':'application/octet-stream'})
    assert r.status_code==200,r.text
    meta=r.json();assert meta['stats']['method']=='sampled'
    assert client.get('/api/scalar/'+meta['id']+'?row=2&col=4').json()['value']=='14'
    assert client.post('/api/settings',json={'cache_mib':32}).json()['cache_limit_mib']==32
    assert client.post('/api/settings',json={'cache_mib':4096}).status_code==422

def test_bad_import_is_not_published(client):
    before=client.get('/api/status').json()['tensor_count']
    b=io.BytesIO();np.save(b,np.zeros((2,3,4),dtype=np.float32))
    assert client.post('/api/import?name=bad.npy',content=b.getvalue()).status_code==422
    assert client.get('/api/status').json()['tensor_count']==before

@pytest.mark.parametrize('kind',['junk','npz'])
def test_non_npy_files_are_rejected_without_leaks(client,kind):
    if kind=='npz':
        b=io.BytesIO();np.savez(b,x=np.zeros((3,3)));data=b.getvalue()
    else: data=b'not a tensor'
    r=client.post('/api/import?name=wrong.npy',content=data)
    assert r.status_code==422
    assert not list(server.DATA.glob('imports/*.tmp'))

def test_panel_widths_persist_and_validate(client):
    assert client.get('/api/layout').json()=={'nav_width':260,'inspector_width':296}
    widths={'nav_width':340,'inspector_width':280}
    assert client.post('/api/layout',json=widths).json()==widths
    assert client.get('/api/layout').json()==widths
    assert json.loads((server.DATA/'cache/ui-layout.json').read_text())==widths
    assert client.post('/api/layout',json={'nav_width':-1,'inspector_width':280}).status_code==422
    assert client.get('/api/layout').json()==widths

def test_corrupt_layout_uses_defaults(client):
    (server.DATA/'cache/ui-layout.json').write_text('invalid')
    assert client.get('/api/layout').json()=={'nav_width':260,'inspector_width':296}
