import json
from dataclasses import asdict
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tensorscope import server
from tensorscope.store import Tensor,TensorStore
from tensorscope.catalog import finalize_relations

def test_sliced_bf16_alias_preserves_bits_and_transpose(tmp_path):
    raw=np.arange(100,dtype=np.uint16).reshape(10,10)+16000;np.save(tmp_path/'a.npy',raw)
    s=TensorStore(tmp_path);s.add(Tensor('view','view','a.npy',[3,4],'bfloat16',['r','c'],storage_shape=[10,10],row_offset=2,col_offset=5))
    assert np.array_equal(s.array('view'),raw[2:5,5:9])
    assert s.scalar('view',1,2)['bits']==raw[3,7].tobytes().hex()
    assert s.scalar('view',2,1,True)=={**s.scalar('view',1,2),'row':2,'col':1}
    with pytest.raises(ValueError):s.add(Tensor('bad','bad','a.npy',[3,4],'bfloat16',['r','c'],storage_shape=[10,10],row_offset=9))

def test_large_strided_alias_uses_correct_file_offsets(tmp_path):
    a=np.lib.format.open_memmap(tmp_path/'big.npy',mode='w+',dtype='float32',shape=(8192,4096))
    a[103:106,207:211]=np.arange(12).reshape(3,4);a.flush();del a
    s=TensorStore(tmp_path);s.add(Tensor('v','v','big.npy',[8000,3800],'float32',['r','c'],storage_shape=[8192,4096],row_offset=100,col_offset=200))
    v=s.array('v');assert v.nbytes>64*2**20
    np.testing.assert_array_equal(s._read_block(v,3,6,7,11,'float32'),np.arange(12).reshape(3,4))

def test_default_real_and_explicit_synthetic_are_isolated(tmp_path,monkeypatch):
    (tmp_path/'cache').mkdir();folder=tmp_path/'snapshots/real-test';folder.mkdir(parents=True)
    np.save(folder/'value.npy',np.array([[16384]],dtype=np.uint16))
    tensor=Tensor('real','real','snapshots/real-test/value.npy',[1,1],'bfloat16',['r','c'])
    manifest={'complete':True,'snapshot':{'id':'real-test','mode':'full','source':'huggingface'},'structure':{'blocks':28},'tensors':[asdict(tensor)],'validation':{},'physical_bytes':130}
    (folder/'manifest.json').write_text(json.dumps(manifest));(tmp_path/'cache/default-snapshot.json').write_text('{"id":"real-test"}')
    s=TensorStore(tmp_path);np.save(tmp_path/'s.npy',np.ones((1,1),dtype=np.float32));s.add(Tensor('s','s','s.npy',[1,1],'float32',['r','c']))
    monkeypatch.setattr(server,'DATA',tmp_path);monkeypatch.setattr(server,'STORE',s);monkeypatch.setattr(server,'REAL_STORE',None);monkeypatch.setattr(server,'REAL_KEY',None)
    c=TestClient(server.app)
    assert c.get('/api/session').json()['snapshot']['id']=='real-test'
    assert c.get('/api/scalar/real').json()['value']=='2'
    assert c.get('/api/scalar/s?snapshot=synthetic-v1').json()['value']=='1'
    assert c.get('/api/scalar/real?snapshot=synthetic-v1').status_code==404
    assert c.get('/api/session?snapshot=..').status_code==422
    c.post('/api/settings',json={'cache_mib':64});assert c.get('/api/status').json()['cache_limit_mib']==64
    c.post('/api/cache/clear');assert c.get('/api/status').json()['cache_mib']==0

def test_catalog_rejects_dangling_provenance():
    with pytest.raises(ValueError):finalize_relations({'bad':{'id':'bad','inputs':{'Input':'absent'}}},0,0)
