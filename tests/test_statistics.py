import numpy as np
import pytest
from fastapi.testclient import TestClient
from tensorscope.store import Tensor,TensorStore
from tensorscope import server

def add(store,id,a,dtype=None,**kw):
    np.save(store.root/(id+'.npy'),a)
    store.add(Tensor(id,id,id+'.npy',list(a.shape),dtype or str(a.dtype),['r','c'],**kw))

def test_full_range_finds_sparse_outlier_and_histograms(tmp_path):
    s=TensorStore(tmp_path);a=np.zeros((1024,128),dtype=np.float32);a[861,116]=180;a[3,119]=-193
    add(s,'outlier',a,kind='weight',stats={'min':-10.,'max':10.,'method':'sampled'})
    r=s.statistics.get('outlier')
    assert (r['min'],r['max'],r['color_min'],r['color_max'])==(-193,180,-193,193)
    assert r['variance']==pytest.approx(np.var(a,dtype=np.float64))
    for hist in r['histograms'].values():
        assert sum(hist['counts'])==a.size
        assert hist['edges'][0]==-193 and hist['edges'][-1]==193

def test_mask_nonfinite_and_population_variance(tmp_path):
    s=TensorStore(tmp_path);a=np.array([[1,-1e30,2e30],[2,np.nan,3e30],[3,4,np.inf]],dtype=np.float32)
    add(s,'m',a,causal=True)
    r=s.statistics.get('m');assert r['masked_count']==3 and r['nonfinite_count']==2
    assert r['count']==4 and r['min']==1 and r['max']==4
    col=s.statistics.get('m','column',1)
    assert col['masked_count']==1 and col['nonfinite_count']==1 and col['count']==1
    assert col['mean']==4 and col['variance']==0

def test_bf16_head_view_and_axis_bounds(tmp_path):
    s=TensorStore(tmp_path);bits=np.array([[0x3f80,0x4000,0x4040],[0x4080,0x40a0,0x40c0]],dtype=np.uint16)
    add(s,'full',bits,'bfloat16');s.add(Tensor('head','head','full.npy',[2,2],'bfloat16',['r','c'],storage_shape=[2,3],col_offset=1))
    r=s.statistics.get('head','row',1);assert r['min']==5 and r['max']==6 and r['mean']==5.5 and r['variance']==.25
    assert s.statistics.get('head')['count']==4
    with pytest.raises(ValueError):s.statistics.get('head','column',2)

def test_stats_fortran_and_cache_fingerprint(tmp_path,monkeypatch):
    s=TensorStore(tmp_path);a=np.asfortranarray(np.arange(60,dtype=np.float32).reshape(10,6));add(s,'f',a)
    assert s.statistics.get('f','column',3)['mean']==np.mean(a[:,3])
    r=s.statistics.get('f');assert r['mean']==29.5
    other=TensorStore(tmp_path);other.add(s.tensors['f'])
    monkeypatch.setattr(other.statistics,'compute',lambda *a:(_ for _ in ()).throw(AssertionError('should read disk cache')))
    assert other.statistics.get('f')['max']==59
    np.save(tmp_path/'f.npy',a+100)
    assert s.statistics.get('f')['max']==159

def test_empty_finite_axis_and_zero_global(tmp_path):
    s=TensorStore(tmp_path);add(s,'empty',np.array([[np.inf,np.nan]],dtype=np.float32))
    r=s.statistics.get('empty','row',0);assert r['count']==0 and r['mean'] is None and r['variance'] is None
    add(s,'zero',np.zeros((2,4),dtype=np.float32),kind='weight')
    r=s.statistics.get('zero');assert r['absmax']==0 and (r['color_min'],r['color_max'])==(-1,1)
    assert sum(r['histograms']['log']['counts'])==8

def test_statistics_api_transposed_axis(tmp_path,monkeypatch):
    s=TensorStore(tmp_path);a=np.arange(12,dtype=np.float32).reshape(3,4);add(s,'a',a)
    monkeypatch.setattr(server,'STORE',s);monkeypatch.setattr(server,'DATA',tmp_path)
    c=TestClient(server.app)
    r=c.get('/api/statistics/a?axis=row&index=2&transpose=true').json()
    assert r['axis']=='row' and r['source_axis']=='column' and r['mean']==6 and r['count']==3
    assert c.get('/api/statistics/a?axis=other').status_code==422
    assert c.get('/api/statistics/a?axis=column&index=4').status_code==422
    assert c.get('/api/statistics/absent').status_code==404
