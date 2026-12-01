from pathlib import Path
import numpy as np
import pytest
from tensorscope.store import TensorStore,Tensor

def put(store,id,a,dtype=None):
    np.save(store.root/(id+'.npy'),a)
    store.add(Tensor(id,id,id+'.npy',list(a.shape),dtype or str(a.dtype),['r','c']))

@pytest.fixture
def store(tmp_path): return TensorStore(tmp_path,cache_mib=1)

def unpack(result):
    data,shape,hit=result
    return np.frombuffer(data,dtype='<f4').reshape(shape)

def test_original_and_partial_boundary(store):
    a=(np.arange(13)[:,None]*100+np.arange(19)[None,:]).astype(np.float32)
    put(store,'a',a)
    np.testing.assert_array_equal(unpack(store.tile('a',10,16)),a[10:,16:])
    assert store.scalar('a',12,18)['value']=='1218'

@pytest.mark.parametrize('transpose',[False,True])
@pytest.mark.parametrize('reducer',['mean','maxabs'])
def test_lod_finite_mean_extrema_and_edges(store,transpose,reducer):
    a=np.arange(13*19,dtype=np.float32).reshape(13,19)-123
    a[0,0]=np.nan; a[1,1]=-np.inf; a[0,3]=-1000
    put(store,'a',a)
    view=a.T if transpose else a
    got=unpack(store.tile('a',0,0,4,transpose=transpose,reducer=reducer))
    for r in range(got.shape[0]):
        for c in range(got.shape[1]):
            b=view[r*4:r*4+4,c*4:c*4+4];v=b[np.isfinite(b)]
            expected=v.mean() if reducer=='mean' else v[np.argmax(np.abs(v))]
            assert got[r,c]==pytest.approx(expected)

def test_bf16_exact_and_nonfinite(store):
    a=np.array([0x3f80,0xbf80,0x3d00,0x7fc0,0x7f80,0xff80,0x8000],dtype=np.uint16)
    put(store,'bf',a,'bfloat16')
    for i,value in enumerate(['1','-1','0.03125','nan','inf','-inf','-0']):
        assert store.scalar('bf',0,i)['value']==value
    assert store.scalar('bf',0,0)['dtype']=='bfloat16'
    np.testing.assert_array_equal(unpack(store.tile('bf',0,0))[0,:3],[1,-1,.03125])

def test_int64_scalar_and_export_preserve_source_bits(store):
    a=np.array([[2**60+123,-2**60-7]],dtype=np.int64);put(store,'a',a)
    assert store.scalar('a',0,0)['value']==str(2**60+123)
    import io
    b=np.load(io.BytesIO(store.export('a',0,0,1,2)))
    assert b.dtype==np.int64
    np.testing.assert_array_equal(a,b)

def test_transpose_scalar_and_npy_export(store):
    a=np.arange(15,dtype=np.float16).reshape(3,5);put(store,'a',a)
    assert store.scalar('a',4,2,True)['value']=='14'
    import io
    b=np.load(io.BytesIO(store.export('a',1,0,2,3,True)))
    np.testing.assert_array_equal(b,a.T[1:3,:])

def test_cache_hit_and_byte_budget(store):
    put(store,'a',np.ones((512,512),dtype=np.float32))
    store.limit=256*256*4
    store.tile('a',0,0);assert store.tile('a',0,0)[2]
    store.tile('a',256,256)
    assert store.cache_bytes<=store.limit
    assert len(store.cache)==1
    store.clear();assert store.cache_bytes==0

@pytest.mark.parametrize('kwargs',[{'step':3},{'row':-1},{'rows':257},{'reducer':'unknown'}])
def test_invalid_tile_bounds(store,kwargs):
    put(store,'a',np.ones((4,4),dtype=np.float32))
    with pytest.raises(ValueError): store.tile('a',**({'row':0,'col':0}|kwargs))

def test_path_escape_rejected(store):
    with pytest.raises(ValueError): store.add(Tensor('evil','evil','../secret.npy',[4],'float32',['x']))

def test_scalar_preserves_boolean_and_big_endian_storage(store):
    put(store,'bool',np.array([[True,False]],dtype=np.bool_))
    assert store.scalar('bool',0,0)['value']=='true'
    put(store,'be',np.array([[1.]],dtype='>f4'))
    assert store.scalar('be',0,0)['bits']=='3f800000'
