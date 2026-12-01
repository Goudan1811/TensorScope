"""Deterministic numerical fixture, NOT a pretrained Qwen model."""
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
from .store import Tensor, TensorStore

SCHEMA=2

def ensure_synthetic(store: TensorStore):
    folder=store.root/'snapshots'/'synthetic-v1'
    manifest=folder/'manifest.json'
    if manifest.exists():
        raw=json.loads(manifest.read_text(encoding='utf-8'))
        if raw.get('schema')==SCHEMA:
            for item in raw['tensors']: store.add(Tensor(**item))
            return
    folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261130)
    def save(id,name,a,axes,scope='',kind='activation',causal=False):
        a=np.asarray(a,dtype=np.float32)
        dest=folder/(id+'.npy')
        with dest.with_suffix('.tmp').open('wb') as f: np.save(f,a,allow_pickle=False)
        dest.with_suffix('.tmp').replace(dest)
        finite=a[np.isfinite(a)]
        stats={'min':float(finite.min()) if finite.size else 0.,'max':float(finite.max()) if finite.size else 1.,'method':'exact','finite_count':int(finite.size)}
        t=Tensor(id,name,str(dest.relative_to(store.root)),list(a.shape),'float32',axes,scope,kind,causal,stats)
        store.add(t)
        return a
    token_channel=['Token position','Channel']
    x=save('b07.input','Block input',rng.standard_normal((1024,1024),dtype=np.float32),token_channel,'block')
    norm=lambda a: a/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+1e-6)
    xn=save('b07.norm.output','Input RMSNorm output',norm(x),token_channel,'norm')
    save('b07.norm.weight','RMSNorm weight',np.ones(1024),['Channel'],'norm','weight')
    raw=[]
    for letter in ['q','k','v']:
        w=save('b07.w'+letter,'W'+letter+' · head slice',rng.standard_normal((128,1024),dtype=np.float32)/32,['Head channel','Input channel'],'attention','weight')
        y=save('b07.'+letter+'.linear',letter.upper()+' projection',xn@w.T,['Token position','Head channel'],'attention')
        if letter!='v':
            yn=save('b07.'+letter+'.norm',letter.upper()+' RMSNorm',norm(y),['Token position','Head channel'],'attention')
            angles=np.arange(1024,dtype=np.float32)[:,None]*np.power(1e6,-np.arange(0,128,2,dtype=np.float32)/128)[None,:]
            angles=np.concatenate([angles,angles],axis=-1)
            rotated=np.concatenate([-yn[:,64:],yn[:,:64]],axis=-1)
            y=save('b07.'+letter+'.rope',letter.upper()+' after RoPE',yn*np.cos(angles)+rotated*np.sin(angles),['Token position','Head channel'],'attention')
        raw.append(y)
    q,k,v=raw
    scores=save('b07.scores','Scaled attention scores',q@k.T/np.sqrt(np.float32(128)),['Query token','Key token'],'attention')
    mask=np.triu(np.ones((1024,1024),dtype=bool),1)
    masked=save('b07.masked','Masked scores',np.where(mask,-np.inf,scores),['Query token','Key token'],'attention',causal=True)
    exp=np.exp(masked-np.max(masked,axis=-1,keepdims=True))
    p=save('b07.p','Attention probabilities P',exp/np.sum(exp,axis=-1,keepdims=True),['Query token','Key token'],'attention',causal=True)
    save('b07.pv','PV · one head',p@v,['Token position','Head channel'],'attention')
    # FFN weights and computations have the real adapter's dimensional layout, but are random fixtures.
    gate=up=None
    for name in ['gate','up']:
        w=save('b07.ffn.'+name+'.weight',name+' projection weight',rng.standard_normal((3072,1024),dtype=np.float32)/32,['FFN channel','Input channel'],'ffn','weight')
        z=save('b07.ffn.'+name,name+' projection output',xn@w.T,['Token position','FFN channel'],'ffn')
        if name=='gate': gate=z
        else: up=z
    silu=save('b07.ffn.silu','SiLU(gate)',gate/(1+np.exp(-gate)),['Token position','FFN channel'],'ffn')
    mul=save('b07.ffn.mul','SiLU(gate) × up',silu*up,['Token position','FFN channel'],'ffn')
    down=save('b07.ffn.down.weight','down projection weight',rng.standard_normal((1024,3072),dtype=np.float32)/np.sqrt(np.float32(3072)),['Output channel','FFN channel'],'ffn','weight')
    save('b07.ffn.down','FFN down output',mul@down.T,token_channel,'ffn')
    save('embedding.sample','Embedding · synthetic subset',rng.standard_normal((4096,1024),dtype=np.float32)/32,['Vocabulary index (subset)','Channel'],'embedding','weight')
    bf=np.array([0x0000,0x3f80,0xbf80,0x3d00,0x7fc0,0x7f80,0xff80,0x8000],dtype=np.uint16)
    np.save(folder/'bf16.npy',bf,allow_pickle=False)
    store.add(Tensor('bf16.sample','BF16 bit-pattern reference',str((folder/'bf16.npy').relative_to(store.root)),[8],'bfloat16',['Index'],scope='validation',stats={'min':-1.,'max':1.,'method':'exact'}))
    raw={'schema':SCHEMA,'source':'synthetic','seed':20261130,'model_inference':False,'tensors':[asdict(t) for t in store.tensors.values()]}
    manifest.with_suffix('.tmp').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest.with_suffix('.tmp').replace(manifest)
