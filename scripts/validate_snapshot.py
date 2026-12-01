"""Audit raw snapshot assets without loading a model or importing torch."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from tensorscope.store import Tensor,TensorStore

def audit(sid,hashes=False):
    started=time.perf_counter();folder=ROOT/'data/snapshots'/sid
    m=json.loads((folder/'manifest.json').read_text(encoding='utf-8'));assert m['complete']
    input_path=ROOT/'data'/m['input_file']
    record=json.loads(input_path.read_text(encoding='utf-8'))
    assert len(record['input_ids'])==m['snapshot']['tokens']
    assert hashlib.sha256(np.array(record['input_ids'],dtype='<i8').tobytes()).hexdigest()==record['token_ids_sha256']
    if m.get('input_sha256'):assert hashlib.sha256(input_path.read_bytes()).hexdigest()==m['input_sha256']
    store=TensorStore(ROOT/'data');items={t['id']:t for t in m['tensors']}
    for t in items.values():
        store.add(Tensor(**t));a=store.array(t['id']);assert a.shape==tuple(t['shape'] if len(t['shape'])==2 else [1,t['shape'][0]])
        for value in (t.get('inputs') or {}).values():assert value in items,(t['id'],value)
        a._mmap.close()
    blocks=m['structure']['blocks'];heads=m['structure']['q_heads'];hd=m['structure']['head_dim'];groups=heads//m['structure']['kv_heads']
    present_blocks=[b for b in range(blocks) if f'b{b:02d}.input' in items]
    for b in present_blocks:
        for h in range(heads):
            for role,index in [('q',h),('k',h//groups),('v',h//groups)]:
                view=items[f'b{b:02d}.h{h:02d}.w{role}'];full=items[f'b{b:02d}.attn.{role}.weight']
                assert view['path']==full['path'] and view['row_offset']==index*hd and view['shape']==[hd,full['shape'][1]]
    probabilities=0
    for b in range(blocks):
        pid=f'b{b:02d}.h00.p'
        if pid not in items:continue
        pf=store.array(pid+'.fp32');raw=store.array(pid)
        bits=np.asarray(pf).view(np.uint32)
        rounded=((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
        assert np.array_equal(raw,rounded),pid
        assert np.max(np.abs(np.asarray(pf).sum(-1)-1))<2e-6
        assert np.count_nonzero(np.triu(np.asarray(raw),1))==0
        pf._mmap.close();raw._mmap.close();probabilities+=1
    if 'embedding.weight' in items:
        assert items['embedding.weight']['path']==items['lm_head.weight']['path']
    unique={t['path']:t for t in items.values() if t['kind']=='weight' and not t.get('storage_shape')}
    params=sum(np.prod(t['shape'],dtype=np.int64) for t in unique.values())
    if m['snapshot']['mode']=='full':assert params==596049920
    checked=0;paths={str((ROOT/'data'/t['path']).resolve()) for t in items.values()}
    if hashes:
        for path in sorted(paths):
            p=Path(path);record=m['files'][p.name];h=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
            assert h.hexdigest()==record['sha256'],str(p)
            checked+=1
    report={'snapshot':sid,'tensor_headers_and_views_verified':len(items),'unique_parameters':int(params),'all_head_weight_offsets_verified':len(present_blocks)*heads*3,'softmax_fp32_to_bf16_and_mask_verified_heads':probabilities,'sha256_verified_files':checked,'raw_referenced_files':len(paths),'torch_imported':'torch' in sys.modules,'process_rss_mib':round(psutil.Process().memory_info().rss/2**20,1),'elapsed_s':round(time.perf_counter()-started,2),'result':'passed'}
    (ROOT/'reports'/(sid+'-audit.json')).write_text(json.dumps(report,indent=2),encoding='utf-8');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('snapshot',nargs='?',default='qwen3-06b-block00-preview');p.add_argument('--hashes',action='store_true');a=p.parse_args();print(json.dumps(audit(a.snapshot,a.hashes),indent=2))
