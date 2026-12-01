"""BF16 Qwen3 capture worker. Runs outside the lightweight viewer process."""
from pathlib import Path
import os
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse, json, time, hashlib, sys, traceback, shutil, threading
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as qwen
from tensorscope.store import Tensor
from tensorscope.catalog import finalize_relations
from dataclasses import asdict
from tensorscope.model_assets import prepare, sha256, MODEL_REV

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

class Capture:
    def __init__(self,args):
        self.args=args;self.start=time.perf_counter();self.peak=0;self.done=False
        self.job=ROOT/'data/cache/jobs'/args.job;self.job.mkdir(parents=True,exist_ok=True)
        self.state={'id':args.job,'status':'running','mode':args.mode,'message':'初始化BF16采集环境','started':time.time(),'pid':os.getpid(),'process_created':psutil.Process().create_time()}
        self.folder=ROOT/'data/snapshots'/args.job;self.folder.mkdir(parents=True,exist_ok=True)
        self.items={};self.files={};self.handles=[];self.enabled=True;self.checks=[];self.source_manifest=None
        self.code_sha256=sha256(Path(__file__))
        if args.replay:
            if not 0<=args.layer<=27:raise ValueError('重放需要选择0–27层')
            source_path=ROOT/'data/snapshots'/args.replay/'manifest.json'
            self.source_manifest=json.loads(source_path.read_text(encoding='utf-8'))
            if not self.source_manifest.get('complete'):raise ValueError('不能重放未完成快照')
            self.items={item['id']:dict(item) for item in self.source_manifest['tensors']}
            self.inherited_ids=set(self.items)
        threading.Thread(target=self.monitor,daemon=True).start()
    def monitor(self):
        while not self.done:
            self.peak=max(self.peak,psutil.Process().memory_info().rss)
            time.sleep(.2)
    def progress(self,msg):
        if self.state['status']=='running' and (self.job/'cancel').exists():raise InterruptedError('用户取消采集，已有完整快照不受影响')
        self.state.update(message=msg,elapsed_s=round(time.perf_counter()-self.start,1),peak_rss_mib=round(self.peak/2**20,1));atomic(self.job/'state.json',self.state)
        print(msg,flush=True)
    def save(self,id,x,name=None,kind='activation',causal=False,inputs=None,force=False):
        if not self.enabled and kind!='weight' and not force:return
        if id in self.items:return
        self.progress('保存 '+id)
        x=x.detach().cpu().contiguous()
        if x.ndim>2:
            if x.shape[0]!=1:raise ValueError('只支持batch=1')
            x=x[0].reshape(x.shape[1],-1)
        dtype=str(x.dtype).split('.')[-1]
        a=x.view(torch.uint16).numpy() if x.dtype==torch.bfloat16 else x.numpy()
        path=self.folder/(id+'.npy');np.save(path,a,allow_pickle=False)
        # Range is sampled explicitly, never used as a claim about extrema.
        if causal and x.ndim==2:
            ys=torch.arange(0,x.shape[0],max(1,x.shape[0]//128));xs=torch.arange(0,x.shape[1],max(1,x.shape[1]//128))
            sample=x[ys[:,None],xs].float();sample=sample[xs[None,:]<=ys[:,None]]
        else:sample=x.reshape(-1)[::max(1,x.numel()//16384)].float()
        finite=sample[torch.isfinite(sample)]
        stats={'min':float(finite.min()) if finite.numel() else 0.,'max':float(finite.max()) if finite.numel() else 1.,'method':'sampled'}
        t=Tensor(id,name or id,path.relative_to(ROOT/'data').as_posix(),list(a.shape),dtype,['Token','Channel'] if kind!='weight' else ['Output channel','Input channel'],scope=id.split('.')[0],kind=kind,causal=causal,stats=stats,origin='Qwen/Qwen3-0.6B · 官方BF16权重 · CPU eager实际前向',inputs=inputs)
        if x.ndim==1:t.axes=['Channel']
        if causal:t.axes=['Query token','Key token']
        self.items[id]=asdict(t);self.files[path.name]={'size':path.stat().st_size,'sha256':sha256(path)}
    def alias(self,id,source,rows=None,cols=None,name=None,inputs=None):
        if source not in self.items:return
        t=dict(self.items[source]);s=t['shape']
        if len(s)!=2:
            t.update(id=id,name=name or id,inputs=inputs);self.items[id]=t;return
        rows=rows or (0,s[0]);cols=cols or (0,s[1]);t.update(id=id,name=name or id,storage_shape=t.get('storage_shape') or s,shape=[rows[1]-rows[0],cols[1]-cols[0]],row_offset=t.get('row_offset',0)+rows[0],col_offset=t.get('col_offset',0)+cols[0],inputs=inputs)
        self.items[id]=t
    def bind(self,module,id,input_id=None):
        def hook(m,args,out):
            if input_id:self.save(input_id,args[0])
            relations={'Input':input_id} if input_id else {}
            if hasattr(m,'weight'):relations['Weight']=id.removesuffix('.output')+'.weight'
            self.save(id,out,inputs=relations or None)
        self.handles.append(module.register_forward_hook(hook))
    def run(self):
        self.progress('检查官方模型和WikiText-2 test数据')
        modeldir=ROOT/'data/models/Qwen3-0.6B';dsdir=ROOT/'data/datasets/wikitext'
        if not (modeldir/'source-manifest.json').exists() or not (dsdir/'source-manifest.json').exists():prepare(self.progress,lambda:(self.job/'cancel').exists())
        required=16*2**30 if self.args.mode=='full' else 3*2**30
        if self.args.mode=='full':required=max(required,int(1.3*(1.2e9+4480*self.args.tokens**2+3.6e6*self.args.tokens)))
        if self.args.replay:required=2*2**30
        if shutil.disk_usage(ROOT).free<required:raise ValueError(f'采集至少预留{required/2**30:.1f}GiB磁盘空间')
        torch.set_num_threads(4);torch.set_num_interop_threads(2);torch.manual_seed(0)
        tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False)
        if self.source_manifest:
            input_record=json.loads((ROOT/'data'/self.source_manifest['input_file']).read_text(encoding='utf-8'));ids=input_record['input_ids'];self.args.tokens=len(ids)
            if self.source_manifest['model_source']['revision']!=MODEL_REV:raise ValueError('检查点模型版本与采集代码不一致')
        else:
            ds=json.loads((dsdir/'source-manifest.json').read_text(encoding='utf-8'))
            import pyarrow.parquet as pq
            rows=pq.read_table(dsdir/ds['file'],columns=['text']).column('text').to_pylist()
            text='';used=0
            for i,row in enumerate(rows):
                text+='\n\n'*(i>0)+row;used=i+1
                ids=tokenizer(text,add_special_tokens=False)['input_ids']
                if len(ids)>=self.args.tokens:break
            ids=ids[:self.args.tokens]
            if len(ids)!=self.args.tokens:raise ValueError('测试语料不足')
            input_record={'dataset':ds,'rows':[0,used],'join':'\\n\\n','selection':'first N tokens; add_special_tokens=False; no chat template','tokens':len(ids),'input_ids':ids,'token_strings':tokenizer.convert_ids_to_tokens(ids),'decoded_text':tokenizer.decode(ids),'source_text':text,'tokenizer_revision':MODEL_REV,'token_ids_sha256':hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest()}
        atomic(self.folder/'input.json',input_record)
        self.progress('加载官方模型，保持BF16；不使用AMD/DirectML')
        model=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='eager').eval()
        cfg=model.config;self.config=cfg
        self.progress('导出完整权重及共享引用')
        def wid(n):
            n=n.replace('model.embed_tokens.weight','embedding.weight').replace('model.norm.weight','final.norm.weight')
            if n.startswith('model.layers.'):
                p=n.split('.');base=f'b{int(p[2]):02d}';tail='.'.join(p[3:])
                tail=tail.replace('self_attn.','attn.').replace('input_layernorm','norm').replace('post_attention_layernorm','postnorm').replace('mlp.','ffn.').replace('_proj','')
                n=base+'.'+tail
            return n
        for n,p in model.named_parameters():self.save(wid(n),p,kind='weight')
        self.alias('lm_head.weight','embedding.weight',name='LM head · tied embedding weight')
        for b,block in enumerate(model.model.layers):
            base=f'b{b:02d}'
            for h in range(cfg.num_attention_heads):
                g=h//(cfg.num_attention_heads//cfg.num_key_value_heads);hd=cfg.head_dim
                for role,index in [('q',h),('k',g),('v',g)]:self.alias(f'{base}.h{h:02d}.w{role}',f'{base}.attn.{role}.weight',rows=(index*hd,(index+1)*hd),name=f'W_{role} · h={h}' if role=='q' else f'W_{role} · g={g}')
        self.bind(model.model.embed_tokens,'embedding.output','input.ids')
        def rope_hook(m,args,out):
            self.save('rope.cos',out[0],force=True);self.save('rope.sin',out[1],force=True)
        self.handles.append(model.model.rotary_emb.register_forward_hook(rope_hook))
        self.handles.append(model.model.norm.register_forward_pre_hook(lambda m,a:setattr(self,'enabled',True)))
        self.bind(model.model.norm,'final.norm.output','final.norm.input')
        self.bind(model.lm_head,'lm_head.output','lm_head.input')
        old_norm=qwen.Qwen3RMSNorm.forward;old_eager=qwen.eager_attention_forward
        norm_ids={id(model.model.norm):'final.norm'}
        for b,block in enumerate(model.model.layers):
            base=f'b{b:02d}'
            norm_ids.update({id(block.input_layernorm):base+'.norm',id(block.post_attention_layernorm):base+'.postnorm',id(block.self_attn.q_norm):base+'.attn.q_norm',id(block.self_attn.k_norm):base+'.attn.k_norm'})
            def pre(m,a,k,b=b,base=base):
                self.enabled=self.args.mode=='full' or self.args.layer==b
                self.progress(f'前向 Block {b+1}/{cfg.num_hidden_layers}')
                self.save(base+'.input',a[0] if a else k['hidden_states'],force=True)
            self.handles.append(block.register_forward_pre_hook(pre,with_kwargs=True))
            self.bind(block,base+'.output')
            self.bind(block.post_attention_layernorm,base+'.postnorm.output',base+'.attention.residual')
            for role in ['q','k','v','o']:self.bind(getattr(block.self_attn,role+'_proj'),base+'.attn.'+role+'.output',base+'.attn.'+role+'.input')
            for role in ['gate','up','down']:self.bind(getattr(block.mlp,role+'_proj'),base+'.ffn.'+role,base+'.ffn.'+role+'.input')
            self.bind(block.mlp.act_fn,base+'.ffn.silu')
        def norm_forward(m,x):
            dtype=x.dtype;xf=x.float();variance=xf.pow(2).mean(-1,keepdim=True);inv=torch.rsqrt(variance+m.variance_epsilon);normalized=xf*inv;out=m.weight*normalized.to(dtype)
            base=norm_ids[id(m)]
            self.save(base+'.input',x);self.save(base+'.variance',variance);self.save(base+'.inv_rms',inv);self.save(base+'.normalized_fp32',normalized);self.save(base+'.output',out,inputs={'Input':base+'.input','Weight':base+'.weight','Variance':base+'.variance','Inverse RMS':base+'.inv_rms','FP32 normalized':base+'.normalized_fp32'})
            return out
        def attention(m,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
            base=f'b{m.layer_idx:02d}';kr=qwen.repeat_kv(key,m.num_key_value_groups);vr=qwen.repeat_kv(value,m.num_key_value_groups)
            scores=torch.matmul(query,kr.transpose(2,3))*scaling
            masked=scores if attention_mask is None else scores+attention_mask[:,:,:,:kr.shape[-2]]
            pf=torch.nn.functional.softmax(masked,dim=-1,dtype=torch.float32);p=pf.to(query.dtype)
            out=torch.matmul(p,vr).transpose(1,2).contiguous()
            # Compare instrumentation against the unmodified pinned HF eager operator.
            ref,rp=old_eager(m,query,key,value,attention_mask,scaling,dropout,**kwargs)
            if not torch.equal(out,ref) or not torch.equal(p,rp):raise ValueError('attention采集实现与原始HF eager不一致')
            self.checks.append({'block':m.layer_idx,'attention_bitwise_equal':True,'fp32_softmax_row_sum_max_error':float((pf.sum(-1)-1).abs().max())})
            if self.enabled:
                for h in range(cfg.num_attention_heads):
                    g=h//m.num_key_value_groups;hb=f'{base}.h{h:02d}'
                    for role,x in [('q.rope',query[0,h]),('k.rope',key[0,g]),('v.linear',value[0,g]),('scores',scores[0,h]),('masked',masked[0,h]),('p.fp32',pf[0,h]),('p',p[0,h]),('pv',out[0,:,h])]:
                        self.save(hb+'.'+role,x,causal=role in ('masked','p','p.fp32'))
                    for role,index in [('q',h),('k',g),('v',g)]:
                        self.alias(hb+f'.{role}.linear',base+f'.attn.{role}.output',cols=(index*cfg.head_dim,(index+1)*cfg.head_dim),inputs={'Input':base+'.norm.output','Weight':hb+'.w'+role})
                    for role,index in [('q',h),('k',g)]:self.alias(hb+f'.{role}.norm',base+f'.attn.{role}_norm.output',cols=(index*cfg.head_dim,(index+1)*cfg.head_dim))
                    for role,inputs in {'scores':{'Q':hb+'.q.rope','K':hb+'.k.rope'},'masked':{'Input':hb+'.scores'},'p':{'Input':hb+'.masked','FP32 softmax':hb+'.p.fp32'},'pv':{'P':hb+'.p','V':hb+'.v.linear'}}.items():self.items[hb+'.'+role]['inputs']=inputs
            return out,p
        qwen.Qwen3RMSNorm.forward=norm_forward;qwen.eager_attention_forward=attention
        x=torch.tensor([ids],dtype=torch.int64)
        self.save('position.ids',torch.arange(len(ids),dtype=torch.int64))
        self.save('input.attention_mask',torch.ones((1,len(ids)),dtype=torch.int64))
        inference_start=time.perf_counter()
        try:
            with torch.inference_mode():
                if self.source_manifest:
                    base=f'b{self.args.layer:02d}';item=self.items[base+'.input'];path=ROOT/'data'/item['path']
                    expected=self.source_manifest['files'].get(path.name)
                    if expected and sha256(path)!=expected['sha256']:raise ValueError('输入检查点SHA256不匹配')
                    a=np.load(path,allow_pickle=False)
                    hidden=torch.from_numpy(a.copy()).view(torch.bfloat16).unsqueeze(0)
                    position_ids=torch.arange(len(ids)).unsqueeze(0);cache_position=torch.arange(len(ids))
                    embeddings=model.model.rotary_emb(hidden,position_ids)
                    from transformers.masking_utils import create_causal_mask
                    mask=create_causal_mask(config=cfg,input_embeds=hidden,attention_mask=torch.ones((1,len(ids)),dtype=torch.int64),cache_position=cache_position,past_key_values=None,position_ids=position_ids)
                    replay_kwargs={'attention_mask':mask,'position_ids':position_ids,'cache_position':cache_position,'position_embeddings':embeddings,'use_cache':False}
                    captured_output=model.model.layers[self.args.layer](hidden,**replay_kwargs)
                else:
                    result=model(input_ids=x,use_cache=False);captured_output=result.logits
        finally:
            qwen.Qwen3RMSNorm.forward=old_norm;qwen.eager_attention_forward=old_eager
            for handle in self.handles:handle.remove()
        capture_s=time.perf_counter()-inference_start
        self.enabled=True
        # Final norm / LM head always retained in checkpoint mode as well.
        if not self.source_manifest and 'lm_head.output' not in self.items:self.save('lm_head.output',captured_output,force=True)
        for b in range(cfg.num_hidden_layers):
            base=f'b{b:02d}'
            self.alias(base+'.ffn.mul',base+'.ffn.down.input',inputs={'SiLU':base+'.ffn.silu','Up':base+'.ffn.up'})
            for role in ['gate','up','down']:
                tid=base+'.ffn.'+role
                if tid in self.items:self.items[tid]['inputs']={'Input':base+('.ffn.mul' if role=='down' else '.postnorm.output'),'Weight':tid+'.weight'}
        self.progress('关闭所有采集钩子，运行未修改HF前向核对'+('选定层输出' if self.source_manifest else '全部logits'))
        ref_start=time.perf_counter()
        with torch.inference_mode():reference=model.model.layers[self.args.layer](hidden,**replay_kwargs) if self.source_manifest else model(input_ids=x,use_cache=False).logits
        maxdiff=0.;equal=True
        for row in range(0,len(ids),32):
            a=captured_output[:,row:row+32];r=reference[:,row:row+32]
            equal=equal and torch.equal(a,r);maxdiff=max(maxdiff,float((a.float()-r.float()).abs().max()))
        if not equal:raise ValueError(f'与未修改HF模型logits不逐位相同，max_abs={maxdiff}')
        checkpoint_equal=None
        if self.source_manifest:
            next_id=f'b{self.args.layer+1:02d}.input' if self.args.layer+1<cfg.num_hidden_layers else 'final.norm.input'
            expected=torch.from_numpy(np.load(ROOT/'data'/self.items[next_id]['path'],allow_pickle=False)).view(torch.bfloat16).unsqueeze(0)
            checkpoint_equal=torch.equal(captured_output,expected)
            if not checkpoint_equal:raise ValueError('重放结果与原快照下一层输入不一致')
        finalize_relations(self.items,cfg.num_hidden_layers,cfg.num_attention_heads)
        for b in range(cfg.num_hidden_layers):
            base=f'b{b:02d}'
            assert base+'.input' in self.items
            if self.args.mode=='full' or self.args.layer==b:
                for suffix in ['norm.output','postnorm.output','attn.o.output','attention.residual','ffn.gate','ffn.up','ffn.silu','ffn.mul','ffn.down','output']:
                    assert base+'.'+suffix in self.items,(base,suffix)
                for h in range(cfg.num_attention_heads):
                    for suffix in ['wq','wk','wv','q.linear','q.norm','q.rope','k.linear','k.norm','k.rope','v.linear','scores','masked','p.fp32','p','pv']:
                        assert f'{base}.h{h:02d}.'+suffix in self.items,(base,h,suffix)
        validation={'full_logits_bitwise_equal':equal if not self.source_manifest else None,'replayed_block_bitwise_equal':equal if self.source_manifest else None,'replayed_block':self.args.layer if self.source_manifest else None,'logits_max_abs_error':maxdiff if not self.source_manifest else None,'reference_forward_s':time.perf_counter()-ref_start,'attention_checks':self.checks,'tokens':len(ids),'batch':1,'dtype':'bfloat16','capture_forward_s':capture_s,'wall_s':time.perf_counter()-self.start,'peak_rss_mib':round(self.peak/2**20,1),'unique_parameters':sum(p.numel() for p in model.parameters()),'torch':torch.__version__,'transformers':__import__('transformers').__version__,'backend':'CPU eager; 4 intra-op threads; no autocast; use_cache=False','scope':'semantic operator tensors, not CPU kernel-internal accumulators or scratch buffers'}
        physical_bytes=sum(f['size'] for f in self.files.values())
        validation['matches_next_input_checkpoint']=checkpoint_equal
        validation['capture_code_sha256']=self.code_sha256
        manifest={'schema_version':2,'snapshot':{'id':self.args.job,'label':f'Qwen3-0.6B · WikiText-2 test · {len(ids)} tokens · BF16 · '+('完整' if self.args.mode=='full' else '检查点'+(f' · 补算 L{self.args.layer:02d}' if self.args.layer>=0 else '')),'source':'huggingface','dtype':'bfloat16','model_inference':True,'mode':self.args.mode,'tokens':len(ids)},'structure':{'model':'Qwen3-0.6B','blocks':cfg.num_hidden_layers,'q_heads':cfg.num_attention_heads,'kv_heads':cfg.num_key_value_heads,'head_dim':cfg.head_dim},'model_source':json.loads((modeldir/'source-manifest.json').read_text()),'input_file':(self.folder/'input.json').relative_to(ROOT/'data').as_posix(),'tensors':list(self.items.values()),'files':self.files,'validation':validation,'physical_bytes':physical_bytes,'complete':True}
        manifest['input_sha256']=sha256(self.folder/'input.json')
        atomic(self.folder/'manifest.json',manifest)
        if self.source_manifest:manifest['parent_snapshot']=self.args.replay;manifest['files']={**self.source_manifest['files'],**self.files};manifest['physical_bytes']=physical_bytes;manifest['referenced_bytes']=self.source_manifest['physical_bytes']+self.source_manifest.get('referenced_bytes',0);atomic(self.folder/'manifest.json',manifest)
        if self.args.mode=='full' and not self.args.replay:
            atomic(ROOT/'data/cache/default-snapshot.json',{'id':self.args.job})
            atomic(ROOT/'reports/real-demo-validation.json',{'snapshot':manifest['snapshot'],'validation':validation,'physical_bytes':physical_bytes,'tensors':len(self.items),'files':len(self.files)})
        self.state.update(status='complete',snapshot=self.args.job,physical_bytes=physical_bytes,tensors=len(self.items));self.progress('真实BF16快照已完成'+('并设为默认demo' if self.args.mode=='full' and not self.args.replay else '；可在任务窗口打开'));self.done=True

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',default='qwen3-06b-wikitext2-1024-bf16');p.add_argument('--tokens',type=int,default=1024);p.add_argument('--mode',choices=['full','checkpoint'],default='full');p.add_argument('--layer',type=int,default=-1);p.add_argument('--replay',default='')
    a=p.parse_args()
    if not 1<=a.tokens<=2048 or not all(c.isalnum() or c in '-_' for c in a.job) or a.replay and not all(c.isalnum() or c in '-_' for c in a.replay):p.error('invalid job/tokens')
    worker=Capture(a)
    try:worker.run()
    except BaseException as exc:
        worker.done=True;worker.state.update(status='cancelled' if isinstance(exc,InterruptedError) else 'failed',message=str(exc),traceback=traceback.format_exc());atomic(worker.job/'state.json',worker.state);traceback.print_exc();sys.exit(1)
