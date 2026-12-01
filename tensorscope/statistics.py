"""Exact streamed statistics; cached by source file and logical tensor view."""
from collections import OrderedDict
from pathlib import Path
from threading import RLock
import hashlib,json,math
import numpy as np

class Statistics:
    def __init__(self,store):
        self.store=store;self.memory=OrderedDict();self.lock=RLock();self.scan_lock=RLock()
    def key(self,id,axis,index):
        t=self.store.tensors[id];p=self.store.root/t.path;s=p.stat()
        signature=[3,str(p),s.st_size,s.st_mtime_ns,t.shape,t.dtype,t.storage_shape,t.row_offset,t.col_offset,t.causal,t.kind,axis,index]
        return hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    def blocks(self,id,axis,index):
        t=self.store.tensors[id];a=self.store.array(id);h,w=a.shape
        # <=131072 native values / block, including highly strided columns.
        if axis=='row':bounds=(index,index+1,0,w)
        elif axis=='column':bounds=(0,h,index,index+1)
        else:bounds=(0,h,0,w)
        r0,r1,c0,c1=bounds
        try:
            for c in range(c0,c1,131072):
                end=min(c1,c+131072);nr=max(1,131072//(end-c))
                for r in range(r0,r1,nr):
                    stop=min(r1,r+nr);raw=self.store.read_raw(a,r,stop,c,end)
                    if t.dtype=='bfloat16':values=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                    else:values=raw.astype(np.float64)
                    masked=0
                    if t.causal:
                        mask=np.arange(c+t.col_offset,end+t.col_offset)[None,:]>np.arange(r+t.row_offset,stop+t.row_offset)[:,None]
                        masked=int(mask.sum());values=values[~mask]
                    yield values.reshape(-1),masked,raw.size
        finally:a._mmap.close()
    def get(self,id,axis=None,index=None):
        if axis not in (None,'row','column'):raise ValueError('统计轴应为row或column')
        t=self.store.tensors[id];shape=t.shape if len(t.shape)==2 else [1,t.shape[0]]
        if axis is not None and (index is None or index<0 or index>=shape[0 if axis=='row' else 1]):raise ValueError('统计轴坐标越界')
        key=self.key(id,axis,index);folder=self.store.root/'cache/statistics';path=folder/(key+'.json')
        with self.lock:
            if key in self.memory:
                result=self.memory.pop(key);self.memory[key]=result;return result
        with self.scan_lock:
            try:
                if axis is not None:raise FileNotFoundError()
                result=json.loads(path.read_text(encoding='utf-8'))
            except (OSError,ValueError):
                result=self.compute(id,axis,index)
                if axis is None:
                    folder.mkdir(parents=True,exist_ok=True)
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False),encoding='utf-8');tmp.replace(path)
            with self.lock:
                self.memory[key]=result
                while len(self.memory)>256:self.memory.popitem(last=False)
            return result
    def compute(self,id,axis,index):
        count=total=masked=nonfinite=0;mean=m2=0.;minimum=math.inf;maximum=-math.inf
        # BF16 has only 65536 bit patterns: exact frequency counts fit in 512KiB,
        # allowing both histograms to be built without a second file scan/sort.
        codes=np.zeros(65536,dtype=np.int64) if axis is None and self.store.tensors[id].dtype=='bfloat16' else None
        for x,m,size in self.blocks(id,axis,index):
            total+=size;masked+=m;finite=np.isfinite(x);nonfinite+=int((~finite).sum());x=x[finite];n=x.size
            if not n:continue
            if codes is not None:codes+=np.bincount((x.astype(np.float32).view(np.uint32)>>16).astype(np.int64),minlength=65536)
            minimum=min(minimum,float(x.min()));maximum=max(maximum,float(x.max()))
            avg=float(x.mean());delta=avg-mean;new=count+n
            m2+=float(np.square(x-avg).sum())+delta*delta*count*n/new;mean+=delta*n/new;count=new
        variance=m2/count if count else None
        result={'method':'full_exact','count':count,'total':total,'masked_count':masked,'nonfinite_count':nonfinite,'min':minimum if count else None,'max':maximum if count else None,'mean':mean if count and math.isfinite(mean) else None,'variance':variance if variance is not None and math.isfinite(variance) else None,'variance_ddof':0,'axis':axis,'index':index,'mask_policy':'exclude causal upper triangle; exclude NaN/Inf; float64 moments'}
        if axis is not None:return result
        limit=max(abs(minimum),abs(maximum)) if count else 0.;bound=limit or 1.
        lo=-bound if self.store.tensors[id].kind=='weight' or minimum<0 or not count or not limit else 0.;hi=bound;tau=bound/1000
        result.update(absmax=limit,color_min=lo,color_max=hi,linthresh=tau)
        transform=lambda v:np.sign(v)*np.log1p(np.abs(v)/tau)
        inverse=lambda v:np.sign(v)*np.expm1(np.abs(v))*tau
        # Same transform and numeric endpoints as the frontend; two full passes,
        # no retained sample or full decoded matrix.
        edges={'linear':np.linspace(lo,hi,65),'log':inverse(np.linspace(transform(lo),transform(hi),65))}
        for bins in edges.values():bins[0]=lo;bins[-1]=hi
        counts={mode:np.zeros(64,dtype=np.int64) for mode in edges}
        if codes is not None:
            active=np.flatnonzero(codes);x=(active.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
            for mode in edges:counts[mode]=np.histogram(x,bins=edges[mode],weights=codes[active])[0]
        else:
            for x,_,_ in self.blocks(id,axis,index):
                x=x[np.isfinite(x)]
                for mode in edges:counts[mode]+=np.histogram(x,bins=edges[mode])[0]
        result['histograms']={mode:{'edges':edges[mode].tolist(),'counts':counts[mode].tolist()} for mode in edges}
        return result
