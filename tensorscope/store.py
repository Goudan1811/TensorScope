"""Bounded raw tensor slicing and exact finite-value LOD pooling."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from threading import RLock
import io
import math
import numpy as np
from .statistics import Statistics


@dataclass
class Tensor:
    id: str
    name: str
    path: str
    shape: list[int]
    dtype: str
    axes: list[str]
    scope: str = ""
    kind: str = "activation"
    causal: bool = False
    stats: dict | None = None
    origin: str = "合成验证数据 · 非模型推理结果"
    storage_shape: list[int] | None = None
    row_offset: int = 0
    col_offset: int = 0
    inputs: dict | None = None


class TensorStore:
    def __init__(self, root: Path, cache_mib: int = 256):
        self.root = root.resolve()
        self.tensors: dict[str, Tensor] = {}
        self.lock = RLock()
        self.cache: OrderedDict[tuple, tuple[bytes, tuple[int, int]]] = OrderedDict()
        self.limit = cache_mib * 2**20
        self.cache_bytes = self.hits = self.misses = 0
        self.read_budget = 8 * 2**20
        self.statistics=Statistics(self)

    def add(self, t: Tensor):
        if len(t.shape) not in (1, 2) or any(x < 1 or x > 1_000_000 for x in t.shape):
            raise ValueError("仅支持长度不超过100万的1D/2D张量轴")
        path = (self.root / t.path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("文件必须位于项目数据目录内")
        if t.storage_shape is not None:
            if len(t.storage_shape)!=2 or len(t.shape)!=2 or min(t.row_offset,t.col_offset)<0 or t.row_offset+t.shape[0]>t.storage_shape[0] or t.col_offset+t.shape[1]>t.storage_shape[1]:
                raise ValueError('张量视图范围越界')
        self.tensors[t.id] = t

    def meta(self, id: str):
        return asdict(self.tensors[id])

    def array(self, id: str, transpose: bool = False):
        t = self.tensors[id]
        a = np.load(self.root / t.path, mmap_mode="r", allow_pickle=False)
        expected = np.dtype("uint16" if t.dtype == "bfloat16" else t.dtype)
        if list(a.shape) != (t.storage_shape or t.shape) or a.dtype != expected:
            raise ValueError("文件shape/dtype与manifest不一致")
        if t.storage_shape:
            # Keep explicit file geometry for bounded buffered reads of sliced views.
            offset=a.offset+t.row_offset*a.strides[0]+t.col_offset*a.strides[1]
            a=a[t.row_offset:t.row_offset+t.shape[0],t.col_offset:t.col_offset+t.shape[1]]
            a._source_offset=offset
        if a.ndim == 1:
            a = a.reshape(1, -1)
        return a.T if transpose else a

    def decoded(self, block, dtype):
        if dtype == "bfloat16":
            return (np.asarray(block, dtype=np.uint32) << 16).view(np.float32)
        return np.asarray(block, dtype=np.float32)

    def _read_block(self,a,y0,y1,c0,c1,dtype):
        if a.nbytes<=64*2**20:
            return self.decoded(a[y0:y1,c0:c1],dtype)
        return self.decoded(self.read_raw(a,y0,y1,c0,c1),dtype)

    def read_raw(self,a,y0,y1,c0,c1):
        # Large scans use bounded buffered reads: walking a full-file mmap can
        # grow Windows RSS by the entire scanned file even with small NumPy temporaries.
        # Mapping is still used for metadata and small direct slices/scalar access.
        source_dtype=a.dtype
        with open(a.filename,'rb') as f:
            offset=getattr(a,'_source_offset',a.offset)
            if c0==0 and c1==a.shape[1] and a.strides[0]==a.shape[1]*source_dtype.itemsize:
                f.seek(offset+y0*a.strides[0])
                raw=np.fromfile(f,dtype=source_dtype,count=(y1-y0)*a.shape[1]).reshape(y1-y0,a.shape[1])
            elif a.strides[1]==source_dtype.itemsize:
                raw=np.empty((y1-y0,c1-c0),dtype=source_dtype)
                for i,r in enumerate(range(y0,y1)):
                    f.seek(offset+r*a.strides[0]+c0*a.strides[1])
                    raw[i]=np.fromfile(f,dtype=source_dtype,count=c1-c0)
            else:
                raw=np.empty((y1-y0,c1-c0),dtype=source_dtype)
                for j,c in enumerate(range(c0,c1)):
                    f.seek(offset+y0*a.strides[0]+c*a.strides[1])
                    raw[:,j]=np.fromfile(f,dtype=source_dtype,count=y1-y0)
        return raw

    def scalar(self, id: str, row: int, col: int, transpose: bool = False):
        a = self.array(id, transpose)
        if not (0 <= row < a.shape[0] and 0 <= col < a.shape[1]):
            raise ValueError("坐标超出张量范围")
        raw = a[row, col]
        t = self.tensors[id]
        value = self.decoded(np.array([raw]), t.dtype)[0] if t.dtype == "bfloat16" else raw
        # Integer exactness is preserved here, independently of float32 rendering.
        if isinstance(value,np.bool_):
            exact='true' if value else 'false'
        elif np.issubdtype(type(value), np.integer):
            exact = str(int(value))
        elif np.isfinite(value):
            exact = np.format_float_positional(value, unique=True, trim="-")
        else:
            exact = str(value)
        source_row, source_col = (col, row) if transpose else (row, col)
        return {"row":row,"col":col,"value":exact,"dtype":t.dtype,
                "bits":a[row:row+1,col:col+1].tobytes().hex(),"masked":t.causal and source_col > source_row,
                "origin":t.origin}

    def tile(self, id: str, row: int, col: int, step: int = 1,
             rows: int = 256, cols: int = 256, transpose: bool = False, reducer: str = "mean"):
        if step < 1 or step > 2**20 or step & (step - 1):
            raise ValueError("LOD step必须为2的幂")
        if not (1 <= rows <= 256 and 1 <= cols <= 256) or row < 0 or col < 0:
            raise ValueError("每个图块最多256×256")
        if reducer not in ('mean','maxabs'):
            raise ValueError('未知聚合方式')
        key=(id,row,col,step,rows,cols,transpose,reducer)
        with self.lock:
            if key in self.cache:
                self.hits+=1
                data,shape=self.cache.pop(key); self.cache[key]=(data,shape)
                return data,shape,True
            self.misses+=1
        if transpose:
            # Pool in native storage order, then transpose the bounded output.
            # This avoids scanning a large source file through a strided transpose.
            raw,base_shape,_=self.tile(id,col,row,step,cols,rows,False,reducer)
            result=np.frombuffer(raw,dtype='<f4').reshape(base_shape).T.copy()
            data=result.tobytes();shape=result.shape
            with self.lock:
                old=self.cache.pop(key,None)
                if old:self.cache_bytes-=len(old[0])
                self.cache[key]=(data,shape);self.cache_bytes+=len(data);self._trim()
            return data,shape,False
        if reducer not in ("mean", "maxabs"):
            raise ValueError("未知聚合方式")
        key = (id,row,col,step,rows,cols,transpose,reducer)
        with self.lock:
            if key in self.cache:
                self.hits += 1
                item = self.cache.pop(key)
                self.cache[key] = item
                return *item, True
            self.misses += 1
        a = self.array(id, transpose)
        if row >= a.shape[0] or col >= a.shape[1]:
            raise ValueError("图块坐标超出范围")
        nr = min(rows, math.ceil((a.shape[0]-row)/step))
        nc = min(cols, math.ceil((a.shape[1]-col)/step))
        end_col = min(a.shape[1], col+nc*step)
        width = end_col-col
        if step == 1:
            data = np.asarray(self.decoded(a[row:row+nr,col:col+nc],self.tensors[id].dtype),dtype='<f4').tobytes()
            with self.lock:
                old=self.cache.pop(key,None)
                if old: self.cache_bytes-=len(old[0])
                self.cache[key]=(data,(nr,nc)); self.cache_bytes+=len(data); self._trim()
            return data,(nr,nc),False
        out = np.full((nr,nc),np.nan,dtype="<f4")
        # For each LOD row: bounded scan, never materialize the requested source rectangle.
        batch_rows = max(1, self.read_budget // max(width*max(4,a.dtype.itemsize),1))
        for i in range(nr):
            y0, y1 = row+i*step, min(row+(i+1)*step,a.shape[0])
            sums = np.zeros(nc,dtype=np.float64)
            counts = np.zeros(nc,dtype=np.int64)
            best = np.zeros(nc,dtype=np.float32)
            for y in range(y0,y1,batch_rows):
                block = self._read_block(a,y,min(y+batch_rows,y1),col,end_col,self.tensors[id].dtype)
                valid=np.isfinite(block)
                starts=np.arange(0,width,step)
                batch_counts=np.add.reduceat(valid.sum(axis=0),starts)
                if reducer == 'mean':
                    sums+=np.add.reduceat(np.sum(block,axis=0,where=valid,dtype=np.float64),starts)
                else:
                    hi=np.maximum.reduceat(np.max(block,axis=0,where=valid,initial=-np.inf),starts)
                    lo=np.minimum.reduceat(np.min(block,axis=0,where=valid,initial=np.inf),starts)
                    candidate=np.where(np.abs(hi)>=np.abs(lo),hi,lo)
                    take=(batch_counts>0)&((counts==0)|(np.abs(candidate)>np.abs(best)))
                    best[take]=candidate[take]
                counts+=batch_counts
            ok = counts > 0
            out[i,ok] = sums[ok]/counts[ok] if reducer == "mean" else best[ok]
        data = out.tobytes()
        with self.lock:
            key=(id,row,col,step,rows,cols,transpose,reducer)
            old=self.cache.pop(key,None)
            if old: self.cache_bytes-=len(old[0])
            self.cache[key] = (data,(nr,nc))
            self.cache_bytes += len(data)
            self._trim()
        return data,(nr,nc),False

    def _trim(self):
        while self.cache and self.cache_bytes > self.limit:
            _, item = self.cache.popitem(last=False)
            self.cache_bytes -= len(item[0])

    def clear(self):
        with self.lock:
            self.cache.clear()
            self.cache_bytes = 0

    def export(self,id,row,col,rows,cols,transpose=False):
        if rows < 1 or cols < 1 or rows*cols > 1_048_576:
            raise ValueError("单次导出最多1048576元素，请缩小范围")
        a = self.array(id,transpose)
        if row < 0 or col < 0 or row+rows>a.shape[0] or col+cols>a.shape[1]:
            raise ValueError("导出范围越界")
        out=io.BytesIO()
        # Preserve source dtype, including BF16 uint16 bit patterns. JSON manifest accompanies UI.
        np.save(out,np.array(a[row:row+rows,col:col+cols],copy=True),allow_pickle=False)
        return out.getvalue()
