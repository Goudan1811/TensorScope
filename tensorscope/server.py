from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import asyncio
import subprocess
import sys
import re
from threading import Lock
from dataclasses import asdict
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from .store import TensorStore, Tensor
from .synthetic import ensure_synthetic
from . import model_assets

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
STORE=TensorStore(DATA)
STARTED=time.time()
app=FastAPI(title='TensorScope',docs_url=None,redoc_url=None)
SERVER=None
LAST_HEARTBEAT=0.0
TILE_SLOTS=asyncio.Semaphore(2)
STAT_SLOTS=asyncio.Semaphore(1)
LAYOUT_LOCK=Lock()
SNAPSHOT_LOCK=Lock()
REAL_STORE=None
REAL_KEY=None
JOB_PROCESS=None

def snapshot_index():
    entries=[]
    for path in (DATA/'snapshots').glob('*/manifest.json'):
        try:
            item=json.loads(path.read_text(encoding='utf-8'))
            if item.get('complete'):entries.append(item['snapshot'])
        except (OSError,ValueError,KeyError):continue
    return entries

def default_snapshot():
    try:
        sid=json.loads((DATA/'cache/default-snapshot.json').read_text(encoding='utf-8'))['id']
        if re.fullmatch(r'[A-Za-z0-9_-]{1,100}',sid) and (DATA/'snapshots'/sid/'manifest.json').exists():return sid
    except (OSError,ValueError,KeyError):pass
    configured=json.loads((ROOT/'config/defaults.json').read_text(encoding='utf-8'))['default_demo']['snapshot']
    return configured if (DATA/'snapshots'/configured/'manifest.json').exists() else 'synthetic-v1'

def snapshot_manifest(sid):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',sid):raise ValueError('非法快照ID')
    try:manifest=json.loads((DATA/'snapshots'/sid/'manifest.json').read_text(encoding='utf-8'))
    except OSError:raise KeyError(sid)
    if not manifest.get('complete'):raise ValueError('采集尚未完成')
    return manifest

def selected_store(snapshot=''):
    global REAL_STORE,REAL_KEY
    sid=snapshot or default_snapshot()
    if sid=='synthetic-v1':return STORE
    path=DATA/'snapshots'/sid/'manifest.json'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',sid):raise ValueError('非法快照ID')
    key=(str(path),path.stat().st_mtime_ns) if path.exists() else None
    if key is None:raise KeyError(sid)
    with SNAPSHOT_LOCK:
        if REAL_KEY!=key:
            manifest=snapshot_manifest(sid)
            budget=STORE.limit+(REAL_STORE.limit if REAL_STORE else 0)
            if REAL_STORE:REAL_STORE.clear()
            REAL_STORE=TensorStore(DATA,cache_mib=max(1,budget//2//2**20));STORE.limit=budget-REAL_STORE.limit;STORE.clear()
            for item in manifest['tensors']:REAL_STORE.add(Tensor(**item))
            REAL_KEY=key
        return REAL_STORE

@app.get('/api/snapshots')
def snapshots():return {'default':default_snapshot(),'items':snapshot_index()}

@app.get('/api/input')
def input_record(snapshot:str=''):
    manifest=snapshot_manifest(snapshot or default_snapshot())
    path=(DATA/manifest['input_file']).resolve()
    if not path.is_relative_to(DATA.resolve()):raise ValueError('非法输入路径')
    return json.loads(path.read_text(encoding='utf-8'))

class CaptureRequest(BaseModel):
    mode:str='full'
    tokens:int=Field(default=1024,ge=16,le=2048)
    layer:int=Field(default=-1,ge=-1,le=27)
    replay:str=''

@app.get('/api/jobs')
def jobs():
    states=[]
    for path in (DATA/'cache/jobs').glob('*/state.json'):
        try:
            state=json.loads(path.read_text(encoding='utf-8'))
            if state.get('status')=='running' and state.get('pid'):
                try:alive=abs(psutil.Process(state['pid']).create_time()-state['process_created'])<1
                except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):alive=False
                if not alive:state.update(status='failed',message='采集进程已结束；原始完整快照保留，可重新采集')
            states.append(state)
        except (OSError,ValueError):pass
    return sorted(states,key=lambda x:x.get('started',0),reverse=True)[:10]

@app.post('/api/jobs')
def create_job(req:CaptureRequest):
    global JOB_PROCESS
    if req.mode not in ('full','checkpoint'):raise ValueError('采集模式应为full或checkpoint')
    if req.replay:
        source=snapshot_manifest(req.replay)
        if source['snapshot'].get('mode')=='preview':
            raise ValueError('预览只含Block 00。请先导入完整模型，再新建完整或检查点采集。')
        if req.layer<0 or req.mode!='checkpoint':raise ValueError('补算需要检查点模式及具体层')
    with SNAPSHOT_LOCK:
        if JOB_PROCESS and JOB_PROCESS.poll() is None:raise HTTPException(409,'已有采集任务正在运行')
        if any(j['status']=='running' and time.time()-j.get('started',0)<3600 for j in jobs()):raise HTTPException(409,'已有外部采集任务正在运行；请在任务窗口查看')
        python=ROOT/'.runtime/python/python.exe'
        if not python.exists():raise ValueError('采集环境缺失，请双击“安装采集环境”后重试')
        if not all((python.parent/'Lib/site-packages'/name).is_dir() for name in ('torch','transformers','pyarrow','huggingface_hub')):
            raise ValueError('请先在“模型导入”窗口点击“安装采集依赖”，安装完成后重试')
        sid='qwen3-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
        folder=DATA/'cache/jobs'/sid;folder.mkdir(parents=True)
        state={'id':sid,'status':'running','started':time.time(),'message':'正在启动独立采集进程','mode':req.mode}
        (folder/'state.json').write_text(json.dumps(state),encoding='utf-8')
        (ROOT/'logs').mkdir(exist_ok=True)
        with (ROOT/'logs'/(sid+'.log')).open('wb') as log:
            args=[str(python),str(ROOT/'scripts/capture_qwen.py'),'--job',sid,'--mode',req.mode,'--tokens',str(req.tokens),'--layer',str(req.layer)]
            if req.replay:args.extend(['--replay',req.replay])
            JOB_PROCESS=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            state.update(pid=JOB_PROCESS.pid,process_created=psutil.Process(JOB_PROCESS.pid).create_time())
            # Publish identity before heavy worker imports so a broken runtime cannot
            # leave an unresolvable "running" placeholder after process exit.
            current=json.loads((folder/'state.json').read_text(encoding='utf-8'))
            current.update(pid=state['pid'],process_created=state['process_created'])
            (folder/'state.json').write_text(json.dumps(current),encoding='utf-8')
        except psutil.NoSuchProcess:
            state.update(status='failed',message='采集进程启动失败，请修复采集环境并查看项目logs')
            (folder/'state.json').write_text(json.dumps(state),encoding='utf-8')
        return state


class ModelRequest(BaseModel):
    source:str=''


@app.get('/api/model')
def model_status():
    return {'ready':model_assets.ready(),'repo_id':model_assets.MODEL_ID,
            'revision':model_assets.MODEL_REV,'path':'data/models/Qwen3-0.6B',
            'capture_ready':(ROOT/'.runtime/python/Lib/site-packages/torch/__init__.py').exists()}


@app.post('/api/model/pick-folder')
def pick_model_folder():
    command="""Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
$picker = New-Object System.Windows.Forms.FolderBrowserDialog
$picker.Description = 'Select the Qwen3-0.6B Hugging Face model directory'
$picker.ShowNewFolderButton = $false
if ($picker.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($picker.SelectedPath) }
"""
    result=subprocess.run(['powershell.exe','-NoProfile','-STA','-Command',command],
                          capture_output=True,encoding='utf-8',timeout=180,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise ValueError('无法打开文件夹选择窗口；也可以粘贴模型文件夹路径')
    return {'path':result.stdout.strip()}


@app.post('/api/runtime/capture')
def install_capture_runtime():
    subprocess.Popen(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-WindowStyle','Hidden',
                      '-File',str(ROOT/'scripts/Setup-Capture.ps1')],cwd=ROOT,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return {'message':'已打开采集依赖安装窗口；安装结束后重新打开模型导入窗口'}


@app.post('/api/model/jobs')
def prepare_model(req:ModelRequest):
    global JOB_PROCESS
    if req.source and not Path(req.source).is_dir():raise ValueError('模型文件夹不存在')
    site=ROOT/'.runtime/python/Lib/site-packages'
    if not all((site/name).is_dir() for name in ('torch','transformers','pyarrow','huggingface_hub')):
        raise ValueError('请先点击“安装采集依赖”，安装完成后重新打开模型导入窗口')
    with SNAPSHOT_LOCK:
        if JOB_PROCESS and JOB_PROCESS.poll() is None:raise HTTPException(409,'已有模型或采集任务正在运行')
        if any(j['status']=='running' for j in jobs()):raise HTTPException(409,'已有任务正在运行')
        sid='model-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
        folder=DATA/'cache/jobs'/sid;folder.mkdir(parents=True)
        state={'id':sid,'kind':'model','status':'running','started':time.time(),'message':'启动模型准备进程'}
        (folder/'state.json').write_text(json.dumps(state),encoding='utf-8')
        (ROOT/'logs').mkdir(exist_ok=True)
        args=[str(ROOT/'.runtime/python/python.exe'),str(ROOT/'scripts/model_worker.py'),'--job',sid]
        if req.source:args.extend(['--source',req.source])
        with (ROOT/'logs'/(sid+'.log')).open('wb') as log:
            JOB_PROCESS=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log,
                                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        state.update(pid=JOB_PROCESS.pid,process_created=psutil.Process(JOB_PROCESS.pid).create_time())
        (folder/'state.json').write_text(json.dumps(state),encoding='utf-8')
        return state

@app.post('/api/jobs/{sid}/cancel')
def cancel_job(sid:str):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',sid):raise ValueError('非法任务ID')
    path=DATA/'cache/jobs'/sid
    if not path.exists():raise KeyError(sid)
    (path/'cancel').touch();return {'requested':True,'message':'当前算子或文件处理结束后取消'}


@app.middleware('http')
async def local_only(request:Request,call_next):
    host=request.headers.get('host','').split(':')[0]
    if host not in ('127.0.0.1','localhost','testserver'):
        return JSONResponse({'detail':'只允许本机访问'},status_code=403)
    origin=request.headers.get('origin')
    if request.method not in ('GET','HEAD','OPTIONS') and origin and origin!=f"http://{request.headers.get('host')}":
        return JSONResponse({'detail':'拒绝跨站修改请求'},status_code=403)
    return await call_next(request)


@app.exception_handler(ValueError)
async def invalid_value(request:Request,exc:ValueError):
    return JSONResponse({'detail':str(exc)},status_code=422)


@app.exception_handler(KeyError)
async def missing_tensor(request:Request,exc:KeyError):
    return JSONResponse({'detail':'张量未采集或不存在'},status_code=404)


@app.get('/api/health')
def health(): return {'app':'TensorScope','project_dir':str(ROOT)}


@app.post('/api/heartbeat')
def heartbeat():
    global LAST_HEARTBEAT
    LAST_HEARTBEAT=time.monotonic()
    return {'ok':True}



def initialize():
    DATA.mkdir(exist_ok=True)
    for name in ('snapshots','models','imports','cache'): (DATA/name).mkdir(exist_ok=True)
    # The shipped preview is real captured data; startup does not generate fixtures.
    saved=DATA/'cache'/'settings.json'
    if saved.exists():
        try: STORE.limit=Settings(**json.loads(saved.read_text(encoding='utf-8'))).cache_mib*2**20
        except (ValueError,TypeError): pass
    imports=DATA/'imports'/'catalog.json'
    if imports.exists():
        for item in json.loads(imports.read_text(encoding='utf-8')):
            try:
                if (DATA/item['path']).exists(): STORE.add(Tensor(**item))
            except (ValueError,TypeError): pass


@app.get('/api/session')
def session(snapshot:str=''):
    sid=snapshot or default_snapshot()
    if sid!='synthetic-v1':
        manifest=snapshot_manifest(sid);store=selected_store(sid)
        return {'version':'0.3.0','phase':2,**{k:manifest[k] for k in ('snapshot','structure')},'tensors':[asdict(t) for t in store.tensors.values()]+[asdict(t) for t in STORE.tensors.values() if t.scope=='import'],'validation':manifest['validation'],'physical_bytes':manifest['physical_bytes'],'default_demo':json.loads((ROOT/'config/defaults.json').read_text(encoding='utf-8'))['default_demo'],'available_scope':('真实BF16预览：第1层（Block 00），全部16个查询头及共享KV头；其他层可导入完整模型后采集。' if manifest['snapshot']['mode']=='preview' else '真实BF16预采集；浏览不会启动推理。'+('全部28层、全部16个查询头及共享KV头。' if manifest['snapshot']['mode']=='full' else '完整权重、各层输入检查点及已选层中间量。'))}
    return {'version':'0.1.0','phase':1,'snapshot':{'id':'synthetic-v1','label':'合成验证样例 · 1024 tokens','source':'synthetic','dtype':'float32','model_inference':False},
            'structure':{'model':'Qwen3-0.6B','blocks':28,'q_heads':16,'kv_heads':8,'head_dim':128},
            'default_demo':json.loads((ROOT/'config/defaults.json').read_text(encoding='utf-8'))['default_demo'],
            'tensors':[asdict(t) for t in STORE.tensors.values()],
            'available_scope':'Block 07 / Q head 05, shared KV head 02；其余头/层显示未采集。embedding仅合成子集。'}


@app.get('/api/tile/{id}')
async def tile(id:str,row:int=0,col:int=0,step:int=1,rows:int=256,cols:int=256,transpose:bool=False,reducer:str='mean',snapshot:str=''):
    store=STORE if id.startswith('import.') else selected_store(snapshot)
    async with TILE_SLOTS:
        data,shape,hit=await run_in_threadpool(store.tile,id,row,col,step,rows,cols,transpose,reducer)
    return Response(data,media_type='application/octet-stream',headers={'X-Tile-Rows':str(shape[0]),'X-Tile-Cols':str(shape[1]),'X-Cache-Hit':str(hit).lower(),'Cache-Control':'no-store'})


@app.get('/api/scalar/{id}')
def scalar(id:str,row:int=0,col:int=0,transpose:bool=False,snapshot:str=''): return (STORE if id.startswith('import.') else selected_store(snapshot)).scalar(id,row,col,transpose)

@app.get('/api/statistics/{id}')
async def statistics(id:str,request:Request,snapshot:str='',axis:str|None=None,index:int|None=None,transpose:bool=False):
    if axis not in (None,'row','column'):raise ValueError('统计轴应为row或column')
    store=STORE if id.startswith('import.') else selected_store(snapshot)
    source_axis=('column' if axis=='row' else 'row') if transpose and axis else axis
    async with STAT_SLOTS:
        if await request.is_disconnected():return Response(status_code=499)
        result=await run_in_threadpool(store.statistics.get,id,source_axis,index)
    return {**result,'axis':axis,'source_axis':source_axis,'index':index,'transpose':transpose}


@app.get('/api/export/{id}')
def export(id:str,row:int=0,col:int=0,rows:int=1,cols:int=1,transpose:bool=False,snapshot:str=''):
    return Response((STORE if id.startswith('import.') else selected_store(snapshot)).export(id,row,col,rows,cols,transpose),media_type='application/octet-stream',headers={'Content-Disposition':f'attachment; filename="{id}-slice.npy"'})


@app.get('/api/manifest')
def manifest(snapshot:str=''):
    if (snapshot or default_snapshot())!='synthetic-v1':return snapshot_manifest(snapshot or default_snapshot())
    return {'schema_version':1,'application_version':'0.1.0','snapshot':session()['snapshot'],'default_demo':session()['default_demo'],'tensors':[asdict(t) for t in STORE.tensors.values()]}


@app.get('/api/status')
def status():
    stores=[STORE]+([REAL_STORE] if REAL_STORE else [])
    return {'rss_mib':round(psutil.Process().memory_info().rss/2**20,1),'cache_mib':round(sum(s.cache_bytes for s in stores)/2**20,2),'cache_limit_mib':sum(s.limit for s in stores)//2**20,'cache_hits':sum(s.hits for s in stores),'cache_misses':sum(s.misses for s in stores),'free_gib':round(shutil.disk_usage(DATA).free/2**30,1),'uptime_s':int(time.time()-STARTED),'tensor_count':len((REAL_STORE or STORE).tensors),'inference_loaded':False,'jobs':jobs()[:1]}


class Settings(BaseModel):
    cache_mib:int=Field(ge=16,le=512)


class PanelLayout(BaseModel):
    nav_width:int=Field(default=260,ge=180,le=600)
    inspector_width:int=Field(default=296,ge=220,le=600)


@app.get('/api/layout')
def read_layout():
    try:
        with LAYOUT_LOCK:
            raw=json.loads((DATA/'cache'/'ui-layout.json').read_text(encoding='utf-8'))
        return PanelLayout(**raw).model_dump()
    except (OSError,ValueError,TypeError):
        return PanelLayout().model_dump()


@app.post('/api/layout')
def write_layout(s:PanelLayout):
    path=DATA/'cache'/'ui-layout.json'
    with LAYOUT_LOCK:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(s.model_dump_json(),encoding='utf-8')
        tmp.replace(path)
    return s.model_dump()


@app.post('/api/settings')
def settings(s:Settings):
    stores=[STORE]+([REAL_STORE] if REAL_STORE else [])
    for store in stores:
        with store.lock:
            store.limit=s.cache_mib*2**20//len(stores);store._trim()
    (DATA/'cache'/'settings.json').write_text(s.model_dump_json(),encoding='utf-8')
    return status()


@app.post('/api/cache/clear')
def clear():
    STORE.clear()
    if REAL_STORE:REAL_STORE.clear()
    return status()


@app.post('/api/import')
async def import_array(request:Request,name:str='tensor.npy',encoding:str='native'):
    if encoding not in ('native','bfloat16'): raise ValueError('不支持的dtype编码')
    length=int(request.headers.get('content-length','0'))
    if length>8*2**30: raise ValueError('首版单文件导入上限8GiB')
    if length and length+256*2**20>shutil.disk_usage(DATA).free: raise ValueError('磁盘空间不足')
    id='import.'+uuid.uuid4().hex[:12]
    path=DATA/'imports'/(id+'.npy')
    tmp=path.with_suffix('.tmp')
    size=0
    try:
        with tmp.open('wb') as f:
            async for chunk in request.stream():
                size+=len(chunk)
                if size>8*2**30: raise ValueError('文件过大')
                await run_in_threadpool(f.write,chunk)
        def verify():
            try:
                a=np.load(tmp,mmap_mode='r',allow_pickle=False)
            except (OSError,EOFError,ValueError) as exc:
                raise ValueError('不是有效的无pickle数值NPY文件') from exc
            if not isinstance(a,np.memmap):
                if hasattr(a,'close'): a.close()
                raise ValueError('只支持NPY数组，不支持NPZ压缩包')
            try:
                if a.ndim not in (1,2) or a.dtype.kind not in 'fiub': raise ValueError('请选择数值型1D/2D的npy文件')
                if encoding=='bfloat16' and a.dtype!=np.uint16: raise ValueError('BF16原始位型需要uint16 npy')
                shape=list(a.shape); dtype='bfloat16' if encoding=='bfloat16' else str(a.dtype)
                s0=max(1,a.shape[0]//128)
                sample=np.asarray(a[::s0] if a.ndim==1 else a[::s0,::max(1,a.shape[1]//128)])
                sample=STORE.decoded(sample,dtype); valid=sample[np.isfinite(sample)]
                stats={'min':float(valid.min()) if valid.size else 0.,'max':float(valid.max()) if valid.size else 1.,'method':'sampled'}
                return shape,dtype,stats
            finally:
                # Tracebacks retain locals; explicitly close before Windows cleanup/rename.
                a._mmap.close()
        shape,dtype,stats=await run_in_threadpool(verify)
        t=Tensor(id,Path(name.replace('\\','/')).name,str(path.relative_to(DATA)),shape,dtype,['Row','Column'] if len(shape)==2 else ['Index'],scope='import',stats=stats,origin='用户导入原始npy')
        # Validate metadata before moving a possibly invalid input into the persistent catalog.
        STORE.add(t)
        tmp.replace(path)
        catalog=DATA/'imports'/'catalog.json'
        catalog.write_text(json.dumps([asdict(t) for t in STORE.tensors.values() if t.scope=='import'],ensure_ascii=False,indent=2),encoding='utf-8')
        return asdict(t)
    except Exception:
        if tmp.exists(): tmp.unlink()
        STORE.tensors.pop(id,None)
        raise


@app.post('/api/shutdown')
def shutdown():
    if SERVER is not None: SERVER.should_exit=True
    return {'closing':True}


WEB=ROOT/'web'
if WEB.exists():
    app.mount('/assets',StaticFiles(directory=WEB/'assets'),name='assets')

@app.get('/')
def index():
    if not (WEB/'index.html').exists(): raise HTTPException(503,'前端尚未构建，请使用项目开发构建流程')
    return FileResponse(WEB/'index.html')
