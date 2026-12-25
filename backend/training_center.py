"""Local training queue, artifact registry and reversible deployment pointer."""
from pathlib import Path
from uuid import uuid4
import json, subprocess, sys, time
import psutil
from filelock import FileLock
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from typing import Literal
from backend.reconstruction import MODEL, ROOT, comparison_thresholds, model_digest

HOME=ROOT/'models'
POINTER=HOME/'active.json'
router=APIRouter(prefix='/api/trainer')
PY=ROOT/'.venv/Scripts/python.exe'
processes={}


class Options(BaseModel):
    dataset:str='seams5000'
    epochs:int=Field(30,ge=1,le=500)
    batch:int=Field(1024,ge=2,le=4096)
    lr:float=Field(.001,gt=0,le=1)
    patience:int=Field(7,ge=1,le=500)
    seed:int=Field(42,ge=0,le=4294967295)
    amp:bool=True
    device:Literal['cpu','cuda','auto']='auto'


def read(path,default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def atomic(path,obj):
    tmp=path.with_name(path.name+uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.02)


def datasets():
    root=ROOT/'dataset'
    if not root.is_dir():return []
    return sorted(p.name for p in root.iterdir() if (p/'val_samples.json').is_file()
                  and all(any((p/'samples'/s).glob('*.npz')) for s in ['train','val']))


def gpu():
    try:
        line=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu',
            '--format=csv,noheader,nounits'],timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
            stderr=subprocess.DEVNULL,text=True).splitlines()[0]
        name,*fields=line.split(', ')
        return dict(name=name,**dict(zip(('used','total','util','temperature'),[float(s) if s.replace('.','',1).isdigit() else None for s in fields])))
    except (OSError,subprocess.SubprocessError,IndexError):return None


def paths():
    return {p.name:p for p in HOME.glob('*') if p.is_dir() and not p.is_symlink()
            and ((p/'config.json').exists() or (p/'training.json').exists())}


def path_for(key):
    if key=='original':return MODEL
    folder=paths().get(key)
    if not folder:raise HTTPException(404,'模型不存在')
    return folder/'deployment.pt'


def eligible(key):
    path=path_for(key)
    if not path.is_file():return False
    try:
        comparison_thresholds(path)
        if key=='original':return True
        verified=read(path.parent/'verified.json',{})
        if verified.get('digest')==model_digest(path):return True
        # Original CLI run with a recorded independent evaluation.
        return key=='seams5000' and bool(read(path.parent/'test.json',{}).get('new',{}).get('all',{}).get('queries'))
    except (ValueError,OSError,KeyError):return False


def active_model():
    key=read(POINTER,{}).get('active','original')
    if not eligible(key):raise HTTPException(409,'当前模型未通过校验')
    return path_for(key)


def live():
    job=read(HOME/'worker.json',{})
    if not job:return None
    pid=job['pid']
    if pid in processes and processes[pid].poll() is not None:
        processes.pop(pid,None)
        return None
    try:
        if abs(psutil.Process(pid).create_time()-job['birth'])<.1:return job
    except psutil.Error:pass
    return None


def info(folder,job):
    key=folder.name
    cfg=read(folder/'config.json',{})
    state=read(folder/'status.json',{})
    if not cfg:
        hist=read(folder/'training.json',{})
        cfg=dict(epochs=hist.get('epochs'),batch=hist.get('batch_size'),dataset='seams5000',
                 **{k:hist.get(k) for k in ('seed','amp','lr','device','patience')})
        state=dict(rounds=[{k:v for k,v in r.items() if k!='pr'} for r in hist.get('rounds',[])],
                   state=state.get('state','done'),logs=state.get('logs',[]),progress=1,best=hist.get('best_epoch'),device=cfg['device'])
    running=bool(job and job['key']==key)
    if running and job['action']=='calibrate':state['state']='calibrating'
    elif not running and state.get('state') in ('queued','running','loading','paused','calibrating'):
        state['state']='interrupted'
    return dict(**state,key=key,config=cfg,live=running,ready=eligible(key),
                checkpoint=(folder/'checkpoint.pt').exists() and not (folder/'training.json').exists(),
                weights=(folder/'best.pt').exists(),finished=(folder/'training.json').exists())


@router.get('')
def overview():
    job=live()
    current=read(POINTER,dict(active='original',history=[]))
    items=[info(p,job) for p in sorted(paths().values(),key=lambda p:p.stat().st_mtime,reverse=True)]
    reference=read(HOME/'seams5000'/'test.json',{}).get('baseline',{}).get('all')
    return dict(tasks=items,datasets=datasets(),gpu=gpu(),busy=bool(job),baseline=reference,**current)


def spawn(folder,action):
    if live():raise HTTPException(409,'已有训练或校准任务正在运行')
    if action!='calibrate':
        atomic(folder/'control','run')
        previous=read(folder/'status.json',{}) if action=='restore' else {}
        atomic(folder/'status.json',dict(state='queued',logs=previous.get('logs',[]),rounds=previous.get('rounds',[])))
    with (folder/'process.log').open('ab') as log:
        proc=subprocess.Popen([str(PY) if PY.exists() else sys.executable,'-X','utf8','-u','-m','training.worker',folder.name,action],
            cwd=ROOT,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    processes[proc.pid]=proc
    atomic(HOME/'worker.json',dict(pid=proc.pid,birth=psutil.Process(proc.pid).create_time(),key=folder.name,action=action))
    return dict(key=folder.name)


@router.post('/start')
def start(options:Options):
    HOME.mkdir(exist_ok=True)
    with FileLock(str(HOME/'.trainer.lock')):
        if options.dataset not in datasets():raise HTTPException(422,'缺少训练集或验证集')
        if live():raise HTTPException(409,'请先结束当前训练或校准')
        folder=HOME/(time.strftime('cnn-%Y%m%d-%H%M%S-')+uuid4().hex[:5])
        folder.mkdir()
        atomic(folder/'config.json',options.model_dump())
        return spawn(folder,'train')


@router.post('/deploy/{key}')
def deploy(key:str):
    with FileLock(str(HOME/'.trainer.lock')):
        config=read(POINTER,dict(active='original',history=[]))
        if key=='rollback':
            if not config['history']:raise HTTPException(409,'没有可回滚版本')
            key=config['history'].pop()
        elif key!=config['active']:config['history'].append(config['active'])
        if not eligible(key):raise HTTPException(409,'模型必须先完成校准和验证')
        config['active']=key
        atomic(POINTER,config)
        return config


@router.get('/download/{key}')
def download(key:str):
    path=path_for(key)
    if not eligible(key):path=path.parent/'best.pt'
    if not path.exists():raise HTTPException(404,'暂无权重')
    return FileResponse(path,filename=key+'-'+path.name)


@router.post('/task/{key}/{action}')
def control(key:str,action:Literal['pause','resume','stop','restore','calibrate']):
    with FileLock(str(HOME/'.trainer.lock')):
        folder=paths().get(key)
        if not folder:raise HTTPException(404)
        job=live()
        task=info(folder,job)
        if action=='calibrate' and task['finished'] and task['weights'] and not task['ready']:
            if not (folder/'config.json').exists():
                if not (folder/'deployment.pt').exists():raise HTTPException(409,'旧模型缺少部署文件')
            return spawn(folder,action)
        if action=='restore' and task['checkpoint']:return spawn(folder,action)
        if not task['live'] or job['action']=='calibrate' or action not in ('pause','resume','stop'):
            raise HTTPException(409,'任务状态已改变')
        if read(folder/'control')=='stop':raise HTTPException(409,'正在停止')
        atomic(folder/'control','run' if action=='resume' else action)
        return dict(key=key)
