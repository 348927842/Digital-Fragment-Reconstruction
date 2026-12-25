"""Local Web API. Inference jobs use the shared CPU reconstruction service."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone
from threading import BoundedSemaphore, Lock
from uuid import UUID, uuid4
from typing import Literal
import hashlib
import json
import logging
import os
import shutil
from time import sleep
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.fragmentation import write_json
from backend.photo_library import gallery, save_set
from backend.reconstruction import EXAMPLE, ROOT, METHODS, evaluate_case, label, raster, run
from backend.validation import decode_png
from backend.paired import paired_cuts
from backend.selection import QUALITY_VERSION

JOBS = ROOT / 'user_data/jobs'
UPLOADS = ROOT / 'user_data/uploads'
DIST = ROOT / 'web/dist'
TRAYS = ROOT / 'user_data/.slice_sessions'
if os.getenv('CV_GPU_WORKBENCH') == '1':
    TRAYS = TRAYS / 'gpu-8080'
tray_root = None
log = logging.getLogger(__name__)
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='reconstruction')
slots = BoundedSemaphore(4)
cleanup_lock = Lock()
TERMINAL = {"succeeded", "failed"}


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save_job(folder, **data):
    with cleanup_lock:
        record = folder / 'status.json'
        if record.exists():
            data.setdefault('created_at', created_at(folder, load(record)))
        else:
            data.setdefault('created_at', datetime.now(timezone.utc).isoformat())
        tmp = folder / 'status.tmp'
        write_json(tmp, data)
        for delay in (.01, .03, .06):
            try:
                tmp.replace(record)
                return
            except PermissionError:
                sleep(delay)
        tmp.replace(record)


@asynccontextmanager
async def lifespan(_app):
    for file in JOBS.glob('*/status.json'):
        state = load(file)
        if state['status'] in ('queued', 'running'):
            save_job(file.parent, id=state['id'], status='failed', error='服务已重启，请重新提交。')
    global tray_root
    TRAYS.mkdir(parents=True, exist_ok=True)
    base = TRAYS.resolve()
    for stale in TRAYS.glob('session-*'):
        if stale.is_dir() and not stale.is_symlink() and stale.resolve().parent == base:
            shutil.rmtree(stale)
    with TemporaryDirectory(prefix='session-', dir=base) as directory:
        tray_root = Path(directory)
        try:
            yield
        finally:
            tray_root = None


app = FastAPI(title='数字碎片考古', lifespan=lifespan)


def catalog():
    example = sorted(EXAMPLE.glob('*.png'))
    sets = {'example': (EXAMPLE, None, example, dict(name='双图缺片示例', count=len(example)))}
    for key,name in [('grid','对照 · 3×3 规则切片'),('irregular','对照 · 9 片不规则切片')]:
        folder=ROOT/'assets/comparison'/key/'input'
        if folder.is_dir():
            sets[key]=(folder,None,sorted(folder.glob('*.png')),dict(name=name))
    libraries = [('', gallery())]
    if tray_root is not None:
        libraries.append(('tray~', gallery(tray_root)))
    for prefix, entries in libraries:
        for key, (folder, meta) in entries.items():
            sets[prefix + key] = (folder, folder / meta['original'],
                                  [folder/'fragments'/name for name in meta['files']], meta)
    return sets


def describe(key, item, detailed=False):
    _, original, pieces, meta = item
    base = f'/api/library/{key}'
    data = dict(id=key,name=meta['name'],count=len(pieces),
                preview=f'{base}/photo' if original else f'{base}/fragments/0')
    for k in ('width','height'):
        if k in meta:data[k]=meta[k]
    if detailed:
        data['fragments']=[dict(id=f'{key}:{i}',name=p.name,source=meta['name'],digest=hashlib.sha256(p.read_bytes()).hexdigest(),
                                url=f'{base}/fragments/{i}') for i,p in enumerate(pieces)]
    return data


@app.get('/api/library')
def list_sets():
    return [describe(key,item) for key,item in catalog().items() if not key.startswith("tray~")]


def item_for(key):
    item = catalog().get(key)
    if item is None:raise HTTPException(404,'切片集合不存在。')
    return item


@app.get('/api/library/{key}')
def get_set(key: str):
    return describe(key,item_for(key),True)


@app.get('/api/library/{key}/photo')
def get_photo(key: str):
    path=item_for(key)[1]
    if path is None:raise HTTPException(404)
    return FileResponse(path)


@app.get('/api/library/{key}/fragments/{index}')
def get_fragment(key: str,index: int):
    items=item_for(key)[2]
    if not 0<=index<len(items):raise HTTPException(404)
    return FileResponse(items[index],media_type='image/png')


def bounded(file,limit):
    content=file.file.read(limit+1)
    if not content:raise HTTPException(422,'上传文件为空。')
    if len(content)>limit:raise HTTPException(413,'上传文件超过大小限制。')
    return content


@app.post('/api/library',status_code=201)
def slice_photo(photo: UploadFile=File(...), count: int=Form(...),
                grid: int | None=Form(None), shuffle: bool=Form(False),
                rotate: bool=Form(True)):
    try:
        key=save_set(photo.filename or '',bounded(photo,20*1024*1024),count,
                     grid=grid,shuffle=shuffle,rotate=rotate)
        return describe(key,item_for(key),True)
    except (ValueError,RuntimeError,cv2.error) as error:
        raise HTTPException(422,str(error)) from error


@app.get('/api/trays')
def list_trays():
    return [describe(key, item) for key, item in catalog().items() if key.startswith('tray~')]


@app.post('/api/trays', status_code=201)
def slice_temporary(photo: UploadFile=File(...), count: int=Form(...),
                    grid: int | None=Form(None), shuffle: bool=Form(True),
                    rotate: bool=Form(True)):
    if tray_root is None:
        raise HTTPException(503, '临时切片服务未启动。')
    try:
        key = 'tray~' + save_set(photo.filename or '', bounded(photo, 20*1024*1024),
                                count, tray_root, grid=grid, shuffle=shuffle, rotate=rotate)
        return describe(key, item_for(key), True)
    except (ValueError, RuntimeError, cv2.error) as error:
        raise HTTPException(422, str(error)) from error


def normalize_fragment(content):
    """Store JPEG rectangles and transparent PNGs in the same BGRA format."""
    try:
        jpeg = content.startswith(b'\xff\xd8\xff')
        if jpeg:
            from backend.photo_library import decode_photo
            image = decode_photo(content)
        elif content.startswith(b'\x89PNG'):
            image = decode_png(content)
        else:
            raise ValueError('请选择 JPG、JPEG 或透明 PNG 碎片。')
        h, w = image.shape[:2]
        if max(h, w) > 2000:
            raise ValueError('碎片边长不能超过 2000 像素。完整照片请使用「上传照片并切片」。')
        if jpeg:
            if h * w < 16:
                raise ValueError('碎片可见区域过小。')
            rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            # Leave a transparent margin for contour extraction.
            padded = cv2.copyMakeBorder(rgba, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            ok, encoded = cv2.imencode('.png', padded)
            if not ok:
                raise ValueError('无法转换 JPEG 碎片。')
            return encoded.tobytes()
        opaque = image[:, :, 3] > 127
        if opaque.all() or opaque.sum() < 16:
            raise ValueError('PNG 需要透明背景和足够的可见区域。')
        return content
    except (ValueError, cv2.error) as error:
        raise HTTPException(422, str(error)) from error


@app.post('/api/uploads',status_code=201)
def upload_fragment(file: UploadFile=File(...)):
    data = normalize_fragment(bounded(file, 8*1024*1024))
    identifier=uuid4().hex
    UPLOADS.mkdir(parents=True,exist_ok=True)
    (UPLOADS/f'{identifier}.png').write_bytes(data)
    return dict(id=f'upload:{identifier}',name=Path((file.filename or 'fragment.png').replace('\\','/')).name,
                source='直接上传',digest=hashlib.sha256(data).hexdigest(),url=f'/api/uploads/{identifier}')


@app.get('/api/uploads/{identifier}')
def upload_image(identifier: UUID):
    path=UPLOADS/f'{identifier.hex}.png'
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,media_type='image/png')


class Submission(BaseModel):
    fragments: list[str] = Field(min_length=1,max_length=64)
    compare: bool=False
    fusion: bool=False
    recommend: bool=False
    ce_only: bool=False


def resolve_fragment(identifier, sets):
    key, sep, index=identifier.partition(':')
    try:
        if sep and key=='upload':
            path=UPLOADS/f'{UUID(index).hex}.png'
        elif sep and key in sets and index.isascii() and index.isdecimal() and len(index)<=3:
            path=sets[key][2][int(index)]
        else:raise ValueError
        return path, path.read_bytes()
    except (ValueError,IndexError,OSError) as error:
        raise HTTPException(404,'找不到所选碎片。') from error


def comparison_truth(identifiers):
    key=identifiers[0].partition(':')[0]
    paths={'example':ROOT/'assets/regression.json',
           'grid':ROOT/'assets/comparison/grid/truth.json',
           'irregular':ROOT/'assets/comparison/irregular/truth.json'}
    if key not in paths or not paths[key].is_file():
        return {}
    truth=load(paths[key])
    lookup={f'{key}:{i}':i for i in range(len(truth['pieces']))}
    if set(identifiers)!=set(lookup):
        return {}
    order=[lookup[i] for i in identifiers]
    inverse={old:new for new,old in enumerate(order)}
    truth['pieces']=[truth['pieces'][i] for i in order]
    truth['edges']=[sorted([inverse[i],inverse[j]]) for i,j in truth['edges']]
    return truth


def compare_metrics(folder,result,identifiers,methods=METHODS):
    truth=comparison_truth(identifiers)
    if not truth:return {}
    tiles=[decode_png(f.read_bytes()) for f in sorted(folder.glob('*.png'))]
    return {r['method']:r for r in evaluate_case(folder,result,truth,tiles,methods)}


def collect(result, method, job, identifiers, compare, cut=None):
    path=result/method
    groups=[]; pending=[]
    for group in load(path/'groups.json'):
        used=[identifiers[int(Path(p).stem)] for p in group['poses']]
        if group['reason']=='accepted':
            number=group['group']
            decode_png((path/f'group_{number:03}.png').read_bytes())
            prefix=f'/api/jobs/{job}/images'
            if compare:prefix+=f'/{method}'
            groups.append(dict(id=number,algorithm=group.get('algorithm'),fragments=used,coverage=group['coverage'],
                               status=group['status'],url=f'{prefix}/{number}'+(f'?cut={cut}' if cut else '')))
        else:
            pending.extend(dict(id=i,reason=group['reason']) for i in used)
    history=path/'merges.json'
    evidence=[dict(pair=[identifiers[i] for i in m['bridge']],length=m.get('contact'),error=m.get('fit_error'),
                   score=m.get('quality') if method=='fusion' or m.get('grid') else m.get('cnn')) for m in load(history)] if history.is_file() else []
    return dict(groups=groups,pending=pending,evidence=evidence)


def update_recommendation(folder, payload):
    from backend.selection import recommend, fallback_key
    methods = payload['comparison']
    winner = recommend(folder, methods)
    payload['recommended'] = winner['method'] if winner else None
    selected = winner or max(methods, key=fallback_key)
    for field in ('groups', 'pending', 'evidence'):
        payload[field] = selected[field]


def perform(folder, identifiers, compare=False,fusion=False,recommend_best=False,ce_only=False):
    job=folder.name
    try:
        save_job(folder,id=job,status='running')
        result=folder/'output'
        if ce_only:
            recommend_best = True
        if recommend_best:
            compare = fusion = True
        if compare:
            run(folder/'input',result,model=active_model(),compare=True,fusion=fusion,ce_only=ce_only)
            timing=load(result/'timing.json')
            metrics=compare_metrics(folder/'input',result,identifiers,tuple(timing['methods']))
            methods=[dict(method=m,**collect(result,m,job,identifiers,True),
                          timing=timing['methods'][m],metrics=metrics.get(m)) for m in timing['methods']]
            payload=dict(comparison=methods,candidates=timing['candidates'],candidate_count=timing['count'],input_ids=identifiers)
            if recommend_best:
                update_recommendation(folder, payload)
        else:
            run(folder/'input',result,model=active_model(),automatic=True)
            payload=collect(result,'soft',job,identifiers,False)
            payload['routing']=load(result/'timing.json')['routing']
        save_job(folder,id=job,status='succeeded',**payload)
    except Exception:
        log.exception('Reconstruction %s failed',job)
        save_job(folder,id=job,status='failed',error='重建失败，请检查碎片或稍后重试。详细错误见服务日志。')
    finally:
        slots.release()


def perform_paired(folder, data, seed,fusion=False):
    job=folder.name
    try:
        save_job(folder,id=job,status='running',kind='paired')
        meta=paired_cuts(data,folder,seed)
        sections=[]
        selected_model=active_model()
        for cut in ('grid','irregular'):
            root=folder/cut
            inputs,result=root/'input',root/'output'
            run(inputs,result,model=selected_model,compare=True,fusion=fusion)
            truth=load(root/'truth.json')
            files=sorted(inputs.glob('*.png'))
            tiles=[decode_png(p.read_bytes()) for p in files]
            metrics={r['method']:r for r in evaluate_case(inputs,result,truth,tiles,METHODS+(('fusion',) if fusion else ()))}
            timing=load(result/'timing.json')
            ids=[f'{cut}:{i}' for i in range(len(files))]
            methods=[dict(method=m,**collect(result,m,job,ids,True,cut),
                          timing=timing['methods'][m],metrics=metrics[m]) for m in timing['methods']]
            sections.append(dict(cut=cut,comparison=methods,input_ids=ids,candidates=timing['candidates'],
                                 candidate_count=timing['count'],pieces=[dict(id=key,name=p.name,source=cut,
                                 url=f'/api/jobs/{job}/cuts/{cut}/inputs/{i}') for i,(key,p) in enumerate(zip(ids,files))]))
        save_job(folder,id=job,status='succeeded',kind='paired',cuts=sections,**meta)
    except Exception:
        log.exception('Paired comparison %s failed',job)
        save_job(folder,id=job,status='failed',kind='paired',error='双切对照失败，请检查照片或稍后重试。')
    finally:
        slots.release()


@app.post('/api/jobs/paired',status_code=202)
def submit_paired(photo: UploadFile=File(...), fusion: bool=Form(False),seed: int=Form(731,ge=0,le=4294967295)):
    data=bounded(photo,20*1024*1024)
    from backend.photo_library import decode_photo
    try:decode_photo(data)
    except (ValueError,cv2.error) as error:raise HTTPException(422,str(error)) from error
    if not slots.acquire(blocking=False):raise HTTPException(429,'重建队列已满，请稍后重试。')
    try:
        job=uuid4().hex
        folder=JOBS/job
        folder.mkdir(parents=True)
        save_job(folder,id=job,status='queued',kind='paired')
        pool.submit(perform_paired,folder,data,seed,fusion)
    except Exception:
        slots.release()
        raise
    return dict(id=job,status='queued',kind='paired')


@app.post('/api/jobs',status_code=202)
def submit(body: Submission):
    if not slots.acquire(blocking=False):raise HTTPException(429,'重建队列已满，请稍后重试。')
    try:
        sets=catalog()
        resolved = [resolve_fragment(identifier, sets) for identifier in body.fragments]
        if len({path for path, _ in resolved}) != len(resolved):
            raise HTTPException(422,'不能重复加入同一块碎片。')
        entries = [data for _, data in resolved]
        job=uuid4().hex
        folder=JOBS/job
        source=folder/'input'
        source.mkdir(parents=True)
        for index,data in enumerate(entries):
            (source/f'{index:03}.png').write_bytes(data)
        save_job(folder,id=job,status='queued')
        pool.submit(perform,folder,body.fragments,body.compare,body.fusion,body.recommend,body.ce_only)
    except Exception:
        slots.release()
        raise
    return dict(id=job,status='queued')


def created_at(folder, state):
    if state.get('created_at'):
        return state['created_at']
    anchor = folder / 'input'
    stamp = (anchor if anchor.is_dir() else folder).stat().st_mtime
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat()


def job_folder(identifier):
    base = JOBS.resolve()
    folder = base / identifier.hex
    file = folder / 'status.json'
    if (folder.resolve() != folder or file.resolve() != file or not file.is_file()):
        raise HTTPException(404, '任务不存在。')
    return folder


def job_record(identifier):
    folder = job_folder(identifier)
    state = load(folder / 'status.json')
    if state.get('id') != identifier.hex:
        raise HTTPException(404, '任务不存在。')
    return folder, state


def task_bytes(folder):
    total = 0
    for path in folder.rglob('*'):
        try:
            if path.is_file() and path.resolve().is_relative_to(folder):
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


@app.get('/api/jobs')
def list_jobs():
    rows = []
    with cleanup_lock:
        for folder in JOBS.glob('*'):
            try:
                identifier = UUID(folder.name)
                if identifier.hex != folder.name:
                    continue
                path, state = job_record(identifier)
                rows.append(dict(id=identifier.hex, status=state['status'],
                                 created_at=created_at(path,state), bytes=task_bytes(path)))
            except (ValueError, HTTPException, FileNotFoundError):
                continue
    return sorted(rows,key=lambda row:row['created_at'],reverse=True)


class CleanupRequest(BaseModel):
    ids: list[UUID] = Field(min_length=1)


@app.post('/api/jobs/cleanup')
def cleanup_jobs(body: CleanupRequest):
    deleted, failed = [], []
    released = 0
    with cleanup_lock:
        records = [job_record(identifier) for identifier in dict.fromkeys(body.ids)]
        if any(state['status'] not in TERMINAL for _,state in records):
            raise HTTPException(409, '排队中或运行中的任务不能删除。')
        for folder,state in records:
            size = task_bytes(folder)
            try:
                shutil.rmtree(folder)
            except OSError:
                log.exception('Could not delete job %s', state['id'])
                failed.append(state['id'])
            else:
                deleted.append(state['id'])
                released += size
    return dict(deleted_ids=deleted, failed_ids=failed, deleted_count=len(deleted), freed_bytes=released)


@app.get('/api/jobs/{identifier}')
def job_status(identifier: UUID):
    with cleanup_lock:
        folder, state = job_record(identifier)
        if (state['status'] == 'succeeded' and 'recommended' in state
                and any(m.get('quality') and m['quality'].get('version') != QUALITY_VERSION
                        for m in state.get('comparison', []))):
            try:
                update_recommendation(folder, state)
            except (OSError, ValueError, cv2.error):
                log.exception('Could not reassess historical job %s', identifier)
                state['recommended'] = None
        return state


@app.get('/api/jobs/{identifier}/images/{index}')
def result_image(identifier: UUID,index: int,download: bool=False):
    return serve_result(identifier,'soft',index,download,False)


@app.get('/api/jobs/{identifier}/images/{method}/{index}')
def comparison_image(identifier: UUID,method: str,index: int,download: bool=False,cut: str | None=None):
    return serve_result(identifier,method,index,download,True,cut)


def result_path(identifier,method,index,compare,cut=None):
    folder,job=record_scope(identifier,cut)
    groups=next((m['groups'] for m in job.get('comparison',[]) if m['method']==method),[]) if compare else job.get('groups',[])
    if method not in (*METHODS,"fusion") or job['status']!='succeeded' or index not in {g['id'] for g in groups}:
        raise HTTPException(404,'结果不存在。')
    filename=f'group_{index:03}.png'
    return folder/'output'/method/filename


def serve_result(identifier,method,index,download,compare,cut=None):
    path=result_path(identifier,method,index,compare,cut)
    try:decode_png(path.read_bytes())
    except (OSError,ValueError,cv2.error) as error:raise HTTPException(404,'结果 PNG 无法读取。') from error
    return FileResponse(path,media_type='image/png',filename=path.name if download else None)


vision_lock = Lock()


@app.post('/api/jobs/{identifier}/images/{index}')
@app.post('/api/jobs/{identifier}/images/{method}/{index}')
def analyze_image(identifier: UUID, index: int, method: str | None = None,
                  cut: str | None = None, mode: Literal['auto','yolo','ocr','clip']='auto'):
    from backend.vision import recognize
    with vision_lock:
        with cleanup_lock:
            path = result_path(identifier, method or 'soft', index, method is not None, cut)
            try:
                image = decode_png(path.read_bytes())
            except (OSError, ValueError, cv2.error) as error:
                raise HTTPException(404, '重建图无法读取。') from error
        try:
            analysis = recognize(image, mode)
        except Exception as error:
            log.exception('Recognition failed for %s', path)
            raise HTTPException(503, '识别失败，请检查本地识别权重和依赖后重试。') from error
        with cleanup_lock:
            if not path.is_file():
                raise HTTPException(404, '任务已清理。')
            write_json(path.with_suffix(f'.{mode}.json'), analysis)
        return analysis


def record_scope(identifier,cut=None):
    folder,state=job_record(identifier)
    if cut is None:return folder,state
    if cut not in ('grid','irregular') or state['status']!='succeeded':
        raise HTTPException(404,'切法结果不存在。')
    section=next((row for row in state.get('cuts',[]) if row['cut']==cut),None)
    if section is None:raise HTTPException(404,'切法结果不存在。')
    return folder/cut,{**section,'status':state['status']}


@app.get('/api/jobs/{identifier}/cuts/{cut}/inputs/{index}')
def paired_input(identifier: UUID,cut: str,index: int):
    folder,state=record_scope(identifier,cut)
    if not 0<=index<len(state['input_ids']):raise HTTPException(404)
    return FileResponse(folder/'input'/f'{index:03}.png',media_type='image/png')


def comparison_files(identifier,cut=None):
    folder,state=record_scope(identifier,cut)
    if state['status']!='succeeded' or not state.get('input_ids'):
        raise HTTPException(404,'该任务没有可查看的接缝记录。')
    return folder,state


@app.get('/api/jobs/{identifier}/algorithm-metrics')
def algorithm_metrics(identifier: UUID,cut: str | None=None):
    from backend.algorithm_metrics import seam_curves
    from backend.reconstruction import labelled_candidates
    folder,state=comparison_files(identifier,cut)
    ids=state['input_ids']
    result=folder/'output'
    truth=load(folder/'truth.json') if cut else comparison_truth(ids)
    methods=state['comparison']
    key=ids[0].partition(':')[0]
    category={'grid':'规则切片','irregular':'不规则切片','example':'多图混拼'}.get(cut or key,'自选碎片')
    counts=dict(fragments=len(ids),targets=len(truth['targets']) if truth else None,
                target_pixels=truth['area']*len(truth['targets']) if truth else None)
    curves=None
    if truth:
        tiles=[decode_png(f.read_bytes()) for f in sorted((folder/'input').glob('*.png'))]
        thresholds={m['method']:m['timing']['threshold'] for m in methods}
        if not {'pixel','cnn'} <= thresholds.keys():
            thresholds.update(load(result/'timing.json')['candidate_thresholds'])
        curves=seam_curves(labelled_candidates(result,truth,tiles),len(truth['edges']),thresholds)
    history={}
    for method in methods:
        name=method['method']
        file=result/name/'merges.json'
        if file.is_file():
            history[name]=[dict(candidate=r.get('candidate',n),pair=[ids[i] for i in r['bridge']],
                                score=r.get('quality') if name=='fusion' else None)
                           for n,r in enumerate(load(file)) if 'candidate' in r or name=='fusion']
    return dict(category=category,counts=counts,curves=curves,
                candidates=state.get('candidate_count'),extraction=state.get('candidates'),
                methods=[dict(method=m['method'],timing=m['timing'],metrics=m.get('metrics'),
                              outputs=len(m['groups']),pending=len(m['pending'])) for m in methods],
                history=history)


@app.get('/api/jobs/{identifier}/seams')
def seam_details(identifier: UUID, fragment: str,cut: str | None=None):
    folder,state=comparison_files(identifier,cut)
    ids=state['input_ids']
    if fragment not in ids:raise HTTPException(404,'碎片不在任务中。')
    piece=ids.index(fragment)
    result=folder/'output'
    truth=load(folder/'truth.json') if cut else comparison_truth(ids)
    selections={}
    for m in state['comparison']:
        method=m['method']
        if method=='fusion':continue
        selections[method]={r['candidate'] for r in load(result/method/'merges.json')}
    tiles={}
    bins={}
    candidates=load(result/'candidates.json')
    primary_count=len(candidates)
    secondary=result/'soft'/'secondary.json'
    if secondary.is_file() and 'soft' in selections:
        candidates.extend(c for c in load(secondary) if c['id'] in selections['soft'])
    for c in candidates:
        if piece not in (c['i'],c['j']):continue
        anchor=np.array(c['anchor'])
        transform=np.array(c['T'])
        if piece==c['j']:anchor=(np.linalg.inv(transform)@np.r_[anchor,1])[:2]
        zone=tuple(np.floor(anchor/24).astype(int))
        entry=dict(id=c['id'],neighbor=ids[c['j'] if piece==c['i'] else c['i']],shape=c['shape'],
                   fit_error=c['fit_error'],mae=c['mae'],pixel=c['pixel'],cnn=c['cnn'],
                   methods={m['method']:dict(passed=c['pixel' if m['method']=='pixel' else 'cnn']>=m['timing']['threshold'],
                                             adopted=c['id'] in selections[m['method']]) for m in state['comparison']
                            if m['method']!='fusion' and (c['id']<primary_count or m['method']=='soft')})
        if truth:
            j=c['j']
            if j not in tiles:tiles[j]=decode_png((folder/'input'/f'{j:03}.png').read_bytes())
            # Only the moving tile size is used by the existing pose-label routine.
            entry['correct']=bool(label({**c,'T':transform},truth,tiles))
        bins.setdefault(zone,[]).append(entry)
    sections=[]
    for (x,y),rows in sorted(bins.items()):
        for score in ('pixel','cnn'):
            for rank,row in enumerate(sorted(rows,key=lambda r:-r[score]),1):
                row[score+'_rank']=rank
        sections.append(dict(zone=f'{x},{y}',candidates=rows))
    return sections


@app.get('/api/jobs/{identifier}/seams/{index}/preview')
def seam_preview(identifier: UUID,index: int,cut: str | None=None):
    folder,_=comparison_files(identifier,cut)
    candidates=load(folder/'output/candidates.json')
    secondary=folder/'output/soft/secondary.json'
    if index>=len(candidates) and secondary.is_file():
        candidates.extend(load(secondary))
    if not 0<=index<len(candidates):raise HTTPException(404)
    c=candidates[index]
    i,j=c['i'],c['j']
    tiles={k:decode_png((folder/'input'/f'{k:03}.png').read_bytes()) for k in (i,j)}
    image,_,shift=raster({i:np.eye(3),j:np.array(c['T'])},tiles)
    # Trace the two silhouettes separately, so the seam stays visible.
    for k,T,color in [(i,np.eye(3),(215,107,60,255)),(j,np.array(c['T']),(82,165,226,255))]:
        mask=cv2.warpAffine(tiles[k][:,:,3],(shift@T)[:2],image.shape[1::-1],flags=cv2.INTER_NEAREST)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,color,1)
    x,y=np.rint((shift@np.r_[c['anchor'],1])[:2]).astype(int)
    cv2.circle(image,(int(x),int(y)),3,(255,255,255,255),1)
    ok,data=cv2.imencode('.png',image)
    if not ok:raise HTTPException(500,'无法生成接缝预览。')
    return Response(data.tobytes(),media_type='image/png')


from backend.training_center import router as trainer_router, active_model
app.include_router(trainer_router)
from backend.lab import router as lab_router
app.include_router(lab_router)

if DIST.is_dir():
    app.mount('/',StaticFiles(directory=DIST,html=True),name='web')
