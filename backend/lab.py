"""Local experiment routes. Only generated identifiers and known files are served."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
import json, random, re, subprocess, sys
from pathlib import Path
from backend.training_center import PY
from uuid import uuid4
from typing import Literal
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from training import coco
from training.experiments import HOME, Config, hardware, atomic, read, plan

router = APIRouter(prefix="/api/lab")
executor = ThreadPoolExecutor(1)
lock = Lock()
tasks = {}
scan_task = None


def experiment_python():
    return PY if PY.is_file() else Path(sys.executable)


@lru_cache(maxsize=1)
def worker_hardware(executable):
    if executable == Path(sys.executable):
        return hardware()
    # Report the same Python environment that runs the experiment.
    result = subprocess.check_output(
        [str(executable), "-X", "utf8", "-m", "backend.devices"],
        cwd=coco.ROOT, timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return json.loads(result)


@lru_cache(maxsize=1)
def cached(stamp):
    return coco.index()


def dataset():
    if not coco.INDEX.exists():
        raise HTTPException(409, "请先初始化本地数据集")
    return cached(coco.INDEX.stat().st_mtime_ns)


@router.get("")
def overview():
    message = ""
    if scan_task and scan_task.done() and scan_task.exception():
        exc = scan_task.exception()
        message = (
            str(exc)
            if isinstance(exc, ValueError)
            else "扫描失败，请检查 ZIP 和标注文件"
        )
    runs = []
    for config in sorted(
        HOME.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        root = config.parent
        status = (
            read(root / "status.json")
            if (root / "status.json").exists()
            else dict(state="queued")
        )
        if status["state"] in ("running", "paused", "queued") and (
            root.name not in tasks or tasks[root.name].done()
        ):
            status["state"] = "interrupted"
        runs.append(dict(id=root.name, config=read(config), **status))
    return dict(
        summary=dataset()["summary"] if coco.INDEX.exists() else None,
        hardware=worker_hardware(experiment_python()),
        runs=runs,
        scanning=bool(scan_task and not scan_task.done()),
        message=message,
    )


@router.post("/scan")
def scan():
    global scan_task
    with lock:
        if not scan_task or scan_task.done():
            scan_task = executor.submit(coco.scan)
    return dict(ok=True)


@router.get("/sample")
def sample(category: int = 0):
    d = dataset()
    rows = [
        r
        for r in d["rows"].values()
        if "bytes" in r and (not category or any(b[0] == category for b in r["boxes"]))
    ]
    if not rows:
        raise HTTPException(404, "没有可用图片")
    return random.choice(rows)


@router.get("/image/{sid}")
def image(sid: int):
    if str(sid) not in dataset()["rows"]:
        raise HTTPException(404)
    return FileResponse(coco.path_for(dataset(), sid))


def directory(key):
    if (
        not re.fullmatch("[a-zA-Z0-9_-]+", key)
        or not (HOME / key / "config.json").exists()
    ):
        raise HTTPException(404)
    return HOME / key


def launch(root):
    with (root / "worker.log").open("ab") as log:
        subprocess.run(
            [str(experiment_python()), "-X", "utf8", "-m", "training.experiments", root.name],
            cwd=coco.ROOT,
            stdout=log,
            stderr=log,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


@router.post("/run")
def start(c: Config):
    d = dataset()
    if not d["summary"]["complete"]:
        raise HTTPException(409, "数据不完整，请重新扫描")
    try:
        plan(d, c)
    except ValueError as e:
        raise HTTPException(422, str(e))
    c_model = None
    if "C" in c.methods:
        from backend.c_calibration import load_calibration
        from backend.training_center import active_model

        selected = active_model()
        calibration = load_calibration(selected)
        if calibration is not None:
            key = "original" if selected == coco.ROOT / "assets/model.pt" else selected.parent.name
            c_model = dict(key=key, calibration=calibration.model_dump())
    root = HOME / uuid4().hex[:12]
    root.mkdir(parents=True)
    if c_model is not None:
        atomic(root / "c-model.json", c_model)
    atomic(root / "config.json", c.model_dump())
    tasks[root.name] = executor.submit(launch, root)
    return root.name


@router.post("/{key}/{action}")
def control(key: str, action: Literal["pause", "resume", "cancel"]):
    root = directory(key)
    with lock:
        active = key in tasks and not tasks[key].done()
        if (root / "status.json").exists() and read(root / "status.json")["state"] in (
            "done",
            "cancelled",
        ):
            raise HTTPException(409)
        tmp = root / "control.tmp"
        tmp.write_text(action)
        tmp.replace(root / "control")
        if not active:
            if action == "resume":
                tasks[key] = executor.submit(launch, root)
            elif action == "cancel":
                atomic(root / "status.json", dict(state="cancelled"))
    return True


@router.get("/results/{key}")
def results(key: str):
    return [
        dict(number=int(p.parent.name), **read(p))
        for p in directory(key).glob("*/result.json")
    ]


@router.get("/files/{key}/{number}/{name}")
def file(key: str, number: int, name: str):
    if not re.fullmatch(r"input\.jpg|[ABCDE]group_\d{3}\.png|truth\.json", name):
        raise HTTPException(404)
    path = directory(key) / str(number) / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@router.get("/training")
def training():
    files = list((coco.ROOT / "models").glob("*/training.json"))
    return read(max(files, key=lambda p: p.stat().st_mtime)) if files else {}

@router.get('/trace/{key}/{number}')
def trace(key:str,number:int):
    file=directory(key)/str(number)/'diagnostics.json'
    if not file.exists():return []
    return [{k:v for k,v in row.items() if k not in ('initial','layout')} for row in read(file)['trace']]


@router.get('/trial/{key}/{number}/{trial}/{phase}')
def trial_preview(key:str,number:int,trial:int,phase:Literal['initial','layout']):
    """Offline-only replay, using frozen tile masks and candidate transforms."""
    import cv2,numpy as np
    from fastapi.responses import Response
    from backend.fragmentation import fragment
    from backend.reconstruction import raster,montage
    from training.propagation import resize
    root=directory(key)
    folder=root/str(number)
    if not (folder/'diagnostics.json').exists():raise HTTPException(404)
    config=Config(**read(root/'config.json'))
    truth=read(folder/'truth.json')
    entries=read(folder/'diagnostics.json')['trace']
    if not 0<=trial<len(entries):raise HTTPException(404)
    entry=entries[trial]
    targets=set(entry['pairs'][0])
    with np.load(folder/'masks.npz') as z:
        masks=np.unpackbits(z['masks'],axis=-1,count=config.side)
    tiles=[]
    for i,p in enumerate(truth['pieces']):
        im=resize(coco.load_pixels(coco.path_for(dataset(),p['source'])),config)
        tiles.append(fragment(im,masks[i,:im.shape[0],:im.shape[1]].astype(bool),p['angle'])[0])
    frames=[]
    for state in entry[phase]:
        g={int(i):np.array(M) for i,M in state.items()}
        if not targets.intersection(g):continue
        frame,_,shift=raster(g,tiles)
        for i in targets.intersection(g):
            mask=cv2.warpAffine(tiles[i][:,:,3],(shift@g[i])[:2],frame.shape[1::-1])
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame,contours,-1,(0,190,255,255),1)
        frames.append(frame)
    if not frames:raise HTTPException(404)
    h=max(im.shape[0] for im in frames)
    panel=np.hstack([np.pad(im,((0,h-im.shape[0]),(0,4),(0,0))) for im in frames])
    return Response(cv2.imencode('.png',panel)[1].tobytes(),media_type='image/png')

