"""Offline-only COCO validation index."""

import json, shutil, zipfile, zlib, hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "dataset/coco2017"
INDEX = BASE / "manifests/val.json"
ANN = "annotations/instances_val2017.json"


def extract(root, archive, prefix):
    if not archive.is_file():
        raise ValueError(f"请放置 dataset/coco2017/{archive.name} 或对应解压目录")
    with zipfile.ZipFile(archive) as z:
        entries = []
        for info in z.infolist():
            dest = (root / info.filename).resolve()
            if (
                not dest.is_relative_to(root.resolve())
                or ".." in Path(info.filename).parts
            ):
                raise ValueError("ZIP 路径越界")
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            if (
                dest.is_file()
                and dest.stat().st_size == info.file_size
                and zlib.crc32(dest.read_bytes()) == info.CRC
            ):
                continue
            if dest.exists():
                raise ValueError("已有文件与压缩包不一致，保留原文件")
            entries.append((info, dest))
        if shutil.disk_usage(root).free < sum(x.file_size for x, _ in entries):
            raise ValueError("磁盘空间不足")
        for info, path in entries:
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".coco-part")
            with z.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(path)


def scan():
    directory = BASE / "val2017"
    if (directory / "val2017").is_dir():
        directory /= "val2017"
    ann = BASE / ANN
    if not ann.exists():
        ann = BASE / "annotations_trainval2017" / ANN
    if (
        not ann.exists()
        or (BASE / "annotations_trainval2017.zip").exists()
        and ann == BASE / ANN
    ):
        extract(BASE, BASE / "annotations_trainval2017.zip", ANN)
        ann = BASE / ANN
    if (
        not directory.is_dir()
        or (BASE / "val2017.zip").exists()
        and directory == BASE / "val2017"
    ):
        extract(BASE, BASE / "val2017.zip", "val2017/")
    data = json.loads(ann.read_bytes())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    rows = {
        r["id"]: dict(
            id=r["id"],
            file=r["file_name"],
            w=r["width"],
            h=r["height"],
            boxes=[],
            split=(
                "dev"
                if int(hashlib.sha256(str(r["id"]).encode()).hexdigest(), 16) % 5 == 0
                else "final"
            ),
        )
        for r in data["images"]
    }
    counts = Counter()
    for a in data["annotations"]:
        c = a["category_id"]
        counts[cats[c]] += 1
        rows[a["image_id"]]["boxes"].append([c, *a["bbox"]])

    def check(r):
        path = directory / r["file"]
        if (
            not path.resolve().is_relative_to(BASE.resolve())
            or path.name != r["file"]
            or not path.is_file()
        ):
            return False
        raw = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), 1) if raw else None
        if (
            img is None
            or img.shape[:2] != (r["h"], r["w"])
            or b"\xff\xd9" not in raw[-64:]
        ):
            return False
        r["bytes"] = len(raw)
        r["digest"] = hashlib.sha256(raw).hexdigest()
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 96))
        r["texture"] = round(float(cv2.Laplacian(gray, cv2.CV_32F).std()), 2)
        return True

    with ThreadPoolExecutor(4) as pool:
        invalid = [
            r["id"]
            for r, ok in zip(rows.values(), pool.map(check, rows.values()))
            if not ok
        ]
    summary = dict(
        images=len(rows) - len(invalid),
        annotations=len(data["annotations"]),
        categories=cats,
        counts=counts,
        path=directory.relative_to(ROOT).as_posix(),
        invalid=invalid,
        free=shutil.disk_usage(BASE).free,
        bytes=sum(
            p.stat().st_size for p in BASE.rglob("*") if p.is_file() and p != INDEX
        ),
        complete=not invalid
        and len(rows) == 5000
        and len(cats) == 80
        and len(data["annotations"]) == 36781,
        archives={
            p.name: p.exists()
            for p in [BASE / "val2017.zip", BASE / "annotations_trainval2017.zip"]
        },
    )
    INDEX.parent.mkdir(exist_ok=True)
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(summary=summary, rows=rows)), "utf8")
    tmp.replace(INDEX)
    return summary


def index():
    if not INDEX.exists():
        raise ValueError("请先初始化 COCO val2017")
    return json.loads(INDEX.read_bytes())


def load_pixels(path,flags=1):
    """Use byte IO for Unicode Windows paths."""
    image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),flags)
    if image is None:raise ValueError('图片解码失败')
    return image


def path_for(data, sid):
    p = ROOT / data["summary"]["path"] / data["rows"][str(sid)]["file"]
    if not p.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("路径越界")
    return p


if __name__ == "__main__":
    print(scan())
