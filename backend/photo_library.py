"""Persistent, atomic photo slicing for the workbench."""
from pathlib import Path
from uuid import uuid4
import json
import re

import cv2
import numpy as np

from backend.fragmentation import cuts, fragment, write_json
from backend.reconstruction import ROOT, write_image

LIBRARY = ROOT / "user_data/photo_sets"


def decode_photo(data):
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError("无法读取照片。请选择有效的 JPG、JPEG 或 PNG。")
    return photo


def grid_masks(shape, n):
    height, width = shape
    rows = np.arange(n + 1) * height // n
    cols = np.arange(n + 1) * width // n
    for top, bottom in zip(rows, rows[1:]):
        for left, right in zip(cols, cols[1:]):
            mask = np.zeros(shape, dtype=np.uint8)
            mask[top:bottom, left:right] = 1
            yield mask


def save_set(filename, data, count, library=LIBRARY, seed=None, *,
             grid=None, shuffle=False, rotate=True):
    if grid is not None and (not 2 <= grid <= 8 or count != grid ** 2):
        raise ValueError("规则网格边长必须为 2 至 8。")
    if grid is None and count not in (9, 12, 16, 20, 25, 36):
        raise ValueError("不支持此不规则切片数量。")
    extension = Path(filename).suffix.lower()
    signatures = {".jpg": b"\xff\xd8", ".jpeg": b"\xff\xd8", ".png": b"\x89PNG\r\n\x1a\n"}
    if extension not in signatures or not data.startswith(signatures[extension]):
        raise ValueError("照片内容与 JPG、JPEG 或 PNG 扩展名不匹配。")
    photo = decode_photo(data)
    stem = Path(filename.replace("\\", "/")).stem
    stem = re.sub(r"[^\w-]+", "_", stem).strip("_-")[:48] or "照片"
    identifier = f"{stem}_{uuid4().hex[:12]}"
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else seed
    rng = np.random.default_rng(seed)
    size = int(65 * np.sqrt(count))
    height, width = photo.shape[:2]
    scale = size / np.sqrt(height * width)
    if max(height, width) / min(height, width) > 12:
        raise ValueError("照片宽高比过大，无法生成稳定的切片。")
    shape = (round(height * scale), round(width * scale))
    resized = cv2.resize(photo, shape[::-1], interpolation=cv2.INTER_AREA)
    for attempt in range(10):
        try:
            masks = list(grid_masks(shape, grid)) if grid else cuts(shape, count, rng)
            break
        except RuntimeError:
            if attempt == 9:
                raise
    library.mkdir(parents=True, exist_ok=True)
    stage = library / identifier
    folder = stage / "fragments"
    folder.mkdir(parents=True)
    original = "original" + extension
    (stage / original).write_bytes(data)
    files = []
    order = rng.permutation(count) if shuffle else range(count)
    for index, source_index in enumerate(order):
        angle = 0
        if rotate:
            angle = int(rng.integers(4)) * 90 if grid else float(rng.uniform(-180, 180))
        tile, _ = fragment(resized, masks[source_index], angle)
        name = f"{index:03}.png"
        write_image(folder / name, tile)
        files.append(name)
    # Publish only once all images are closed. Renaming an entire directory
    # can fail on Windows when a file watcher holds it open.
    pending = stage / "manifest.pending"
    write_json(pending, dict(name=stem,count=count,seed=seed,original=original,files=files,width=shape[1],height=shape[0]))
    pending.replace(stage / "manifest.json")
    return identifier


def gallery(library=LIBRARY):
    result = {}
    for path in sorted(library.glob("*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf8"))
            files = meta["files"]
            original = meta["original"]
            if (len(files) != meta["count"] or len(set(files)) != len(files)
                    or Path(original).name != original
                    or not (path.parent / original).is_file()
                    or not all(Path(f).name == f and f.endswith(".png") and
                               (path.parent / "fragments" / f).is_file() for f in files)):
                continue
            result[path.parent.name] = (path.parent, meta)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result
