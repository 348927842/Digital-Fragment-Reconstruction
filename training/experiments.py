"""COCO offline runner. Inference receives only anonymously ordered PNGs."""

from pathlib import Path
from time import perf_counter, sleep
from tempfile import TemporaryDirectory
import json, random, shutil, traceback, sys, re
from typing import Literal
import cv2, numpy as np, torch, psutil
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import linear_sum_assignment
from backend import reconstruction as rec, vision
from backend.fragmentation import fragment, cuts, write_json
from backend.photo_library import grid_masks
from training.coco import ROOT, index, load_pixels,path_for
from training.vision_eval import distance

HOME = ROOT / "evaluations/experiments"
METHODS = dict(A="pixel", B="cnn", C="soft", D="feedback", E="fusion")
DEFAULT = dict(
    shape=0.6,
    pixel=0.125,
    semantic=1.0,
    overlap=2.0,
    **{"global": 0.3},
    margin=0.15,
    coverage=0.8,
    conf=vision.CONF,
    match=vision.MATCH,
    conflict=vision.CONFLICT,
    support=vision.SUPPORT,
    alignment=vision.ALIGNMENT,
    single=vision.SINGLE,
    duplicate=vision.DUPLICATE,
    **{"cnn": rec.comparison_thresholds(rec.MODEL)["cnn"]},
)


class Config(BaseModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    coverageGuard: bool = True
    aspect: bool = False
    mode: Literal["legacy", "D0", "D1", "D2"] = "D1"
    propagation: bool = False
    count: int = Field(10, ge=1, le=5000)
    seed: int = Field(9137, ge=0, le=4294967295)
    split: Literal["dev", "final"] = "dev"
    pieces: Literal[9, 16, 25, 36, 49, 64] = 9
    sources: int = Field(1, ge=1, le=3)
    missing: float = Field(0, ge=0, le=0.8)
    noise: float = Field(0, ge=0, le=1)
    side: int = Field(224, ge=160, le=640)
    grid: bool = False
    mixed: bool = False
    legacyE: bool = False
    ceRouting: bool = False
    rotate: bool = True
    shuffle: bool = True
    downstream: bool = True
    save: bool = True
    methods: list[Literal["A", "B", "C", "D", "E"]] = Field(
        default_factory=lambda: list("ABCD"), min_length=1
    )

    @model_validator(mode="after")
    def limits(self):
        if self.mixed and self.sources < 2:
            raise ValueError("混合切片需要至少两张来源图")
        if (
            self.sources * (self.pieces - round(self.pieces * self.missing))
            + round(self.noise * self.pieces)
            > 64
        ):
            raise ValueError("单次输入超过 64 片上限")
        if self.side < 32 * np.sqrt(self.pieces):
            raise ValueError("分辨率过低")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("算法重复")
        return self


def plan(data, c):
    rows = [r for r in data["rows"].values() if r["split"] == c.split]
    rng = random.Random(c.seed)
    rng.shuffle(rows)
    groups = {}
    for r in rows:
        categories = {x[0] for x in r["boxes"]}
        key = (
            "flat"
            if r["texture"] < 20
            else (
                "busy"
                if len(categories) > 5
                else next(
                    (
                        i
                        for i, s in enumerate(
                            [
                                range(16, 26),
                                range(2, 10),
                                range(52, 62),
                                range(62, 91),
                                [1],
                            ]
                        )
                        if categories.intersection(s)
                    ),
                    "other",
                )
            )
        )
        groups.setdefault(key, []).append(r["id"])
    pool = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                pool.append(group.pop())
    if c.count * c.sources > len(pool):
        raise ValueError("所选分区的独立原图不足")
    return [
        pool[k : k + c.sources]
        + rng.sample(
            [s for s in pool if s not in pool[k : k + c.sources]],
            round(c.noise * c.pieces),
        )
        for k in range(0, c.count * c.sources, c.sources)
    ]


def generate(folder, ids, c, seed, data):
    rng = np.random.default_rng(seed)
    items = []
    missing = []
    areas = []
    size = c.side
    folder.mkdir(parents=True)
    for n, sid in enumerate(ids):
        target = n < c.sources
        from training.propagation import resize

        img = resize(load_pixels(path_for(data, sid)), c)
        h, w = img.shape[:2]
        # Generate normalized layouts in the historical 224 frame; preserve RNG consumption.
        base = max(224, round(40 * np.sqrt(c.pieces))) if c.propagation else size
        source_masks = (
            list(grid_masks((base, base), int(np.sqrt(c.pieces))))
            if (n % 2 == 0 if c.mixed else c.grid)
            else cuts(base, c.pieces, rng)
        )
        masks = [
            cv2.resize(
                m.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            for m in source_masks
        ]
        if target:
            areas.append(w * h)
        selected = set(
            rng.choice(
                c.pieces,
                c.pieces - round(c.pieces * c.missing) if target else 1,
                replace=False,
            )
        )
        for j, m in enumerate(masks):
            if j not in selected:
                if target:
                    missing.append((sid, j, m))
                continue
            angle = float(rng.uniform(-180, 180)) if c.rotate else 0
            tile, pose = fragment(img, m, angle)
            items.append(
                (
                    tile,
                    dict(
                        source=sid,
                        pose=pose,
                        angle=angle,
                        cell=j,
                        target=target,
                        area=int(m.sum()),
                    ),
                    m,
                )
            )
    if c.shuffle:
        rng.shuffle(items)
    edges = []
    for i, (tile, p, m) in enumerate(items):
        rec.write_image(folder / f"{i:03}.png", tile)
        adj = cv2.dilate(m.astype("uint8"), np.ones((3, 3), np.uint8))
        edges.extend(
            [j, i]
            for j, (_, q, b) in enumerate(items[:i])
            if p["source"] == q["source"] and (adj & b).sum() >= 8
        )
    return dict(
        targets=ids[: c.sources],
        pieces=[p for _, p, _ in items],
        edges=edges,
        area=sum(areas) / len(areas),
        scale=size / 224,
        missing=[[s, j] for s, j, _ in missing],
        annotations={s: data["rows"][str(s)]["boxes"] for s in ids},
    ), [m for _, _, m in items] + [m for _, _, m in missing]


def metrics(groups, truth, tiles):
    meta = truth["pieces"]
    targets = truth["targets"]
    states = [
        {int(Path(f).stem): np.array(M) for f, M in g["poses"].items()} for g in groups
    ]
    counts = np.array(
        [[sum(meta[i]["source"] == s for i in g) for s in targets] for g in states]
    ).reshape(-1, len(targets))
    match = {
        int(i): targets[j]
        for i, j in zip(*linear_sum_assignment(-counts))
        if counts[i, j]
    }
    expected = {tuple(e) for e in truth["edges"]}
    hits = set()
    bad = []
    used = set()
    correct = set()
    continuity = []
    for k, (g, row) in enumerate(zip(states, groups)):
        used.update(g)
        for i, j, _ in row["seams"]:
            a, b = sorted((i, j))
            if (a, b) in expected and rec.residual(
                np.array(meta[a]["pose"]) @ np.linalg.inv(g[a]) @ g[b],
                np.array(meta[b]["pose"]),
                tiles[b],
            ) < 7:
                hits.add((a, b))
            else:
                bad.append([a, b])
            pair, _, shift = rec.raster({i: g[i], j: g[j]}, tiles)
            masks = [
                cv2.warpAffine(tiles[t][:, :, 3], (shift @ g[t])[:2], pair.shape[1::-1])
                > 127
                for t in (i, j)
            ]
            for axis in (0, 1):
                x, y = [np.moveaxis(m, axis, 0) for m in masks]
                delta = np.abs(
                    np.diff(np.moveaxis(pair[:, :, :3].astype(float), axis, 0), axis=0)
                )
                cross = (x[:-1] & y[1:]) | (y[:-1] & x[1:])
                if cross.any():
                    continuity.append(1 - delta[cross].mean() / 255)
        ids = [i for i in g if meta[i]["source"] == match.get(k)]
        choices = []
        for i in ids:
            align = np.array(meta[i]["pose"]) @ np.linalg.inv(g[i])
            choices.append(
                [
                    j
                    for j in ids
                    if rec.residual(align @ g[j], np.array(meta[j]["pose"]), tiles[j])
                    < 7
                ]
            )
        correct.update(max(choices, key=len, default=[]))
    tp = len(hits)
    fp = len(bad)
    n = len(expected)
    count = sum(p["target"] for p in meta)
    noise = [i for i, p in enumerate(meta) if not p["target"]]
    accepted = sorted(used.intersection(noise))
    legacy = int(
        len(correct) == count
        and not truth["missing"]
        and not fp
        and not accepted
        and len(groups) == len(targets)
        and tp == n
    )
    from training.layout import layout

    geometry = layout(groups, states, truth, tiles, match, correct, used, accepted, bad)
    return (
        dict(
            **geometry,
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, n),
            f1=2 * tp / max(1, n + tp + fp),
            area=sum(meta[i]["area"] for i in correct) / (truth["area"] * len(targets)),
            position=len(correct) / count,
            utilization=len(used) / len(meta),
            wrong=fp / max(1, tp + fp),
            continuity=float(np.mean(continuity)) if continuity else None,
            noise=len(accepted) / len(noise) if noise else None,
            grouping=sum(int(counts[i, targets.index(s)]) for i, s in match.items())
            / count,
            countError=abs(len(groups) - len(targets)),
            legacyStrict=legacy,
            success=legacy,
            errors=bad,
            distractors=accepted,
            outputs=len(groups),
        ),
        match,
    )


def recognize(img):
    report = vision.recognize(img, "auto")["results"]
    embedding = None
    if report["clip"]["status"] == "ok":
        embedding = vision.features(
            vision.load_model("clip", report["clip"]["device"] == "GPU")[0],
            list(vision.views(img)),
        )
    return report, embedding


def category_ids(cats):
    # COCO detection IDs have gaps; YOLO is contiguous in canonical COCO order.
    return {
        vision.LABELS.get(i, cats[str(k)]): k
        for i, k in enumerate(sorted(map(int, cats)))
    }


def downstream(out, groups, match, refs, data, truth):
    cats = data["summary"]["categories"]
    names = category_ids(cats)

    def detected(r):
        return {names[o["label"]] for o in r["yolo"]["value"] or []}

    pred = hits = total = original = basehits = 0
    cos = 0.0
    reports = []
    cer = chars = scene = scenes = 0
    for s, (r, _) in refs.items():
        gt = {b[0] for b in truth["annotations"][s]}
        total += len(gt)
        basehits += len(gt & detected(r))
        original += len(detected(r))
        row = data["rows"][str(s)]
        chars += len(row.get("text", ""))
        cer += len(row.get("text", ""))
        scenes += int("scene" in row)
    for k, g in enumerate(groups):
        r, emb = recognize(load_pixels(out / f"group_{g['group']:03}.png", -1))
        reports.append(r)
        pred += len(detected(r))
        if k in match:
            s = match[k]
            ref = refs[s][1]
            hits += len(detected(r) & {b[0] for b in truth["annotations"][s]})
            if ref is not None and emb is not None:
                cos += float((ref @ emb.T).max())
            row = data["rows"][str(s)]
            if "text" in row:
                cer += distance(
                    row["text"], "".join(x["text"] for x in r["ocr"]["value"] or [])
                ) - len(row["text"])
            if "scene" in row:
                scene += int(row["scene"] == (r["clip"]["value"] or {}).get("label"))
    f = 2 * hits / max(1, total + pred)
    return dict(
        yoloP=hits / max(1, pred),
        yoloR=hits / max(1, total),
        yoloF=f,
        drop=2 * basehits / max(1, total + original) - f,
        cosine=cos / max(len(refs), len(groups)),
        reports=reports,
        cer=cer / chars if chars else None,
        scene=scene / scenes if scenes else None,
        **{m: sum(r[m]["seconds"] for r in reports) for m in ["clip", "ocr", "yolo"]},
    )


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, obj)
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            sleep(0.05)


def read(p):
    return json.loads(p.read_bytes())


from backend.devices import hardware, memory


def run(root, params=None):
    # Keep CLI experiments and imports isolated when multiple studies share a process.
    import os
    from unittest.mock import patch

    cfg = Config(**read(root / "config.json"))
    names = ("CONF", "MATCH", "CONFLICT", "SUPPORT", "SINGLE", "DUPLICATE", "ALIGNMENT")
    initial = {k: getattr(vision, k) for k in names}
    try:
        with patch.dict(
            os.environ, {} if cfg.device == "auto" else {"CV_DEVICE": cfg.device}
        ):
            hardware.cache_clear()
            return _run(root, params)
    finally:
        for k, v in initial.items():
            setattr(vision, k, v)
        hardware.cache_clear()


def _run(root, params=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    c = Config(**read(root / "config.json"))
    data = index()
    if not data["summary"]["complete"]:
        raise ValueError("数据集校验不完整")
    jobs = plan(data, c)
    p = {**DEFAULT, **(params or {})}
    for name in (
        "conf",
        "match",
        "conflict",
        "support",
        "single",
        "duplicate",
        "alignment",
    ):
        setattr(vision, name.upper(), p[name])
    status = root / "status.json"
    previous = read(status).get("elapsed", 0) if status.exists() else 0
    start = perf_counter()
    info = dict(
        state="running",
        total=len(jobs),
        done=0,
        failed=0,
        hardware=hardware(),
        params=p,
    )

    def update(**kwargs):
        info.update(kwargs, elapsed=previous + perf_counter() - start)
        atomic(status, info)

    def control():
        nonlocal start
        mark = root / "control"
        while mark.exists():
            action = mark.read_text()
            if action == "cancel":
                update(state="cancelled")
                raise SystemExit
            if action != "pause":
                break
            update(state="paused")
            t = perf_counter()
            sleep(0.5)
            start += perf_counter() - t
        update(state="running")

    update()
    t = perf_counter()
    d = rec.device("auto")
    try:
        model, ck = rec.load(rec.MODEL, d)
    except RuntimeError:
        d = torch.device("cpu")
        model, ck = rec.load(rec.MODEL, d)
    update(
        load=perf_counter() - t, device=str(d), model_sha256=rec.model_digest(rec.MODEL)
    )
    c_model = c_checkpoint = c_calibration = None
    if "C" in c.methods and (root / "c-model.json").is_file():
        from backend.c_calibration import CCalibration
        from backend.training_center import path_for as model_path_for

        snapshot = read(root / "c-model.json")
        c_path = model_path_for(snapshot["key"])
        c_calibration = CCalibration.model_validate(snapshot["calibration"])
        if rec.model_digest(c_path) != c_calibration.model_sha256:
            update(state="failed", error="C 校准所绑定的模型权重已变更")
            raise ValueError("C calibration checkpoint changed")
        c_device = d
        try:
            c_model, c_checkpoint = rec.load(c_path, c_device)
        except RuntimeError:
            c_device = torch.device("cpu")
            c_model, c_checkpoint = rec.load(c_path, c_device)
        update(c_model_sha256=c_calibration.model_sha256)
    warm = False
    for number, ids in enumerate(jobs):
        control()
        dest = root / str(number)
        file = dest / "result.json"
        if file.exists():
            update(done=number + 1, failed=info["failed"] + int("error" in read(file)))
            continue
        dest.mkdir(exist_ok=True)
        update(current=ids[: c.sources], method="切割")
        begin = perf_counter()
        try:
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / "input"
                out = Path(tmp) / "output"
                truth, masks = generate(folder, ids, c, c.seed + number, data)
                write_json(dest / "truth.json", truth)
                np.savez_compressed(
                    dest / "masks.npz",
                    masks=np.packbits(
                        [
                            np.pad(
                                m, ((0, c.side - m.shape[0]), (0, c.side - m.shape[1]))
                            )
                            for m in masks
                        ],
                        axis=-1,
                    ),
                )
                tick = perf_counter()
                if c.methods == ["E"] and c.legacyE:
                    files=sorted(folder.glob("*.png"))
                    prepared=(files,[cv2.imdecode(np.fromfile(f,np.uint8),-1) for f in files],[])
                else:
                    prepared = rec.find_multiscale(folder)
                files, tiles, cands = prepared
                candidate = perf_counter() - tick
                if not warm:
                    times = []
                    for _ in range(3):
                        tick = perf_counter()
                        try:
                            rec.score_candidates(cands, model, d)
                        except RuntimeError:
                            if d.type != "cuda":
                                raise
                            d = torch.device("cpu")
                            model = model.cpu()
                        if d.type == "cuda":
                            torch.cuda.synchronize()
                        times.append(perf_counter() - tick)
                    update(warmup=times, device=str(d))
                    if c.downstream:
                        first = cv2.cvtColor(
                            load_pixels(path_for(data, ids[0])), cv2.COLOR_BGR2BGRA
                        )
                        update(
                            visionWarmup=[
                                {
                                    m: (r["load_seconds"], r["seconds"])
                                    for m, r in vision.recognize(first, "auto")[
                                        "results"
                                    ].items()
                                }
                                for _ in range(3)
                            ]
                        )
                    warm = True
                if d.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                try:
                    scores, times = rec.score_candidates(cands, model, d)
                except RuntimeError:
                    if d.type != "cuda":
                        raise
                    d = torch.device("cpu")
                    model = model.cpu()
                    scores, times = rec.score_candidates(cands, model, d)
                shape = np.array([x["shape"] for x in cands])
                scores["cnn"] += (0.6 - p["shape"]) * shape
                scores["pixel"] = (
                    3
                    - p["pixel"] * np.array([x["pixel"] for x in cands])
                    - p["shape"] * shape
                )
                opts = rec.settings(ck)
                opts.legacyE=c.legacyE
                opts.grid_guard = c.ceRouting
                if c.ceRouting:
                    opts.fusion_base = rec.MODEL
                opts.params = dict(p, mode=c.mode, coverageGuard=c.coverageGuard)
                opts.policy = {**opts.policy, "margin": p["margin"]}
                opts.thresholds = {
                    **rec.comparison_thresholds(rec.MODEL),
                    "cnn": p["cnn"],
                }
                opts.coverage = p["coverage"]
                rows = {}
                for key in c.methods:
                    control()
                    update(method=key)
                    method = METHODS[key]
                    opts.methods = [method]
                    active_model, active_ck, active_device = model, ck, d
                    active_scores, active_times = scores, times
                    opts.c_calibration = None
                    if key == "C" and c_model is not None:
                        try:
                            active_scores, active_times = rec.score_candidates(cands, c_model, c_device)
                        except RuntimeError:
                            if c_device.type != "cuda":
                                raise
                            c_device = torch.device("cpu")
                            c_model = c_model.cpu()
                            active_scores, active_times = rec.score_candidates(cands, c_model, c_device)
                        active_model, active_ck, active_device = c_model, c_checkpoint, c_device
                        active_scores["cnn"] += (0.6 - p["shape"]) * shape
                        opts.c_calibration = c_calibration
                    rec.reconstruct(
                        folder,
                        out,
                        opts,
                        active_model,
                        active_device,
                        active_ck,
                        prepared,
                        scored=(active_scores, active_times),
                    )
                    timing = read(out / "timing.json")
                    t = timing["methods"][method]
                    feedback = timing.get("feedback", {})
                    groups = [
                        g
                        for g in read(out / method / "groups.json")
                        if g["reason"] == "accepted"
                    ]
                    result, match = metrics(groups, truth, tiles)
                    if feedback.get("status") == "ok":
                        from training.layout import audit

                        audit(
                            feedback,
                            result,
                            truth,
                            tiles,
                            cands,
                            scores["cnn"],
                            t["threshold"],
                            opts,
                        )
                        atomic(dest / "diagnostics.json", feedback)
                        feedback = {
                            k: v
                            for k, v in feedback.items()
                            if k not in ("initial", "trace")
                        } | dict(
                            rejections=[
                                r["reason"]
                                for r in feedback["trace"]
                                if not r["accepted"]
                            ]
                        )
                    atomic(dest / (key + "-poses.json"), groups)
                    semantic = feedback.get("seconds", 0.0)
                    retrieval=0 if key=="E" and not t.get("irregular") else candidate
                    result.update(
                        fusionMode=t.get("mode"),
                        candidates=retrieval,
                        meanScore=t.get("meanScore"),
                        scoring=t["scoring"],
                        assembly=t["assembly"] - semantic,
                        semantic=semantic,
                        feedback=feedback,
                        groups=[g["group"] for g in groups],
                        seconds=retrieval + t["scoring"] + t["assembly"],
                    )
                    if "cCalibration" in t:
                        result.update(cCalibration=t["cCalibration"], cnnDevice=str(active_device),
                                      threshold=t["threshold"])
                    if "model_sha256" in t:
                        result["model_sha256"] = t["model_sha256"]
                    if "gridVetoed" in t:
                        result["gridVetoed"] = t["gridVetoed"]
                        result["gridFallback"] = t["gridFallback"]
                    rows[key] = result, groups, match
                if c.downstream:
                    refs = {
                        s: recognize(
                            cv2.cvtColor(
                                load_pixels(path_for(data, s)), cv2.COLOR_BGR2BGRA
                            )
                        )
                        for s in truth["targets"]
                    }
                    if c.propagation:
                        from training.propagation import controls, stages

                        reference = controls(c, data, truth, tiles, refs)
                    for key, (result, groups, match) in rows.items():
                        control()
                        update(method=key + " · 识别")
                        tick = perf_counter()
                        result.update(
                            downstream(
                                out / METHODS[key], groups, match, refs, data, truth
                            )
                        )
                        result["seconds"] += perf_counter() - tick
                        if c.propagation:
                            result.update(stages(reference, truth, result, match, data))
                if c.save:
                    shutil.copyfile(out / "input.jpg", dest / "input.jpg")
                    for key in c.methods:
                        for image in (out / METHODS[key]).glob("group_*.png"):
                            shutil.copyfile(image, dest / (key + image.name))
                result = dict(
                    cnnDevice=str(d),
                    gpuSnapshot=memory(),
                    ids=truth["targets"],
                    missing=truth["missing"],
                    methods={k: r[0] for k, r in rows.items()},
                    peakRAM=(
                        psutil.Process().memory_info().peak_wset
                        if sys.platform == "win32"
                        else None
                    ),
                    peakGPU=(
                        torch.cuda.max_memory_allocated() if d.type == "cuda" else None
                    ),
                    elapsed=perf_counter() - begin,
                )
        except Exception as exc:
            traceback.print_exc()
            result = dict(ids=ids[: c.sources], error=type(exc).__name__, methods={})
            info["failed"] += 1
        control()
        atomic(file, result)
        update(done=number + 1)
    update(state="done", method="完成")


if __name__ == "__main__":
    if not re.fullmatch("[a-zA-Z0-9_-]+", sys.argv[1]):
        raise ValueError("任务名无效")
    root = HOME / sys.argv[1]
    if not root.exists():
        root.mkdir(parents=True)
        write_json(root / "config.json", Config(count=int(sys.argv[2])).model_dump())
    try:
        run(root)
    except Exception:
        atomic(root / "status.json", dict(state="failed"))
        raise
