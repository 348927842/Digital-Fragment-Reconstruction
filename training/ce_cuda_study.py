"""Paired C/E study. Run from the repository root with python -m training.ce_cuda_study."""
import os
os.environ["CV_DEVICE"] = "cuda"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import random
from statistics import mean
import cv2
import torch

from backend import reconstruction as rec
from backend.c_calibration import load_calibration
from training.coco import index
from training.experiments import Config, atomic, generate, metrics, read


ROOT = Path("evaluations/ce-cuda-1219")
SEED = 191226
MODELS = {"original": rec.MODEL, "tuned": Path("models/coco-seam-calibrated/deployment.pt")}
DEVICE = torch.device("cuda:0")


def prepare(root=ROOT, seed=SEED, count=6):
    data = index()
    rng = random.Random(seed)
    excluded = set()
    if root != ROOT:
        for previous in (ROOT, Path("evaluations/ce-validation-1219")):
            for p in previous.glob("*/*/truth.json"):
                excluded.update(piece["source"] for piece in read(p)["pieces"])
    for p in Path("evaluations/experiments").glob("*/*/truth.json"):
        excluded.update(read(p)["targets"])
    for p in Path("evaluations/robustness/final").glob("*/manifest.json"):
        excluded.update(read(p)["sources"])
    for name in ("matched-stress", "results"):
        for row in read(Path(f"evaluations/robustness-diagnosis/{name}.json")):
            excluded.update(row["sources"])
    for row in read(Path("evaluations/coco-seam-tuned/whole.json"))["cases"]:
        excluded.update(row["sources"])
    pool = sorted(r["id"] for r in data["rows"].values()
                  if r["split"] == "final" and "bytes" in r and r["id"] not in excluded)
    ids = rng.sample(pool, count*5)
    tasks = []
    for num in range(count):
        sources = ids[num*5:num*5+5]
        base = root / str(num)
        for scene in ("grid", "irregular", "mixed"):
            folder = base / scene
            cfg = Config(device="cuda", sources=2, split="final", grid=scene=="grid",
                         mixed=scene=="mixed", methods=["C", "E"], downstream=False, seed=seed+num)
            truth, _ = generate(folder/"input", sources[:2], cfg, cfg.seed, data)
            atomic(folder/"truth.json", truth)
            tasks.append(folder)
        # Preserve all retained PNGs, including their rotations, across stress conditions.
        foreign, _ = generate(base/"foreign", sources[2:], Config(device="cuda", noise=2/9),
                              seed+100+num, data)
        removed = set()
        for sid in sources[:2]:
            removed.update(rng.sample([i for i,p in enumerate(truth["pieces"]) if p["source"]==sid], 2))
        for scene in ("missing", "noise"):
            folder = base / scene
            (folder/"input").mkdir(parents=True, exist_ok=True)
            parts = [(i, base/"mixed"/"input"/f"{i:03}.png", p)
                     for i,p in enumerate(truth["pieces"]) if scene=="noise" or i not in removed]
            if scene=="noise":
                for sid in sources[2:]:
                    i = next(i for i,p in enumerate(foreign["pieces"]) if p["source"]==sid)
                    parts.append((None, base/"foreign"/f"{i:03}.png", dict(foreign["pieces"][i], target=False)))
            rng.shuffle(parts)
            mapping = {}
            for j,(i,path,_) in enumerate(parts):
                (folder/"input"/f"{j:03}.png").write_bytes(path.read_bytes())
                if i is not None:
                    mapping[i] = j
            edges = [sorted([mapping[i],mapping[j]]) for i,j in truth["edges"] if i in mapping and j in mapping]
            atomic(folder/"truth.json", dict(truth, pieces=[p for _,_,p in parts], edges=edges,
                   missing=sorted(removed) if scene=="missing" else []))
            tasks.append(folder)
    atomic(root/"tasks.json", [str(p.relative_to(root)) for p in tasks])
    return tasks


def run(folder):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE)
    torch.cuda.reset_peak_memory_stats()
    prepared = rec.find_multiscale(folder/"input")
    _, tiles, candidates = prepared
    truth = read(folder/"truth.json")
    results = {}
    audit = {}
    for name, path in MODELS.items():
        net, ck = rec.load(path, DEVICE)
        record = dict(device=str(DEVICE), weights=rec.model_digest(path), batches=0, patches=0)
        def check(module, args, output):
            if any(x.device != DEVICE for x in (next(module.parameters()), args[0], output)):
                raise RuntimeError("CNN left CUDA")
            record["batches"] += 1
            record["patches"] += len(output)
        net.register_forward_hook(check)
        scored = rec.score_candidates(candidates, net, DEVICE)
        record["sharedBatches"] = record["batches"]
        calibration = load_calibration(path)
        variants = [("default", ["soft", "fusion"])]
        if name == "tuned":
            if calibration is None:
                raise RuntimeError("Missing C calibration")
            variants.extend([("uncalibratedC", ["soft"]), ("width2", ["soft"])])
            if folder.name != "grid":
                variants.append(("seed64", ["fusion"]))
        for variant, methods in variants:
            opts = rec.settings(ck)
            opts.methods = methods
            opts.thresholds = rec.comparison_thresholds(path)
            opts.c_calibration = None if variant == "uncalibratedC" else calibration
            opts.policy["layout_width"] = 2 if variant == "width2" else 0
            if variant == "seed64":
                opts.fusion_options = {"seed": .64}
            out = folder / name / variant
            rec.reconstruct(folder/"input", out, opts, net, DEVICE, ck, prepared, scored=scored)
            for method in methods:
                groups = [g for g in read(out/method/"groups.json") if g["reason"]=="accepted"]
                values, _ = metrics(groups, truth, tiles)
                label = ("C" if method=="soft" else "E") + "-" + name + "-" + variant
                results[label] = dict(f1=values["geometryF1"], position=values["position"],
                                      wrong=len(values["wrongContacts"]), pending=len(values["unused"]),
                                      noise=len(values["distractors"]), full=values["geometricSuccess"])
        torch.cuda.synchronize()
        if not record["sharedBatches"]:
            raise RuntimeError("No CUDA seam inference")
        audit[name] = record
    atomic(folder/"result.json", dict(results=results, audit=audit, peak=torch.cuda.max_memory_allocated(),
                                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    print(folder, {k:round(v["f1"],3) for k,v in results.items()}, flush=True)


def summarize(tasks, root=ROOT):
    rows = []
    audit = []
    for folder in tasks:
        result = read(folder/"result.json")
        pair = folder.parent.name
        scene = folder.name
        truth = read(folder/"truth.json")
        for name, trace in result["audit"].items():
            if trace["device"] != str(DEVICE) or trace["weights"] != rec.model_digest(MODELS[name]):
                raise ValueError(f"Device or checkpoint mismatch in {folder}")
            audit.append(dict(pair=pair, scene=scene, model=name, gpu=result["gpu"],
                              torch=result["torch"], **trace))
        for method, values in result["results"].items():
            rows.append(dict(pair=pair, scene=scene, left=truth["targets"][0], right=truth["targets"][1],
                             method=method, **values))
    totals = []
    for scene in ["all", "grid", "irregular", "mixed", "missing", "noise"]:
        subset = [r for r in rows if scene=="all" or r["scene"]==scene]
        for method in sorted({r["method"] for r in subset}):
            vals = [r for r in subset if r["method"]==method]
            totals.append(dict(scene=scene, method=method, tasks=len(vals),
                               f1=mean(r["f1"] for r in vals), position=mean(r["position"] for r in vals),
                               **{k:sum(r[k] for r in vals) for k in ("wrong","pending","noise","full")}))
    for name, records in [("results", rows), ("summary", totals), ("cuda", audit)]:
        with (root/f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    manifest = ROOT/"tasks.json"
    tasks = [ROOT/p for p in read(manifest)] if manifest.exists() else prepare()
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [p for p in tasks if not (p/"result.json").exists()]))
    summarize(tasks)
