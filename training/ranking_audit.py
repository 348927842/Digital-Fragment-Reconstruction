"""Audit workbench recommendation on frozen COCO final samples."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import random

import cv2
import torch
from backend import reconstruction as rec
from backend.selection import recommend
from backend.validation import decode_png
from training.coco import index
from training.experiments import Config, atomic, generate, metrics, read

ROOT = Path("evaluations/ranking-holdout-1219")
SEED = 191230
METHODS = (*rec.METHODS, "fusion")


def prepare(root=ROOT, seed=SEED, per_scene=4, extra_exclusions=()):
    data = index()
    excluded = set()
    previous = ["ranking-1219/four", "ce-final-1219", "ce-validation-1219", "ce-cuda-1219",
                "experiments", "robustness/final", "c-calibration", *extra_exclusions]
    for folder in previous:
        for path in (Path("evaluations") / folder).rglob("truth.json"):
            truth = read(path)
            excluded.update(p["source"] for p in truth.get("pieces", []))
    excluded.update({1818, 10995, 28449})
    pool = sorted(row["id"] for row in data["rows"].values()
                  if row["split"] == "final" and row["id"] not in excluded and "bytes" in row)
    sample = iter(random.Random(seed).sample(pool, 9 * per_scene))
    cases = []
    for scene in ("grid", "irregular", "mixed", "mixed-stress"):
        for number in range(per_scene):
            stress = scene == "mixed-stress"
            sources = 2 if scene.startswith("mixed") else 1
            config = Config(sources=sources, grid=scene == "grid", mixed=sources == 2,
                            missing=2/9 if stress else 0, noise=3/9 if stress else 0,
                            device="cuda", split="final", downstream=False)
            if scene == "irregular":
                config = SimpleNamespace(**{**config.model_dump(), "pieces": 12})
            ids = [next(sample) for _ in range(sources + (3 if stress else 0))]
            case = root / f"{scene}-{number}"
            truth, _ = generate(case/"input", ids, config, seed+len(cases), data)
            atomic(case/"truth.json", truth)
            cases.append(case.name)
    atomic(root/"tasks.json", cases)
    return cases


def audit(name, root=ROOT):
    path = root/name
    if (path/"result.json").exists():
        return read(path/"result.json")
    cv2.setNumThreads(1)
    batches = 0

    def check(module, args, output):
        nonlocal batches
        if isinstance(module, rec.Seam):
            assert all(t.device.type == "cuda" for t in (next(module.parameters()), args[0], output))
            batches += 1

    with torch.nn.modules.module.register_module_forward_hook(check):
        rec.run(path/"input", path/"output", choice="cuda", compare=True, fusion=True)
    assert batches > 0
    candidates = [{"method": method} for method in METHODS]
    winner = recommend(path, candidates)
    old = max((m for m in candidates if m.get("quality", {}).get("risk") == "low"
               or m.get("quality", {}).get("layout_reason")), default=None,
              key=lambda m: tuple(m["quality"][k] for k in ("reliable_coverage", "usage", "fill")))
    tiles = [decode_png(f.read_bytes()) for f in sorted((path/"input").glob("*.png"))]
    truth = read(path/"truth.json")
    for row in candidates:
        groups = [g for g in read(path/"output"/row["method"]/"groups.json") if g["reason"] == "accepted"]
        values, _ = metrics(groups, truth, tiles)
        row.update(f1=values["geometryF1"], position=values["position"],
                   wrong=values["wrongContacts"], pending=len(values["unused"]), groups=len(groups))
    result = dict(case=name, targets=truth["targets"], cuda_batches=batches,
                  selected=winner["method"] if winner else None, old=old["method"] if old else None,
                  methods=candidates)
    atomic(path/"result.json", result)
    print(name, result["selected"], [(r["method"], round(r["f1"], 3)) for r in candidates], flush=True)
    return result


if __name__ == "__main__":
    from argparse import ArgumentParser
    from functools import partial

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--per-scene", type=int, default=4)
    args = parser.parse_args()
    tasks = args.output/"tasks.json"
    exclusions = (ROOT.name,) if args.output != ROOT else ()
    cases = read(tasks) if tasks.exists() else prepare(args.output, args.seed, args.per_scene, exclusions)
    with ProcessPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(partial(audit, root=args.output), cases))
    atomic(args.output/"results.json", results)
