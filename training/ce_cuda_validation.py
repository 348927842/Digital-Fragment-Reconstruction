"""Frozen paired comparison of the default workbench before and after C/E routing."""
from training.ce_cuda_study import DEVICE, MODELS, prepare, summarize
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import torch

from backend import reconstruction as rec
from training.experiments import atomic, metrics, read


ROOT = Path("evaluations/ce-final-1219")
SEED = 191228
PAIRS = 12


def evaluate(folder):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE)
    torch.cuda.reset_peak_memory_stats()
    prepared = rec.find_multiscale(folder/"input")
    _, tiles, candidates = prepared
    model, ck = rec.load(rec.MODEL, DEVICE)
    audit = {}
    results = {}

    def verify(module, args, output):
        if not isinstance(module, rec.Seam):
            return
        if any(t.device != DEVICE for t in (next(module.parameters()), args[0], output)):
            raise RuntimeError("CNN left CUDA")
        name = "original" if module is model else "tuned"
        if name not in audit:
            audit[name] = dict(device=str(DEVICE), weights=rec.model_digest(MODELS[name]),
                               batches=0, patches=0)
        audit[name]["batches"] += 1
        audit[name]["patches"] += len(output)

    truth = read(folder/"truth.json")
    with torch.nn.modules.module.register_module_forward_hook(verify):
        scored = rec.score_candidates(candidates, model, DEVICE)
        for phase in ("before", "after"):
            opts = rec.settings(ck)
            opts.methods = ["soft", "fusion"]
            opts.thresholds = rec.comparison_thresholds(rec.MODEL)
            if phase == "after":
                opts.grid_guard = True
                opts.fusion_base = rec.MODEL
            out = folder/phase
            rec.reconstruct(folder/"input", out, opts, model, DEVICE, ck, prepared, scored=scored)
            timing = read(out/"timing.json")["methods"]
            if phase == "after":
                fusion = timing["fusion"]
                if fusion["irregular"] and ("tuned" not in audit or not fusion.get("comparedModels")):
                    raise RuntimeError("E did not evaluate both checkpoints")
                selected = "tuned" if fusion["model_sha256"] == rec.model_digest(MODELS["tuned"]) else "original"
                if timing["fusion"]["model_sha256"] != rec.model_digest(MODELS[selected]) or selected not in audit:
                    raise RuntimeError("Unexpected E model or missing CUDA inference")
            for key, method in [("C", "soft"), ("E", "fusion")]:
                groups = [g for g in read(out/method/"groups.json") if g["reason"]=="accepted"]
                values, _ = metrics(groups, truth, tiles)
                results[f"{key}-{phase}"] = dict(
                    f1=values["geometryF1"], position=values["position"],
                    wrong=len(values["wrongContacts"]), pending=len(values["unused"]),
                    noise=len(values["distractors"]), full=values["geometricSuccess"],
                    precision=values["geometryPrecision"], recall=values["geometryRecall"])
    torch.cuda.synchronize()
    if "original" not in audit:
        raise RuntimeError("Missing baseline CUDA inference")
    atomic(folder/"result.json", dict(results=results, audit=audit, peak=torch.cuda.max_memory_allocated(),
                                     gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    print(folder, [round(r["f1"], 3) for r in results.values()], flush=True)


if __name__ == "__main__":
    manifest = ROOT/"tasks.json"
    tasks = [ROOT/p for p in read(manifest)] if manifest.exists() else prepare(ROOT, SEED, PAIRS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate, [p for p in tasks if not (p/"result.json").exists()]))
    summarize(tasks, ROOT)
