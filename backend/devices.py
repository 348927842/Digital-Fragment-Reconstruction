"""Shared process policy. Experiments run in their own worker process."""

import os, sys, subprocess, platform, json
from importlib import metadata
from functools import lru_cache
import torch


def policy(choice="auto"):
    name = os.getenv("CV_DEVICE", "auto") if choice == "auto" else choice
    if name not in ("auto", "cuda", "cpu"):
        raise ValueError("CV_DEVICE must be auto/cuda/cpu")
    return name


def enabled(name, choice="auto"):
    if policy(choice) == "cpu" or not torch.cuda.is_available():
        return False
    if name in ("cnn", "yolo"):
        return True
    import onnxruntime as ort

    return "CUDAExecutionProvider" in ort.get_available_providers()


def memory():
    def query(kind, fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-" + kind + "=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).splitlines()

    try:
        name, total, used, free = query(
            "gpu", "name,memory.total,memory.used,memory.free"
        )[0].split(", ")
        process = None
        for line in query("compute-apps", "pid,used_gpu_memory"):
            pid, size = line.split(", ")
            if pid == str(os.getpid()) and size.isdigit():
                process = int(size)
        return dict(
            name=name,
            totalMiB=int(total),
            usedMiB=int(used),
            freeMiB=int(free),
            processMiB=process,
        )
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


@lru_cache(maxsize=1)
def hardware():
    import onnxruntime as ort

    packages = {}
    for name in [
        "torch",
        "torchvision",
        "ultralytics",
        "onnxruntime",
        "onnxruntime-gpu",
        "rapidocr-onnxruntime",
        "opencv-python",
        "fastapi",
    ]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    cuda = torch.cuda.is_available()
    return dict(
        ortVersion=ort.__version__,
        dualOrtDistributions=bool(
            packages["onnxruntime"] and packages["onnxruntime-gpu"]
        ),
        python=sys.executable,
        version=platform.python_version(),
        torch=str(torch.__version__),
        packages=packages,
        cuda=cuda,
        cudaBuild=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name() if cuda else None,
        memory=torch.cuda.mem_get_info() if cuda else None,
        providers=ort.get_available_providers(),
        ortFile=ort.__file__,
        physical=memory(),
        policy=policy(),
    )


def probe():
    # Diagnostic process only: collect executed node providers, not just registered EPs.
    import onnxruntime as ort
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from collections import Counter
    from unittest.mock import patch

    profiles = []
    sessions = []
    with TemporaryDirectory() as tmp:

        class Profiled(ort.InferenceSession):
            def __init__(self, path, sess_options=None, **kwargs):
                opts = sess_options or ort.SessionOptions()
                opts.enable_profiling = True
                opts.profile_file_prefix = str(Path(tmp) / str(len(sessions)))
                super().__init__(path, opts, **kwargs)
                sessions.append((Path(path).name, self))

        with patch.object(ort, "InferenceSession", Profiled):
            result = infer()
        for name, session in sessions:
            events = json.loads(Path(session.end_profiling()).read_bytes())
            providers = Counter(
                e["args"]["provider"]
                for e in events
                if e.get("args", {}).get("provider")
            )
            profiles.append(dict(model=name, nodes=providers))
    return dict(**result, profiles=profiles)


def infer():
    import cv2, numpy as np
    from backend import vision, reconstruction as rec
    from backend.feedback import encoder
    from training.coco import index, path_for

    data = index()
    image = cv2.cvtColor(cv2.imread(str(path_for(data, 481159))), cv2.COLOR_BGR2BGRA)
    results = vision.recognize(image, "auto")["results"]
    poster = cv2.cvtColor(
        cv2.imread(str(rec.ROOT / "docs/vision-poster.png")), cv2.COLOR_BGR2BGRA
    )
    results["poster"] = vision.recognize(poster, "ocr")["results"]["ocr"]
    model, _ = rec.load(rec.MODEL, torch.device("cuda" if enabled("cnn") else "cpu"))
    with torch.inference_mode():
        y = model(
            torch.as_tensor(
                cv2.resize(image[:, :, :3], (24, 16)),
                device=next(model.parameters()).device,
            )
            .permute(2, 0, 1)[None]
            .float()
            / 255
        )
    encode = encoder()
    embedding = encode([image])
    return dict(
        environment=hardware(),
        models=results,
        cnn=dict(device=str(y.device), logit=y.item()),
        feedback=dict(device=encode.device, shape=embedding.shape),
        after=memory(),
        torchPeak=(
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        ),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            probe() if "--infer" in sys.argv else hardware(),
            ensure_ascii=False,
            indent=2,
        )
    )
