"""Reproduce the historical run without writing to it. Development split only."""

from training.experiments import HOME, Config, plan, index, atomic, read, run
from pathlib import Path
import argparse


def execute(name, **kwargs):
    c = Config(**{**read(HOME / "quick10/config.json"), **kwargs})
    jobs = plan(index(), c)
    assert c.split == "dev"
    for i, ids in enumerate(jobs):
        if ids != read(HOME / "quick10" / str(i) / "result.json")["ids"]:
            raise ValueError("ID mismatch")
    dest = HOME / name
    dest.mkdir(exist_ok=True)
    if (dest / "config.json").exists():
        if Config(**read(dest / "config.json")) != c:
            raise ValueError("Config mismatch")
    else:
        atomic(dest / "config.json", c.model_dump())
    run(dest)
    for i in range(c.count):
        if read(dest / str(i) / "result.json").get("error"):
            raise RuntimeError(name)
        if c.side == 224 and not c.aspect:
            old = HOME / "quick10" / str(i)
            for k in ["pieces", "edges", "targets"]:
                assert (
                    read(dest / str(i) / "truth.json")[k] == read(old / "truth.json")[k]
                )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["baseline", "ablation", "resolution", "guarded", "sizes", "gpuSizes"],
    )
    a = parser.parse_args()
    if a.stage == "baseline":
        execute("contact10", mode="legacy", device="cpu")
    if a.stage in ("ablation", "guarded"):
        for mode in ("D0", "D1", "D2"):
            execute(
                ("guarded" if a.stage == "guarded" else "local") + mode,
                mode=mode,
                coverageGuard=a.stage == "guarded",
                device="cpu",
                downstream=False,
                methods=["C", "D"],
            )
    if a.stage in ("resolution", "sizes", "gpuSizes"):
        for side, aspect in [(224, False)] + [
            (x, True) for x in (224, 320, 448, 512, 640)
        ]:
            execute(
                a.stage + str(side) + ("fit" if aspect else "square"),
                count=2 if a.stage == "resolution" else 5,
                side=side,
                aspect=aspect,
                methods=["C"],
                device="cuda" if a.stage == "gpuSizes" else "cpu",
                propagation=True,
            )
