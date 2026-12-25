"""Development-only, reproducible parameter search. No deployment changes."""

import argparse, itertools, random, json
from pathlib import Path
from training.experiments import HOME, DEFAULT, Config, atomic, run, read


def search(output, grid, count, seed, trials, restore=None):
    if not set(grid) <= DEFAULT.keys():
        raise ValueError("未知参数")
    output.mkdir(parents=True, exist_ok=False)
    base = read(restore)["params"] if restore else DEFAULT.copy()
    atomic(output / "baseline.json", dict(params=base))
    rng = random.Random(seed)
    combos = list(itertools.product(*grid.values()))
    if trials:
        combos = rng.sample(combos, min(trials, len(combos)))
    records = []
    for n, values in enumerate(combos):
        params = {**base, **dict(zip(grid, values))}
        task = HOME / (output.name + "_" + str(n))
        task.mkdir(parents=True, exist_ok=False)
        cfg = Config(
            count=count,
            seed=seed,
            split="dev",
            save=False,
            downstream=bool(
                set(grid)
                & {
                    "conf",
                    "match",
                    "support",
                    "alignment",
                    "single",
                    "duplicate",
                    "conflict",
                }
            ),
        )
        atomic(task / "config.json", cfg.model_dump())
        run(task, params)
        rows = [read(f) for f in task.glob("*/result.json")]
        if any(
            "error" in r or r["methods"]["D"]["feedback"]["status"] != "ok"
            for r in rows
        ):
            continue
        scores = [
            (v["f1"] + v["area"] + v.get("yoloF", 0)) / (3 if cfg.downstream else 2)
            for r in rows
            for v in r["methods"].values()
        ]
        records.append(
            dict(task=task.name, params=params, score=sum(scores) / len(scores))
        )
        atomic(output / "trials.json", records)
        atomic(output / "best.json", max(records, key=lambda r: r["score"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=json.loads, default={"semantic": [0.5, 1, 2]})
    parser.add_argument("--seed", type=int, default=9137)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--random", type=int, default=0)
    parser.add_argument("--restore", type=Path)
    args = parser.parse_args()
    search(args.output, args.grid, args.count, args.seed, args.random, args.restore)
