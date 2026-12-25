"""Aggregate immutable experiment records. No inference or parameter selection."""

import json
from collections import Counter
from statistics import mean
from training.experiments import HOME, read
from training.coco import ROOT


def samples(name):
    root = HOME / name
    status = read(root / "status.json")
    if status["state"] != "done" or status["failed"]:
        raise ValueError(name)
    return [read(root / str(i) / "result.json") for i in range(status["total"])]


def summarize(name):
    rows = samples(name)
    stats = {}
    for m in rows[0]["methods"]:
        r = [x["methods"][m] for x in rows]
        assert all(v["feedback"].get("status") != "fallback" for v in r)
        stats[m] = {
            k: mean(v[k] for v in r)
            for k in [
                "precision",
                "recall",
                "f1",
                "position",
                "area",
                "legacyStrict",
                "geometricSuccess",
                "strictAdjacency",
                "practicalSuccess",
                "geometryPrecision",
                "geometryRecall",
                "geometryF1",
                "recoverableArea",
                "seconds",
            ]
        }
        if m == "D":
            fb = [v["feedback"] for v in r]
            attempts = sum(v["attempts"] for v in fb)
            accepted = sum(v["accepted"] for v in fb)
            traces = [
                e
                for i in range(len(rows))
                for e in read(HOME / name / str(i) / "diagnostics.json")["trace"]
            ]
            stats[m].update(
                attempts=attempts,
                accepted=accepted,
                acceptanceRate=accepted / attempts if attempts else None,
                rejected=Counter(r["reason"] for r in traces if not r["accepted"]),
                budgetCases=sum(v["budget"] for v in fb),
                positiveScore=sum(t["delta"]["total"] > 0 for t in traces),
                operations=Counter(t["operation"] for t in traces),
                improved=sum(v["actualGain"] > 0 for v in fb),
                worsened=sum(v["actualGain"] < 0 for v in fb),
                oracleCases=sum(v["oracleGain"] > 0 for v in fb),
                **{
                    k: mean(v[k] for v in fb)
                    for k in [
                        "oracleCandidateRecall",
                        "oracleBestF1",
                        "oracleGain",
                        "actualGain",
                    ]
                }
            )
    return dict(
        stats=stats,
        seconds=read(HOME / name / "status.json")["elapsed"],
        **resources(rows)
    )


def resources(rows):
    return dict(
        peakRAMMiB=max(r["peakRAM"] for r in rows) / 2**20,
        torchPeakMiB=(
            max(r["peakGPU"] for r in rows) / 2**20
            if all(r["peakGPU"] for r in rows)
            else None
        ),
        maxSampledBoardMiB=max(
            (r["gpuSnapshot"].get("usedMiB", 0) for r in rows), default=0
        )
        or None,
    )


def resolution(name):
    rows = samples(name)
    results = [r["methods"]["C"] for r in rows]
    stages = {}
    for i in range(4):
        stage = [r["stages"][i] for r in results]
        bands = []
        for j in range(3):
            total = sum(r["sizeCounts"][j] for r in stage)
            hits = sum((r["sizeRecall"][j] or 0) * r["sizeCounts"][j] for r in stage)
            bands.append(dict(n=total, recall=hits / total if total else None))
        stages["R" + str(i)] = dict(
            sizes=bands,
            **{
                k: mean(v[k] for v in stage)
                for k in ["precision", "recall", "f1", "cosine", "inference"]
            }
        )
    losses = {
        key: [mean(r["loss"][key][i] for r in results) for i in range(4)]
        for key in results[0]["loss"]
    }
    return dict(
        ids=[r["ids"][0] for r in rows],
        stages=stages,
        loss=losses,
        **resources(rows),
        meanReconstructionSeconds=mean(
            sum(v[k] for k in ["candidates", "scoring", "assembly", "semantic"])
            for v in results
        )
    )


if __name__ == "__main__":
    old = samples("quick10")
    for a, b in zip(old, samples("contact10")):
        assert a["ids"] == b["ids"]
        for m in "ABCD":
            for metric in ("precision", "recall", "f1", "area", "position", "success"):
                assert a["methods"][m][metric] == b["methods"][m][metric], (
                    a["ids"],
                    m,
                    metric,
                )
    records = {
        key: summarize(key)
        for key in [
            "contact10",
            "localD0",
            "localD1",
            "localD2",
            "guardedD0",
            "guardedD1",
            "guardedD2",
            "gpuQuick10",
        ]
    }
    for prefix in ("sizes", "gpuSizes"):
        records[prefix] = {
            p: resolution(prefix + p)
            for p in ["224square", "224fit", "320fit", "448fit", "512fit", "640fit"]
        }
    (ROOT / "docs/layout-results.json").write_text(
        json.dumps(records, indent=2), "utf8"
    )
