"""Paired offline controls. Ground-truth poses are applied only after all reconstructions."""

from time import perf_counter
import numpy as np
import cv2
from training.coco import load_pixels,path_for


def resize(source, c):
    h, w = source.shape[:2]
    wh = (
        (c.side, c.side)
        if not c.aspect
        else tuple(max(1, round(t * c.side / max(w, h))) for t in (w, h))
    )
    return cv2.resize(source, wh, interpolation=cv2.INTER_AREA)


def controls(c, data, truth, tiles, refs):
    from training.experiments import recognize

    result = []
    for sid in truth["targets"]:
        source = load_pixels(path_for(data, sid))
        resized = resize(source, c)
        h, w = resized.shape[:2]
        restored = np.zeros((h, w, 4), np.uint8)
        for p, t in zip(truth["pieces"], tiles):
            if p["source"] != sid:
                continue
            part = cv2.warpAffine(
                t, np.asarray(p["pose"])[:2], (w, h), flags=cv2.INTER_NEAREST
            )
            mask = part[:, :, 3] > 127
            restored[mask] = part[mask]
        result.append(
            [
                refs[sid],
                recognize(cv2.cvtColor(resized, cv2.COLOR_BGR2BGRA)),
                recognize(restored),
            ]
        )
    return result


def stages(controls, truth, result, match, data):
    from training.experiments import category_ids

    names = category_ids(data["summary"]["categories"])
    ids = truth["targets"]
    rows = []
    for stage in range(4):
        hits = pred = total = 0
        similarity = 0.0
        seconds = 0.0
        bands = [[], [], []]
        reports = (
            [item[stage][0] for item in controls] if stage < 3 else result["reports"]
        )
        predictions = [
            {names[obj["label"]] for obj in report["yolo"]["value"] or []}
            for report in reports
        ]
        pred = sum(map(len, predictions))
        seconds = sum(sum(r[m]["seconds"] for m in r) for r in reports)
        for i, s in enumerate(ids):
            gt = truth["annotations"][s]
            expected = {b[0] for b in gt}
            matched = (
                next((k for k, t in match.items() if t == s), None) if stage == 3 else i
            )
            guess = predictions[matched] if matched is not None else set()
            hits += len(guess & expected)
            total += len(expected)
            for band in range(3):
                subset = {
                    cat
                    for cat, x, y, w, h in gt
                    if int(w * h >= 32**2) + int(w * h >= 96**2) == band
                }
                bands[band].extend(int(k in guess) for k in subset)
            if stage < 3:
                ref, emb = controls[i][0][1], controls[i][stage][1]
                if ref is not None and emb is not None:
                    similarity += float((ref @ emb.T).max())
        rows.append(
            dict(
                stage=f"R{stage}",
                precision=hits / max(1, pred),
                recall=hits / max(1, total),
                f1=2 * hits / max(1, pred + total),
                cosine=result["cosine"] if stage == 3 else similarity / len(ids),
                inference=seconds,
                sizeRecall=[sum(a) / len(a) if a else None for a in bands],
                sizeCounts=list(map(len, bands)),
            )
        )
    return dict(
        stages=rows,
        loss={
            k: [rows[a][k] - rows[b][k] for a, b in [(0, 1), (1, 2), (2, 3), (0, 3)]]
            for k in ["precision", "recall", "f1", "cosine"]
        },
    )
