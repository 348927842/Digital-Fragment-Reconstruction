"""Offline geometry audit. No dependency from reconstruction into this module."""

from itertools import combinations
import cv2
import numpy as np
from backend.reconstruction import residual

K = np.ones((3, 3), np.uint8)


def outlines(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [
        cv2.approxPolyDP(c, 0.65, True).reshape(-1, 2).tolist()
        for c in contours
        if len(c) > 1
    ]


def layout(groups, states, truth, tiles, match, correct, used, accepted, bad):
    meta = truth["pieces"]
    target = {i for i, p in enumerate(meta) if p["target"]}
    expected = {tuple(sorted(e)) for e in truth["edges"] if set(e) <= target}
    found = set()
    good = set()
    layers = []
    owners = {}
    size = truth.get("scale", 1)
    # Keep the historical pose tolerance at 224. One raster cell plus rotation rounding.
    radius = max(1, round(2 * size))
    length = max(4, round(8 * size))
    max_overlap = 0
    for row, g in zip(groups, states):
        if not g:
            continue
        corners = np.vstack(
            [
                np.array(
                    [
                        [0, 0, 1],
                        [0, t.shape[0], 1],
                        [t.shape[1], 0, 1],
                        [t.shape[1], t.shape[0], 1],
                    ]
                )
                @ g[i].T
                for i in g
                for t in [tiles[i]]
            ]
        )
        w, h = np.ceil(corners[:, :2].max(axis=0)).astype(int) + 1
        w, h = max(1, int(w)), max(1, int(h))
        layer = dict(
            group=row.get("group", len(layers)),
            width=w,
            height=h,
            pieces=[],
            contacts=[],
        )
        layers.append(layer)
        masks = {}
        borders = {}
        near = {}
        for i, M in g.items():
            mask = cv2.warpAffine(
                (tiles[i][:, :, 3] > 127).astype("uint8"),
                M[:2],
                (w, h),
                flags=cv2.INTER_NEAREST,
            )
            masks[i] = mask
            borders[i] = mask - cv2.erode(
                mask, K, borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            near[i] = cv2.dilate(borders[i], K, iterations=radius)
            y, x = np.where(mask)
            layer["pieces"].append(
                dict(
                    id=i,
                    x=int(x.mean()) if len(x) else 0,
                    y=int(y.mean()) if len(y) else 0,
                    noise=i not in target,
                    outline=outlines(mask) if i not in target else [],
                )
            )
            owners[i] = (layer, g[i])
        scores = {tuple(sorted([a, b])): score for a, b, score in row["seams"]}
        for i, j in combinations(sorted(g), 2):
            a, b = masks[i], masks[j]
            penetration = cv2.erode(a, K) & cv2.erode(b, K)
            max_overlap = max(
                max_overlap,
                float(penetration.sum()) / max(1, min(int(a.sum()), int(b.sum()))),
            )
            band = borders[i] & near[j]
            if min(int(band.sum()), int((borders[j] & near[i]).sum())) < length:
                continue
            edge = (i, j)
            found.add(edge)
            err = float(
                residual(
                    np.array(meta[i]["pose"]) @ np.linalg.inv(g[i]) @ g[j],
                    np.array(meta[j]["pose"]),
                    tiles[j],
                )
            )
            ok = edge in expected and err < 7 * size
            if ok:
                good.add(edge)
            score = scores.get(edge)
            layer["contacts"].append(
                dict(
                    pair=edge,
                    ok=ok,
                    score=score,
                    low=score is None or score < 0,
                    residual=err if meta[i]["source"] == meta[j]["source"] else None,
                    paths=outlines(cv2.dilate(band, K)),
                )
            )
    # Project both sides of missing boundaries into their respective output frames.
    for i, j in sorted(expected - found):
        for a, b in ((i, j), (j, i)):
            if a not in owners:
                continue
            layer, M = owners[a]
            other = np.linalg.inv(np.array(meta[a]["pose"])) @ np.array(meta[b]["pose"])
            wh = tiles[a].shape[1::-1]
            mask = (tiles[a][:, :, 3] > 127).astype("uint8")
            adjacent = cv2.warpAffine(
                (tiles[b][:, :, 3] > 127).astype("uint8"),
                other[:2],
                wh,
                flags=cv2.INTER_NEAREST,
            )
            side = (mask - cv2.erode(mask, K)) & cv2.dilate(
                adjacent, K, iterations=radius
            )
            band = cv2.warpAffine(
                side, M[:2], (layer["width"], layer["height"]), flags=cv2.INTER_NEAREST
            )
            layer["contacts"].append(
                dict(pair=[i, j], missing=True, paths=outlines(cv2.dilate(band, K)))
            )
    pure = len(match) == len(groups) == len(truth["targets"]) and all(
        all(meta[i]["source"] == match[k] for i in g) for k, g in enumerate(states)
    )
    unique = sum(map(len, states)) == len(used)
    full = (
        pure
        and unique
        and not accepted
        and not truth["missing"]
        and correct == target
        and max_overlap <= 0.012
    )
    recovered = sum(meta[i]["area"] for i in correct) / max(
        1, sum(meta[i]["area"] for i in target)
    )
    f = 2 * len(good) / max(1, len(expected) + len(found))
    return dict(
        geometricSuccess=int(full),
        strictAdjacency=int(full and good == found == expected),
        practicalSuccess=int(
            pure
            and unique
            and not accepted
            and recovered >= 0.95
            and f >= 0.90
            and max_overlap <= 0.012
        ),
        recoverableArea=recovered,
        geometryPrecision=len(good) / max(1, len(found)),
        geometryRecall=len(good) / max(1, len(expected)),
        geometryF1=f,
        maximumCoreOverlap=max_overlap,
        unused=sorted(set(range(len(meta))) - used),
        missingContacts=sorted(expected - found),
        wrongContacts=sorted(found - good),
        layers=layers,
    )


def audit(feedback, result, truth, tiles, cands, scores, threshold, opts):
    """Score serialized layouts only after the production search has returned."""
    from backend.reconstruction import describe_group
    from training.experiments import metrics

    cache = {}

    def evaluate(layout):
        key = str(layout)
        if key in cache:
            return cache[key]
        groups = []
        for state in layout:
            g = {int(i): np.array(M) for i, M in state.items()}
            _, shift, _, seams, reason = describe_group(
                g, tiles, cands, scores, threshold, opts
            )
            if reason != "accepted":
                continue
            groups.append(
                dict(
                    poses={f"{i}.png": (shift @ M).tolist() for i, M in g.items()},
                    seams=[[a, b, float(v)] for (a, b), v in seams.items()],
                )
            )
        m, _ = metrics(groups, truth, tiles)
        cache[key] = {
            k: m[k]
            for k in (
                "geometryF1",
                "f1",
                "position",
                "area",
                "geometricSuccess",
                "geometryRecall",
            )
        }
        return cache[key]

    base = evaluate(feedback["initial"])
    best = base["geometryF1"]
    maxRecall = base["geometryRecall"]
    for entry in feedback["trace"]:
        row = evaluate(entry["layout"])
        entry["offline"] = row
        best = max(best, row["geometryF1"])
        maxRecall = max(maxRecall, row["geometryRecall"])
    n = feedback["attempts"]
    feedback.update(
        baseline=base,
        oracleCandidateRecall=maxRecall,
        oracleBestF1=best,
        oracleGain=best - base["geometryF1"],
        actualGain=result["geometryF1"] - base["geometryF1"],
        acceptanceRate=feedback["accepted"] / n if n else None,
    )
