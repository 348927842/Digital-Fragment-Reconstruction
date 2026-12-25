"""Blind ranking using the seams visible in the final reconstructed layout."""
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from backend.contacts import runs
from backend.matching import _arc_features, trace
from backend.validation import decode_png

QUALITY_VERSION = 8


def fragment_features(tile):
    points = trace(tile)
    bands, normals, valid = _arc_features(tile, points, with_validity=True)
    x, y = np.rint(points).astype(int).T
    bands = np.concatenate((bands, tile[y, x, None, :3]), axis=1)
    return points, normals, bands.astype(np.float32), valid


def inspect_pair(left, right):
    a, na, colors_a, valid_a, tree_a = left
    b, nb, colors_b, valid_b, tree_b = right
    distance, match = tree_b.query(a, distance_upper_bound=5.)
    near = np.flatnonzero(np.isfinite(distance))
    if not len(near):
        return None
    dot = (na[near] * nb[match[near]]).sum(1)
    mutual = tree_a.query(b[match[near]])[1]
    mutual = np.minimum(abs(mutual-near), len(a)-abs(mutual-near)) <= 2
    good = np.zeros(len(a), bool)
    good[near] = (distance[near] <= 3.2) & (dot < -.45) & mutual
    segments = [run for run in runs(good) if len(run) >= 4]
    indices = np.concatenate(segments) if segments else np.empty(0, int)
    other = match[indices]
    valid = (valid_a[indices, :4] & valid_b[other, :4]).all(axis=1)
    ca, cb = colors_a[indices[valid], :4], colors_b[other[valid], :4]
    boundary_agrees = False
    # Extrapolate from the inward bands to the cut. Compare against variations
    # already present on each side so a busy texture alone does not veto.
    if len(ca):
        first_a, first_b = ca[:, :2].mean(1), cb[:, :2].mean(1)
        slope_a, slope_b = first_a-ca[:, 2:4].mean(1), first_b-cb[:, 2:4].mean(1)
        jump = np.abs(first_a-first_b).mean(axis=1)
        variation = (np.abs(slope_a)+np.abs(slope_b)).mean(axis=1)
        conflict = float(np.mean((jump > 24) & (jump > 2*variation + 12)))
        # Intrinsic variation in the cut band, independent of cross-cut color differences.
        texture = float(np.mean(variation))
        if len(ca) >= 6:
            texture += float(np.median(np.abs(first_a[3:]-first_a[:-3]).mean(1)
                                      + np.abs(first_b[3:]-first_b[:-3]).mean(1))) / 2
        # Compare coarse brightness profiles along the longest contiguous run.
        best = max(segments, key=len)
        best = best[(valid_a[best,:4] & valid_b[match[best],:4]).all(axis=1)]
        pa = colors_a[best, :4].mean(axis=(1,2))
        pb = colors_b[match[best], :4].mean(axis=(1,2))
        coarse = np.ones(9)/9
        pa, pb = (np.convolve(p, coarse, 'valid') if len(p)>=9 else p for p in (pa,pb))
        contrast = float(min(pa.std(),pb.std())) if len(pa) else 0.
        correlation = float(np.corrcoef(pa,pb)[0,1]) if contrast > 1e-3 else None
        mismatch = float(np.mean(np.abs(pa-pb))) if len(pa)>=16 else 0.
        if len(best) >= 24:
            # Oblique stripes can align at the cut and diverge across inward bands.
            # Compare the actual contour pixels against the local change inside each piece.
            inside_a = colors_a[best, 0]
            inside_b = colors_b[match[best], 0]
            edge_a = colors_a[best, -1]
            edge_b = colors_b[match[best], -1]
            gray_a, gray_b = edge_a.mean(1), edge_b.mean(1)
            jump = np.abs(edge_a-edge_b).mean()
            interior = (np.abs(edge_a-inside_a).mean() + np.abs(edge_b-inside_b).mean()) / 2
            boundary_agrees = bool(
                min(gray_a.std(), gray_b.std()) >= 12 and jump <= 24
                and jump <= 1.25 * max(4, interior)
                and np.corrcoef(gray_a, gray_b)[0, 1] >= .9
            )
    else:
        conflict = texture = 0.
        contrast = mismatch = 0.
        correlation = None
    same = np.zeros(len(a), bool)
    same[near] = (distance[near] <= 2.5) & (dot > .5) & mutual
    return dict(contact=len(indices), longest=max(map(len, segments), default=0),
                near=len(near), same=max(map(len, runs(same)), default=0),
                valid=int(valid.sum()), texture=texture, conflict=conflict,
                contrast=contrast, correlation=correlation, mismatch=mismatch, boundary_agrees=boundary_agrees,
                gap=float(np.median(distance[indices])) if len(indices) else None)


def overlap_ratio(a, b):
    ax, ay, av = a
    bx, by, bv = b
    x, y = max(ax, bx), max(ay, by)
    r, d = min(ax+av.shape[1], bx+bv.shape[1]), min(ay+av.shape[0], by+bv.shape[0])
    if r <= x or d <= y:
        return 0.
    count = np.count_nonzero(av[y-ay:d-ay, x-ax:r-ax] & bv[y-by:d-by, x-bx:r-bx])
    return float(count / max(1, min(av.sum(), bv.sum())))


def reachable(graph, start, blocked):
    """Connected component with one undirected contact removed."""
    seen = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for other in graph[node] - seen:
            if {node, other} != blocked:
                seen.add(other)
                pending.append(other)
    return seen


def review_layout(seams, geometry, full_rectangle):
    # Check bridges against the finished layout, including contacts formed after a join.
    for seam in seams:
        i, j = seam["pair"]
        seam["bridge_sizes"] = None
        seam["large"] = False
        if seam.get("closed"):
            continue
        blocked = {i, j}
        left = reachable(geometry, i, blocked)
        if j in left:
            continue
        right = reachable(geometry, j, blocked)
        seam["bridge_sizes"] = sorted([len(left), len(right)])
        seam["large"] = min(len(left), len(right)) >= 2
        if seam["large"] and seam["risk"] in ("weak", "uncertain"):
            seam["unsupported_bridge"] = True

    if not full_rectangle or not geometry:
        return
    if len(reachable(geometry, next(iter(geometry)), set())) != len(geometry):
        return
    if any(s["risk"] == "high" or not s.get("closed") for s in seams):
        return
    # Require a distinctive brightness profile even when both sides are locally smooth.
    for seam in seams:
        if (seam["risk"] == "weak" and seam["longest"] >= 24 and seam["valid"] >= 24
                and seam["gap"] <= 1.5 and seam["contrast"] >= 8
                and seam["correlation"] is not None and seam["correlation"] >= .95
                and seam["mismatch"] <= 4 and seam["conflict"] <= .05):
            seam.update(risk="low", reasons=[], corroborated=True)


def boundary_corroborates(data, both_rectangles):
    """A straight cut can cross an oblique stripe within a few pixels."""
    # Include the small spacing left by rasterized, rotated rectangular fragments.
    return (both_rectangles and data["boundary_agrees"]
            and data["gap"] <= 3.0 and data["overlap"] <= .005)


def short_loop(graph, i, j):
    return any(j in graph[k] or bool((graph[k] - {i}) & graph[j])
               for k in graph[i] - {j})


def border_overlap(seam, graph, rasters):
    """Only excuse a thin raster edge supported by an independent path."""
    i, j = seam['pair']
    if not (seam['reasons'] == ['碎片明显重叠'] and seam['overlap'] < .08
            and seam.get('longest', 0) >= 24 and seam.get('valid', 0) >= 24
            and seam['gap'] <= 1.5 and seam['contrast'] >= 8
            and (seam['correlation'] or 0) >= .9 and seam['mismatch'] <= 8
            and seam['conflict'] <= .05 and short_loop(graph, i, j)):
        return False
    cores = []
    for index in (i, j):
        x, y, mask = rasters[index]
        core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if not core.any():
            return False
        cores.append((x, y, core))
    return overlap_ratio(*cores) == 0


def measure(image, poses, tiles, features, merges, *, rectangles=(), workbench=False):
    height, width = image.shape[:2]
    occupied = np.zeros((height, width), bool)
    placed, rasters = {}, {}
    total = 0
    for filename, transform in poses.items():
        index = int(Path(filename).stem)
        matrix = np.asarray(transform, dtype=float)[:2]
        points, normals, bands, valid = features[index]
        points = points @ matrix[:, :2].T + matrix[:, 2]
        placed[index] = points, normals @ matrix[:, :2].T, bands, valid, cKDTree(points)
        x, y = np.maximum(0, np.floor(points.min(axis=0)-2).astype(int))
        r, d = np.minimum([width, height], np.ceil(points.max(axis=0)+3).astype(int))
        offset = matrix.copy()
        offset[:, 2] -= [x, y]
        visible = cv2.warpAffine(tiles[index][:,:,3], offset, (r-x,d-y), flags=cv2.INTER_NEAREST) > 127
        rasters[index] = x, y, visible
        total += int(visible.sum())
        occupied[y:d,x:r] |= visible
    count = int(occupied.sum())
    w, h = cv2.minAreaRect(cv2.findNonZero(occupied.astype(np.uint8)))[1]
    fill = min(1., count / ((w+1)*(h+1)))
    edges = {}
    for i, j in combinations(sorted(placed), 2):
        data = inspect_pair(placed[i], placed[j])
        overlap = overlap_ratio(rasters[i], rasters[j])
        if data is not None or overlap:
            edges[i,j] = dict(data or {}, overlap=overlap)

    # Retain reported joins with poor or missing contact as negative evidence.
    joins = {tuple(sorted(m["bridge"])) for m in merges if placed.keys() >= set(m["bridge"])}

    seams = []
    for pair in sorted(edges.keys() | joins):
        data = edges.get(pair, {})
        contact = data.get('contact', 0)
        overlap = data.get('overlap', 0.)
        if pair not in joins and contact < 8 and overlap < .035 and data.get('same',0) < 12:
            continue
        risk, reasons = 'low', []
        if overlap >= .045:
            reasons.append('碎片明显重叠')
        if data.get('same',0) >= 12:
            reasons.append('连续轮廓同向，几何冲突')
        geometry_conflict = bool(reasons)
        if contact >= 18 and data.get('valid',0) >= 16 and data.get('conflict',0) >= .52:
            reasons.append('接缝色阶跳变明显')
        if data.get('longest',0) >= 24:
            correlation = data.get('correlation')
            profile_conflict = data['mismatch'] >= 36 or (
                data['mismatch'] >= 24 and data['contrast'] >= 8
                and correlation is not None and correlation < .45)
            if profile_conflict:
                if boundary_corroborates(data, all(i in rectangles for i in pair)):
                    data["boundary_corroborated"] = True
                else:
                    reasons.append('沿接缝的明暗结构不连续')
        if reasons:
            risk = 'high'
        elif contact < 16 or data.get('longest',0) < 8 or data.get('valid',0) < 12:
            risk, reasons = 'uncertain', ['有效接触不足']
        elif data.get('texture',0) < 3.5 or data.get('contrast',0) < 3.5:
            risk, reasons = 'weak', ['纹理区分度低']
        seams.append(dict(data, pair=list(pair), risk=risk, reasons=reasons,
                          geometry_conflict=geometry_conflict))
    geometry = {i: set() for i in placed}
    for seam in seams:
        if not seam['geometry_conflict'] and seam.get('longest',0) >= 16:
            i,j = seam['pair']
            geometry[i].add(j)
            geometry[j].add(i)
    # Check all exceptions against the original graph, never against one another.
    if workbench:
        supported = [s for s in seams if s['geometry_conflict'] and border_overlap(s, geometry, rasters)]
        for seam in supported:
            i, j = seam['pair']
            seam.update(risk='low', reasons=[], geometry_conflict=False, border_overlap=True)
            geometry[i].add(j)
            geometry[j].add(i)
    for seam in seams:
        i, j = seam["pair"]
        if j not in geometry[i]:
            continue
        seam["closed"] = short_loop(geometry, i, j)
        if seam["risk"] == "high" and seam["closed"]:
            seam["risk"] = "uncertain"
            seam["reasons"].append("邻近闭环支持几何，纹理冲突待确认")
    review_layout(seams, geometry, len(placed) == len(tiles) and fill >= .995 and total == count)
    return fill, max(0.,1-count/max(total,1)), seams


def recommend(folder, methods):
    from backend.grid import rectangle

    tiles = [decode_png(p.read_bytes()) for p in sorted((folder / 'input').glob('*.png'))]
    features = [fragment_features(tile) for tile in tiles]
    areas = [int(np.count_nonzero(tile[:,:,3] > 127)) for tile in tiles]
    rectangles = {i for i, tile in enumerate(tiles) if rectangle(tile) is not None}
    for method in methods:
        method.pop('quality', None)
        root = folder / 'output' / method['method']
        merges = json.loads((root / 'merges.json').read_bytes())
        layouts = (
            (g["group"], decode_png((root / f"group_{g['group']:03}.png").read_bytes()), g["poses"])
            for g in json.loads((root / "groups.json").read_bytes()) if g["reason"] == "accepted"
        )
        quality = layout_quality(tiles, features, areas, merges, layouts, rectangles=rectangles, workbench=True)
        if quality:
            rank_layout(quality)
            method["quality"] = quality
    # Finish the existing coverage comparison before reviewing local conflicts.
    # Assembly and boundary search call rank_layout directly, never this pass.
    rank_alternatives(methods, areas)
    for method in methods:
        if method.get('quality'):
            review_final_risk(method['quality'], areas)
    return best_low_risk(methods)


def review_final_risk(quality, areas):
    """Remove flagged contacts and verify each affected component independently."""
    seams = quality['seams']
    conflicts = [s for s in seams if s['risk'] == 'high']
    if not conflicts:
        return
    graph = {i: set() for i in range(len(areas))}
    for seam in seams:
        if seam['risk'] == 'low':
            i, j = seam['pair']
            graph[i].add(j)
            graph[j].add(i)

    affected = set()
    severity = 0
    supported = True
    severe = quality['overlap'] >= .05
    for seam in conflicts:
        i, j = seam['pair']
        affected.update((i, j))
        # A suspect bridge cannot be its own witness. Require redundancy
        # on both sides, using only the other low-risk contacts.
        backed = (min(len(graph[i]), len(graph[j])) >= 2
                  and j in reachable(graph, i, set()))
        supported &= backed
        overlap = seam['overlap']
        hard = overlap >= .12 or seam.get('same', 0) >= 48
        severe |= hard
        weight = 3 if hard else 2 if seam['geometry_conflict'] else 1
        severity += weight
        seam.update(independent_support=backed, severity=weight)

    # Area counts each fragment once, even when several seams touch it.
    area_share = sum(areas[i] for i in affected) / max(1, sum(areas))
    rate = len(conflicts) / len(seams)
    severe |= rate >= .25 or area_share >= .5
    penalty = min(.5, .5 * severity / len(seams) + .25 * area_share)
    quality.update(raw_score=quality['score'], risk_penalty=penalty,
                   affected_area=area_share, conflict_rate=rate)
    quality['score'] *= 1 - penalty
    if severe:
        quality['layout_reason'] = '复检发现严重几何冲突或大范围异常'
    elif (not supported or quality['reliable_coverage'] < .8 or quality['fill'] < .8
          or quality['loop_support'] < .75 or any(s.get('unsupported_bridge') for s in seams)):
        quality.update(risk='uncertain', layout_reason='移除异常接缝后，整体拼接证据不足')
    else:
        quality.update(risk='low', layout_reason=(
            f'复检发现 {len(conflicts)} 处局部风险，其他接缝支持整体布局，'
            f'已扣 {(quality["raw_score"] - quality["score"]) * 100:.1f} 分'))


def rank_alternatives(methods, areas):
    """Do not assume that disconnected outputs belong to the same source."""
    qualities = [m['quality'] for m in methods if m.get('quality')]
    parts = [q.pop('_components', []) for q in qualities]
    # Freeze witnesses before adjusting any scores, so order cannot affect ranking.
    witnesses = [(ids, q['reliable_coverage']) for q, groups in zip(qualities, parts)
                 if q['risk'] == 'low' and q['loop_support'] >= .9
                 for ids, fill in groups if fill >= .9 and ids]
    for q, groups in zip(qualities, parts):
        loss = 0
        for connected, coverage in witnesses:
            # A method that drops more reliable area elsewhere cannot establish
            # that the competing reconstruction is less complete overall.
            if coverage < q['reliable_coverage']:
                continue
            # Keep the main region at full weight. Secondary regions still
            # contribute in proportion to their fill, even in a mixed batch.
            fragments = sorted((sum(areas[i] for i in ids), fill)
                               for ids, fill in groups if ids and ids <= connected)
            if len(fragments) > 1:
                # Overlapping witnesses must not penalize the same split twice.
                loss = max(loss, sum(area * (1 - fill) for area, fill in fragments[:-1]))
        if loss:
            q['unadjusted_coverage'] = q['reliable_coverage']
            q['reliable_coverage'] = max(0., q['reliable_coverage'] - loss / max(1, sum(areas)))
            if q['risk'] == 'low' and q['reliable_coverage'] < .42:
                q['risk'] = 'uncertain'
            rank_layout(q)
    return best_low_risk(methods)


def layout_quality(tiles, features, areas, merges, layouts, *, rectangles=(), workbench=False):
    used, parts = 0, []
    sums = np.zeros(2)
    seams = []
    for number, image, poses in layouts:
        fill, overlap, contacts = measure(image, poses, tiles, features, merges,
                                         rectangles=rectangles, workbench=workbench)
        seams.extend(dict(s, group=number) for s in contacts)
        sums += len(poses)*np.array([fill, overlap])
        used += len(poses)
        parts.append((reliable_component(contacts, poses), fill))
    if used:
        fill, overlap = map(float, sums/used)
        usage = used / len(tiles)
        reliable = sum(areas[i] for ids, _ in parts for i in ids)
        coverage = reliable / max(1,sum(areas))
        risk = 'high' if any(s['risk']=='high' for s in seams) else (
            'low' if coverage >= .42 and not any(s.get('unsupported_bridge') for s in seams)
            else 'uncertain')
        quality = dict(fill=fill, overlap=overlap, usage=usage,
                       reliable_coverage=coverage, risk=risk, seams=seams)
        if workbench:
            quality['_components'] = parts
        return quality


def rank_layout(quality):
    """Score complete workbench alternatives, independently of the E checkpoint choice."""
    quality["version"] = QUALITY_VERSION
    contacts = [s for s in quality["seams"] if "closed" in s]
    support = sum(s["closed"] for s in contacts) / max(1, len(contacts))
    quality["loop_support"] = support
    # Bound both penalties so a missing piece or a narrow strip can still contribute.
    compactness = (1 + quality["fill"]) / 2
    consistency = (1 + support) / 2
    quality["score"] = quality["reliable_coverage"] * compactness * consistency * (1 - quality["overlap"])
    if quality["risk"] == "low" and quality["fill"] < .5 and not support:
        quality["risk"] = "uncertain"
        quality["layout_reason"] = "矩形填充不足一半，有效接缝未形成闭环"


def fallback_key(method):
    """For preview only, prefer incomplete evidence without known conflicts."""
    q = method.get('quality', {})
    return q.get('risk') == 'uncertain' and 'risk_penalty' not in q, q.get('score', 0.)


def best_low_risk(methods):
    return max((m for m in methods if m.get('quality',{}).get('risk')=='low'),
               key=lambda m: (m['quality'].get('score', m['quality']['reliable_coverage']),
                              m['quality']['reliable_coverage'],m['quality']['usage'],
                              m['quality']['fill']), default=None)


def reliable_component(seams, poses):
    components = {int(Path(name).stem): {int(Path(name).stem)} for name in poses}
    for seam in seams:
        if seam['risk'] != 'low':
            continue
        i, j = seam['pair']
        union = components[i] | components[j]
        for index in union:
            components[index] = union
    largest = max(components.values(), key=len)
    return largest if len(largest) >= 3 else set()
