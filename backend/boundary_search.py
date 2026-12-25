"""Supplementary retrieval on exposed contours of first-pass components."""
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from backend.matching import trace, _arc_features, windows, descriptor, _extend, arc_quality
from backend.reconstruction import project


def exposed_contours(contours, groups):
    exposed = {}
    for group in groups:
        world = {i: project(pose, contours[i]) for i, pose in group.items()}
        for i, points in world.items():
            others = [v for j, v in world.items() if j != i]
            exposed[i] = (cKDTree(np.vstack(others)).query(points)[0] > 3
                          if others else np.ones(len(points), bool))
    return exposed


def probes(contours, bands, visible, length):
    """Bidirectional nearest windows, with a separate budget per exposed arc."""
    trees = {}
    for i, mask in visible.items():
        points = contours[i]
        centers = np.arange(0, len(points), 3) + length // 2
        offsets = np.linspace(-length//2, length//2, 8).astype(int)
        samples = (centers[:, None] + offsets) % len(points)
        active = mask[centers % len(points)] & (mask[samples].sum(1) >= 6)
        if not active.any():
            continue
        shape = windows(points, length)[active]
        colors = bands[i][samples[active], :2].mean(2)
        def features(w, col):
            return cKDTree(np.c_[descriptor(w)/np.sqrt(24), col.reshape(len(w), -1)/20])
        trees[i] = centers[active], features(shape, colors), features(shape[:, ::-1], colors[:, ::-1])
    return trees


def nearest(left, right):
    centers, forward, _ = left
    targets, _, reverse = right
    distance, indices = reverse.query(forward.data)
    used = set()
    for k in np.argsort(distance):
        zone = centers[k] // 18
        if zone in used:
            continue
        used.add(zone)
        yield int(centers[k]), int(targets[indices[k]])
        if len(used) >= 6:
            break


def retrieve(tiles, groups, previous):
    """Return a new list only. Never re-rank or evict a first-pass candidate."""
    owners = {i: k for k, g in enumerate(groups) for i in g}
    contours = [trace(t) for t in tiles]
    bands, normals, validity = zip(*[_arc_features(t, c, True) for t, c in zip(tiles, contours)])
    visible = exposed_contours(contours, groups)
    known = defaultdict(list)
    for c in previous:
        known[c['i'], c['j']].append(c['T'])
    pool = defaultdict(list)
    for length in (12, 22, 40):
        trees = probes(contours, bands, visible, length)
        for i in sorted(trees):
            for j in sorted(trees):
                if i >= j or owners[i] == owners[j]:
                    continue
                starts = dict.fromkeys(nearest(trees[i], trees[j]))
                starts.update(dict.fromkeys((u,v) for v,u in nearest(trees[j], trees[i])))
                for u, v in starts:
                    c = _extend(i, j, u, v, length, contours, bands, normals, validity)
                    if c is None or c['length'] < 16 or c['error'] > 1.5:
                        continue
                    if any(visible[idx][arc].mean() < .65 for idx,arc in zip((i,j), c['arc'])):
                        continue
                    pool[i,j].append(c)
    extra = []
    for pair, options in pool.items():
        h,w = tiles[pair[1]].shape[:2]
        corners = np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]])
        saved = [corners @ np.asarray(t)[:2].T for t in known[pair]]
        count = 0
        for c in sorted(options, key=lambda v: v['shape'] + v['pixel']/32):
            pose = corners @ c['T'][:2].T
            if saved and np.linalg.norm(np.asarray(saved)-pose, axis=2).mean(1).min() < 2:
                continue
            g = arc_quality(c, contours, normals)
            if g['opposition'] < .8 or g['coverage'] < .75 or g['complementary'] < .65:
                continue
            c['geometry'] = g
            extra.append(c)
            saved.append(pose)
            count += 1
            if count == 4:
                break
    return extra


def state_of(row):
    return {int(Path(name).stem): np.asarray(matrix) for name, matrix in row['poses'].items()}


def validate(state, owners, tiles, features, joins, rectangles):
    """Check only new bridges: a preexisting joint is not new evidence."""
    from backend.reconstruction import raster
    from backend.selection import measure, reachable, short_loop
    img, _, shift = raster(state, tiles)
    poses = {f'{i:03}.png': (shift @ m).tolist() for i, m in state.items()}
    fill, overlap, seams = measure(img, poses, tiles, features, joins,
                                   rectangles=rectangles, workbench=True)
    if fill < .65 or overlap > .02:
        return False
    support = {owners[i]: set() for i in state}
    supported_pairs = set()
    for seam in seams:
        i,j = seam['pair']
        if owners[i] == owners[j]:
            continue
        if (seam['risk'] == 'high' or seam.get('unsupported_bridge')
                or (seam['risk'] == 'uncertain' and seam.get('mismatch', 0) >= 36)):
            return False
        if seam['risk'] == 'low' and (seam.get('closed') or
                (seam['longest'] >= 48 and seam['mismatch'] <= 15)):
            support[owners[i]].add(owners[j])
            support[owners[j]].add(owners[i])
            supported_pairs.add((i, j))
    # The algorithm's chosen bridge can be textureless. Require independent
    # reliable paths linking all components without relying on weak contacts.
    for join in joins:
        i, j = sorted(join['bridge'])
        if (i, j) not in supported_pairs and not short_loop(support, owners[i], owners[j]):
            return False
    return len(reachable(support, next(iter(support)), set())) == len(support)


def retry(method, tiles, report, previous, model, device, opts, floor, rectangles):
    """Run the original solver from a private copy of the unfinished components."""
    from backend import fusion, assembly, selection
    from backend.reconstruction import score_candidates
    states = [state_of(row) for row in report]
    groups = [g for g in states if rectangles.isdisjoint(g)]
    stats = dict(candidates=0, accepted=0)
    if len(groups) < 2 or max(map(len, groups)) < 2:
        return {}, [], stats
    owners = {i:k for k,g in enumerate(states) for i in g}
    pool = retrieve(tiles, groups, previous)
    if not pool:
        return {}, [], stats
    scores, times = score_candidates(pool, model, device)
    stats.update(candidates=len(pool), scoring=times['cnn'] + times['pixel'])
    rows = [dict(id=len(previous)+k, i=c['i'], j=c['j'], T=c['T'].tolist(),
                 anchor=c['anchor'].tolist(), mae=c['pixel'], fit_error=c['error'],
                 shape=c['shape'], cnn=float(scores['cnn'][k]), pixel=float(scores['pixel'][k]))
            for k,c in enumerate(pool)]
    if method == 'soft':
        joins = []
        trial = assembly.soft_merge(tiles, pool, scores['cnn'], floor, opts.policy,
                                    joins, retry=opts.retry, initial=groups)
        edges = []
    else:
        cfg = fusion.DEFAULT
        ranked = fusion.score_arcs(pool, scores['cnn'], rectangles, cfg)
        trial, edges, joins = fusion.assemble(tiles, (), pool, ranked, cfg, initial=groups)
    if not joins:
        return {}, rows, stats
    features = [selection.fragment_features(t) for t in tiles]
    changes = {}
    for state in trial:
        members = sorted({owners[i] for i in state})
        if len(members) < 2 or len(state) < 3:
            continue
        bridges = [j for j in joins if set(j['bridge']) <= state.keys()]
        if not validate(state, owners, tiles, features, bridges, rectangles):
            continue
        for j in bridges:
            j['candidate'] += len(previous)
            j['secondary'] = True
        changes[members[0]] = (members, state, bridges, edges)
        stats['accepted'] += len(bridges)
    return changes, rows, stats


def retry_output(out, tiles, model, device, opts, timing):
    """Keep first-pass candidates immutable. Commit only validated replacement groups."""
    from backend import reconstruction as rec
    from backend.c_calibration import calibrated_options
    from backend.grid import rectangle

    rectangles = {i for i,t in enumerate(tiles) if rectangle(t) is not None}
    if len(tiles)-len(rectangles) < 3:
        return
    previous = None
    for method in ('soft','fusion'):
        if method not in timing['methods']:
            continue
        start = perf_counter()
        dest = out/method
        report = json.loads((dest/'groups.json').read_bytes())
        if len(report) < 2:
            continue
        if previous is None:
            previous = json.loads((out/'candidates.json').read_bytes())
        meta = timing['methods'][method]
        config = getattr(opts, 'c_calibration', None)
        options = calibrated_options(opts, config) if method == 'soft' and config else opts
        changes, extra, stats = retry(method, tiles, report, previous, model, device,
                                      options, meta['threshold'], rectangles)
        rec.write_json(dest/'secondary.json', extra)
        if changes:
            commit(dest, report, previous, extra, changes, tiles, rectangles,
                   method, options, meta, stats)
        elapsed = perf_counter()-start
        meta['secondary'] = dict(stats, seconds=elapsed)
        meta['scoring'] += stats.get('scoring', 0.)
        meta['assembly'] += elapsed-stats.get('scoring', 0.)


def commit(dest, report, previous, extra, changes, tiles, rectangles, method, options, meta, stats):
    from backend import reconstruction as rec, selection
    from backend.validation import decode_png

    history = json.loads((dest/'merges.json').read_bytes())
    images = {g['group']:decode_png((dest/f"group_{g['group']:03}.png").read_bytes())
              for g in report if g['reason']=='accepted'}
    features = [selection.fragment_features(t) for t in tiles]
    areas = [int(np.count_nonzero(t[:,:,3]>127)) for t in tiles]

    def quality(rows, pictures, merges):
        layouts = [(g['group'], pictures[g['group']], g['poses'])
                   for g in rows if g['reason']=='accepted']
        q = selection.layout_quality(tiles, features, areas, merges, layouts,
                                     rectangles=rectangles, workbench=True)
        if not q:
            return (0,0)
        selection.rank_layout(q)
        return ({'high':0, 'uncertain':1, 'low':2}[q['risk']], q['score'])

    updated = list(report)
    pictures = images.copy()
    additions = []
    if method == 'soft':
        candidates = [dict(i=c['i'], j=c['j'], T=np.asarray(c['T'])) for c in previous+extra]
        scores = np.array([c['cnn'] for c in previous+extra])
    for index, (members, state, joins, edges) in changes.items():
        if method == 'soft':
            image, shift, cov, links, reason = rec.describe_group(
                state, tiles, candidates, scores, meta['threshold'], options)
            if reason != 'accepted':
                continue
        else:
            image, _, shift = rec.raster(state, tiles)
            cov = rec.coverage(image)
            links = {(i,j):s for k in members for i,j,s in report[k]['seams']}
            links.update({(i,j):s for i,j,s in edges if i in state and j in state})
        for k in members:
            pictures.pop(report[k]['group'], None)
            updated[k] = None
        number = report[index]['group']
        pictures[number] = image
        filenames = {int(Path(name).stem):name for k in members for name in report[k]['poses']}
        updated[index] = dict(group=number,algorithm='C' if method=='soft' else 'E',
            status='局部重建，完整度未知' if cov is None else 'accepted',reason='accepted',
            coverage=cov,poses={filenames[i]:(shift@pose).tolist() for i,pose in state.items()},
            seams=[[i,j,float(s)] for (i,j),s in links.items()])
        additions.extend(joins)
    updated = [g for g in updated if g is not None]
    if not additions or quality(updated,pictures,history+additions) <= quality(report,images,history):
        stats['accepted'] = 0
        return
    stats['accepted'] = len(additions)
    for k in images.keys()-pictures.keys():
        (dest/f'group_{k:03}.png').unlink()
    for k,image in pictures.items():
        if images.get(k) is not image:
            rec.write_image(dest/f'group_{k:03}.png',image)
    rec.write_json(dest/'groups.json',updated)
    rec.write_json(dest/'merges.json',history+additions)
    if method == 'fusion':
        strengths = [s for g in updated if g['reason']=='accepted' for _,_,s in g['seams']]
        meta['meanScore'] = float(np.mean(strengths)) if strengths else None
    panels = [pictures[g['group']] for g in updated if g['reason']=='accepted']
    pending = [tiles[i] for g in updated if g['reason']!='accepted' for i in state_of(g)]
    rec.write_overview(dest, tiles, panels, pending)
