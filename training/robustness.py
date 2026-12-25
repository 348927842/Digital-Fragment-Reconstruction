"""Fixed-weight paired ablations of C. Truth is consumed only by the evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from backend import reconstruction as rec
from backend.assembly import strength
from backend.c_calibration import load_calibration
from training.coco import index
from training.evaluate_coco_seam import CALIBRATED
from training.experiments import Config, atomic, generate, metrics, read

OUT = Path('evaluations/robustness')
SCENES = ('grid', 'irregular', 'mixed', 'missing', 'noise')
SEED = 181237


def prepare(split, count):
    data = index()
    excluded = {sid for row in read(Path('evaluations/coco-seam-tuned/whole.json'))['cases']
                for sid in row['sources']}
    for name in ('matched-stress', 'results'):
        for row in read(Path('evaluations/robustness-diagnosis') / f'{name}.json'):
            excluded.update(row['sources'])
    pool = sorted(r['id'] for r in data['rows'].values()
                  if r['split']==split and 'bytes' in r and r['id'] not in excluded)
    rng = np.random.default_rng(SEED + int(split=='final'))
    ids = rng.choice(pool, (count, 5), replace=False).tolist()
    roots = []
    for n, sources in enumerate(ids):
        shape = SCENES[n % 3]
        base = OUT / split / f'{n:02}'
        root = base / shape
        if not (base/'manifest.json').exists():
            cfg = Config(sources=2, grid=shape=='grid', mixed=shape=='mixed',
                         pieces=9, side=224, rotate=True, downstream=False)
            truth, _ = generate(root/'input', sources[:2], cfg, SEED+n, data)
            atomic(root/'truth.json', truth)
            noise, _ = generate(base/'foreign', sources[2:], Config(sources=1, side=224,
                                noise=2/9, downstream=False), SEED+n+100, data)
            removed = set()
            for source in sources[:2]:
                choices = [i for i,p in enumerate(truth['pieces']) if p['source']==source]
                removed.update(rng.choice(choices, 2, replace=False).tolist())
            extra = [next(i for i,p in enumerate(noise['pieces']) if p['source']==sid)
                     for sid in sources[2:]]
            for scenario in ('missing','noise'):
                parts = [(i,root/'input'/f'{i:03}.png',p) for i,p in enumerate(truth['pieces'])
                         if scenario=='noise' or i not in removed]
                if scenario=='noise':
                    parts.extend((None,base/'foreign'/f'{i:03}.png',dict(noise['pieces'][i],target=False))
                                 for i in extra)
                rng.shuffle(parts)
                folder = base/scenario/'input'
                folder.mkdir(parents=True, exist_ok=True)
                mapping = {}
                for k,(old,path,_) in enumerate(parts):
                    (folder/f'{k:03}.png').write_bytes(path.read_bytes())
                    if old is not None:
                        mapping[old] = k
                edges = [sorted([mapping[i],mapping[j]]) for i,j in truth['edges']
                         if i in mapping and j in mapping]
                atomic(folder.parent/'truth.json',dict(truth, pieces=[p for _,_,p in parts],
                       edges=edges, missing=sorted(removed) if scenario=='missing' else []))
            atomic(base/'manifest.json',dict(sources=sources,seed=SEED+n,shape=shape))
        roots.extend([root,base/'missing',base/'noise'])
    return roots


def setup():
    global net, ck, calibration
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net, ck = rec.load(CALIBRATED,'cpu')
    calibration = load_calibration(CALIBRATED)
    assert calibration is not None


def losses(stages, scores, truth, tiles):
    expected = {tuple(pair) for pair in truth['edges']}
    def hits(options):
        return {(c['i'],c['j']) for c in options if (c['i'],c['j']) in expected
                and rec.label(c,truth,tiles)}
    raw = hits(stages['generated'])
    pool = hits(stages['retained'])
    admitted = hits(c for c,s in zip(stages['retained'],scores) if not c.get('added')
                    and s >= calibration.candidate_threshold and strength(c,s)>=calibration.weak)
    return dict(edges=len(expected), generated=len(raw), retained=len(pool), admitted=len(admitted),
                generation_loss=sorted(expected-raw), pruning_loss=sorted(raw-pool),
                admission_loss=sorted(pool-admitted), candidates=len(stages['retained']))


def evaluate(args):
    root, budgets, widths = args
    output = root/'metrics.json'
    rows = read(output) if output.exists() else {}
    for budget in budgets:
        todo = [w for w in widths if f'{budget}-{w}' not in rows]
        if not todo:
            continue
        stages = {}
        start = perf_counter()
        prepared = rec.find_multiscale(root/'input', alternatives=budget, stages=stages)
        retrieval = perf_counter()-start
        _,tiles,cands = prepared
        scored = rec.score_candidates(cands,net,'cpu')
        truth = read(root/'truth.json')
        audit = losses(stages,scored[0]['cnn'],truth,tiles)
        del stages
        for width in todo:
            tag = f'{budget}-{width}'
            dest = root/tag
            opts = rec.settings(ck)
            opts.c_calibration = calibration
            opts.methods = ['soft']
            opts.policy['layout_width'] = width
            rec.reconstruct(root/'input',dest,opts,net,'cpu',ck,prepared,scored=scored)
            groups = [g for g in read(dest/'soft/groups.json') if g['reason']=='accepted']
            result,_ = metrics(groups,truth,tiles)
            times = read(dest/'timing.json')['methods']['soft']
            rows[tag] = dict(**audit, f1=result['geometryF1'], wrong=result['wrong'],
                             wrong_contacts=len(result['wrongContacts']),noise=result['noise'],
                             pending=len(tiles)-sum(len(g['poses']) for g in groups),
                             retrieval=retrieval,scoring=times['scoring'],assembly=times['assembly'],
                             seconds=retrieval+times['scoring']+times['assembly'])
            atomic(output,rows)
    print(root, {tag:round(row['f1'],3) for tag,row in rows.items()},flush=True)


def summarize(roots):
    tables = {}
    for root in roots:
        for tag,row in read(root/'metrics.json').items():
            for scene in (root.name, 'all'):
                tables.setdefault(scene, {}).setdefault(tag, []).append(row)
    counts = ('edges','generated','retained','admitted','wrong_contacts')
    averages = ('f1','wrong','pending','retrieval','scoring','assembly','seconds','noise')
    result = {}
    for scene,variants in tables.items():
        result[scene] = {}
        for tag,rows in variants.items():
            totals = {key:sum(row[key] for row in rows) for key in counts}
            means = {}
            for key in averages:
                vals = [row[key] for row in rows if row[key] is not None]
                means[key] = sum(vals)/len(vals) if vals else None
            result[scene][tag] = dict(cases=len(rows), **totals, **means)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['retrieval','assembly','narrow','final'])
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if args.phase=='final':
        lock = read(OUT/'frozen.json')
        assert lock['model']==rec.model_digest(CALIBRATED)
        budgets, widths = [0,lock['budget']], [0,lock['width']]
        roots = prepare('final',6)
    else:
        roots = prepare('dev',3)
        budgets, widths = {
            'retrieval': ([0,4],[0]),
            'assembly': ([0,4],[2,3]),
            'narrow': ([1],[0,2,3]),
        }[args.phase]
    with ProcessPoolExecutor(args.workers,initializer=setup) as executor:
        list(executor.map(evaluate,[(root,budgets,widths) for root in roots]))
    atomic(OUT/('final-summary.json' if args.phase=='final' else 'dev-summary.json'),
           summarize(roots))


if __name__=='__main__':
    main()
