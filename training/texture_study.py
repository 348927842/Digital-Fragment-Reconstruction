"""Offline paired evaluation. Input poses are never passed to the matcher."""
from backend.reconstruction import (ROOT, MODEL, load, settings, comparison_thresholds,
    residual, find_multiscale, score_candidates, reconstruct, evaluate_case, write_image)
from backend.fragmentation import fragment, cuts, write_json
import cv2
import numpy as np
import torch
import json
from time import perf_counter

OUT = ROOT/'evaluations/texture'
JOBS = ROOT/'user_data/jobs'
PHOTOS = ROOT/'dataset/coco2017/val2017/val2017'


def sample(key, source, seed, folder=None):
    image = cv2.imread(str(PHOTOS/f'{source:012}.jpg'))
    shape = tuple(np.rint(np.array(image.shape[:2])*225/np.sqrt(np.prod(image.shape[:2]))).astype(int))
    image = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(seed)
    masks = cuts(shape, 12, rng)
    order = rng.permutation(12)
    pieces, edges, used = [], [], []
    inputs = folder or OUT/key/'input'
    inputs.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(order):
        tile, pose = fragment(image, masks[k], float(rng.uniform(-180,180)))
        if folder:
            idx = next(int(f.stem) for f in folder.glob('*.png')
                       if np.array_equal(tile, cv2.imread(str(f), -1)))
        else:
            idx = i
            write_image(inputs/f'{i:03}.png', tile)
        used.append(idx)
        pieces.append(dict(source=source, target=True, pose=pose))
        for j,l in enumerate(order[:i]):
            if np.count_nonzero(cv2.dilate(masks[k].astype('uint8'),np.ones((3,3),np.uint8)) & masks[l])>=8:
                edges.append(sorted([idx,used[j]]))
    assert sorted(used)==list(range(12))
    return inputs, dict(edges=edges,pieces=[pieces[j] for j in np.argsort(used)],targets=[source],
                        area=int(np.prod(shape)), width=int(shape[1]), height=int(shape[0]))


def cases(completion=False):
    if completion:
        yield 'blue', *sample('blue',2473,2684478153,next(JOBS.glob('1dcec6*'))/'input')
    for key, prefix, source, seed in [('court','0a7c91',885,4160185856),
                                     ('people','958132',1000,1702305607)]:
        yield key, *sample(key,source,seed,next(JOBS.glob(prefix+'*'))/'input')
    yield 'people2', next(JOBS.glob('8d10b*'))/'input', None
    for key, source in [('grass',191614),('sky',90631),('sea',272148)]:
        yield key, *sample(key,source,9137)
    yield 'mixed', ROOT/'assets/example',json.loads((ROOT/'assets/regression.json').read_text())



def contacts(groups,truth,tiles):
    from training.layout import layout
    rows=[g for g in groups if g['reason']=='accepted']
    states=[{int(n.split('.')[0]):np.array(m) for n,m in g['poses'].items()} for g in rows]
    meta=[dict(p,area=int((t[:,:,3]>127).sum())) for p,t in zip(truth['pieces'],tiles)]
    used=set().union(*states)
    match={}
    correct=set()
    for k,g in enumerate(states):
        def consensus(i):
            align=np.array(meta[i]['pose'])@np.linalg.inv(g[i])
            return {j for j in g if meta[i]['source']==meta[j]['source']
                    and residual(align@g[j],np.array(meta[j]['pose']),tiles[j])<7}
        best=max(map(consensus,g),key=len)
        match[k]=meta[next(iter(best))]['source']
        correct.update(best)
    result=layout(rows,states,dict(truth,pieces=meta,missing=[]),tiles,match,correct,
                  used,{i for i in used if not meta[i]['target']},set())
    return {k:result[k] for k in ('geometryF1','wrongContacts','maximumCoreOverlap','missingContacts')}


def contour_study():
    from backend.reconstruction import label
    from itertools import chain
    out=OUT/'contour'
    net,ck=load(MODEL,'cpu')
    rows=[]
    night=sample('night',8762,4119812080,next(JOBS.glob('7a45b3*'))/'input')
    for key,folder,truth in chain([('night',*night)],cases(True)):
        if key not in ('night','blue','court','people','mixed'):continue
        for enabled in (False,True):
            dest=out/key/('after' if enabled else 'before')
            opts=settings(ck)
            opts.audit=True
            start=perf_counter()
            raw=[]
            prepared=find_multiscale(folder,geometry=enabled,raw_contours=raw)
            _,tiles,cs=prepared
            scored=score_candidates(cs,net,'cpu')
            elapsed=perf_counter()-start
            reconstruct(folder,dest,opts,net,'cpu',ck,prepared,scored=scored)
            sec=elapsed+json.loads((dest/'timing.json').read_text())['methods']['soft']['assembly']
            groups=json.loads((dest/'soft/groups.json').read_text(encoding='utf8'))
            history=json.loads((dest/'soft/merges.json').read_text())
            bridges=[m for m in history if min(len(m['left']),len(m['right']))>=2]
            bad=[m['candidate'] for m in bridges if not label(cs[m['candidate']],truth,tiles)]
            poses={int(n.split('.')[0]):np.array(M) for group in groups for n,M in group['poses'].items()}
            wrong=[]
            for m in bridges:
                i,j=sorted(m['bridge'])
                if not label(dict(i=i,j=j,T=np.linalg.inv(poses[i])@poses[j]),truth,tiles):
                    wrong.append(m['candidate'])
            hits={k for k,c in enumerate(cs) if label(c,truth,tiles)}
            def recall(pure):
                return len({(cs[k]['i'],cs[k]['j']) for k in hits if not pure or cs[k].get('pure')})
            sizes=[len(g['poses']) for g in groups if g['reason']=='accepted']
            metrics=evaluate_case(folder,dest,truth,tiles,['soft'])[0]
            row=dict(case=key,enabled=enabled,seconds=round(sec,3),sizes=sizes,total=len(tiles),
                     edges=len(truth['edges']),found=recall(False),pure=len({(c['i'],c['j']) for c in raw if label(c,truth,tiles)}),bridges=len(bridges),
                     rawBad=bad,bad=wrong,area=round(metrics['area'],4),**contacts(groups,truth,tiles))
            print(row,flush=True)
            rows.append(row)
            write_json(out/'report.json',rows)


def main():
    import sys
    completion='--completion' in sys.argv
    output=OUT/'completion' if completion else OUT
    torch.set_num_threads(2)
    if "--contour" in sys.argv:return contour_study()
    net,ck = load(MODEL,'cpu')
    rows = []
    for key,folder,truth in cases(completion):
        start = perf_counter()
        prepared = find_multiscale(folder,geometry=False)
        scored = score_candidates(prepared[2],net,'cpu')
        shared = perf_counter()-start
        for adaptive in (False, True):
            opts = settings(ck,adaptive=adaptive or completion)
            if not (completion and adaptive):opts.completion=None
            if not completion:opts.thresholds = comparison_thresholds(MODEL)
            dest = output/key/('after' if adaptive else 'before') if completion else OUT/key/('adaptive' if adaptive else 'baseline')
            reconstruct(folder,dest,opts,net,'cpu',ck,prepared,scored=scored)
            sec = shared + json.loads((dest/'timing.json').read_text())['methods']['soft']['assembly']
            groups = json.loads((dest/'soft/groups.json').read_text(encoding='utf8'))
            sizes = [len(g['poses']) for g in groups if g['reason']=='accepted']
            row = dict(case=key, adaptive=adaptive, sizes=sizes, pending=len(prepared[1])-sum(sizes), seconds=sec)
            if completion:
                row.update(adaptive=True,completion=adaptive,utilization=sum(sizes)/len(prepared[1]))
                if truth:
                    row.update(contacts(groups,truth,prepared[1]))
            if truth:
                metrics = evaluate_case(folder,dest,truth,prepared[1],['soft'])[0]
                hits = total = 0
                for group in groups:
                    if group['reason']!='accepted':
                        continue
                    poses = {int(name.split('.')[0]):np.array(M) for name,M in group['poses'].items()}
                    for i,j,_ in group['seams']:
                        total += 1
                        a,b = [truth['pieces'][x] for x in (i,j)]
                        P = np.array(a['pose']) @ np.linalg.inv(poses[i]) @ poses[j]
                        hits += int(a['source']==b['source'] and residual(P,np.array(b['pose']),prepared[1][j])<7)
                row.update(correctSeams=hits, confirmedSeams=total)
                row.update({k:metrics[k] for k in ('adj','area','cross')})
            print(row,flush=True)
            rows.append(row)
    write_json(output/'report.json',rows)


if __name__=='__main__':
    main()
