"""Fixed-source real-photo evaluation of the deployed, calibrated model."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from backend.fragmentation import cuts, fragment, write_json
from backend.photo_library import grid_masks
from backend.reconstruction import MODEL, evaluate_case, label, residual, run, write_image


def generate(output, photos, seed, grid=False, missing=0, distractor=None):
    rng=np.random.default_rng(seed)
    size=195
    inputs=output/'input'
    inputs.mkdir(parents=True,exist_ok=False)
    items=[]
    sources={}
    for path in [*photos,*([distractor] if distractor else [])]:
        image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError(f'Cannot read {path}')
        image=cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)
        sources[path.stem]=dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        masks=list(grid_masks((size,size),3)) if grid else cuts(size,9,rng)
        target=path!=distractor
        chosen=rng.permutation(9)[:9-missing if target else 2]
        for k in chosen:
            angle=float(rng.choice([0,90,180,270]) if grid else rng.uniform(-180,180))
            tile,pose=fragment(image,masks[k],angle)
            items.append((tile,masks[k],dict(source=path.stem,target=target,pose=pose,original_piece=int(k),angle=angle)))
    rng.shuffle(items)
    edges=[]
    for i,(tile,mask,meta) in enumerate(items):
        write_image(inputs/f'{i:03}.png',tile)
        dilated=cv2.dilate(mask.astype('uint8'),np.ones((3,3),np.uint8))
        for j,(_,other,record) in enumerate(items[:i]):
            if meta['target'] and meta['source']==record['source'] and (dilated&other).sum()>=8:
                edges.append([j,i])
    truth=dict(edges=edges,pieces=[i[2] for i in items],targets=[p.stem for p in photos],area=size**2)
    write_json(output/'truth.json',truth)
    write_json(output/'manifest.json',dict(sources=sources,seed=seed,grid=grid,pieces_per_photo=9,missing_per_photo=missing,noise=2 if distractor else 0))
    return inputs,truth


def diagnose(output,truth,tiles):
    def read(name):return json.loads((output/name).read_text())
    retained=defaultdict(list); proposed=defaultdict(list); rows=[]
    for c in read('candidates.json'):
        c['T']=np.array(c['T']);retained[c['i'],c['j']].append(c)
    for c in read('retrieval.json'):proposed[c['i'],c['j']].append(c)
    accepted={}
    owners={}
    for method in ('pixel','cnn','soft'):
        accepted[method]={m['candidate'] for m in read(f'{method}/merges.json')}
        owners[method]={int(Path(k).stem): (g['group'],np.array(v)) for g in read(f'{method}/groups.json') for k,v in g['poses'].items()}
    thresholds=read('timing.json')['methods']
    queries=defaultdict(list)
    for options in retained.values():
        for c in options:queries[(c['i'],*np.floor(np.array(c['anchor'])/24))].append(c)
    for i,j in truth['edges']:
        valid=[c for c in retained[i,j] if label(c,truth,tiles)]
        expected=np.linalg.inv(truth['pieces'][i]['pose'])@truth['pieces'][j]['pose']
        attempts=proposed[i,j]
        if valid:stage='retained'
        elif not attempts:stage='not_retrieved'
        elif any(c['stage']=='before_cap' and residual(np.array(c['T']),expected,tiles[j])<7 for c in attempts):stage='deduplicated_or_truncated'
        elif any(c['stage']!='before_cap' and residual(np.array(c.get('T',c['initial'])),expected,tiles[j])<7 for c in attempts):stage='extension_or_pixels_rejected'
        else:stage='no_retrieved_pose_within_tolerance'
        methods={}
        for method in owners:
            mode='pixel' if method=='pixel' else 'cnn'
            a,P=owners[method][i];b,Q=owners[method][j]
            ranks=[]
            for c in valid:
                query=queries[(i,*np.floor(np.array(c['anchor'])/24))]
                ranks.append(next(k for k,x in enumerate(sorted(query,key=lambda x:-x[mode]),1) if x is c))
            methods[method]=dict(best_rank=min(ranks,default=None),
                passed=sum(c[mode]>=thresholds[method]['threshold'] for c in valid),
                adopted=sorted(c['id'] for c in valid if c['id'] in accepted[method]),
                correct_layout=bool(a==b and residual(np.linalg.inv(P)@Q,expected,tiles[j])<7))
        rows.append(dict(pair=[i,j],stage=stage,attempts=len(attempts),valid=[c['id'] for c in valid],methods=methods))
    write_json(output/'diagnosis.json',rows)
    return dict(Counter(r['stage'] for r in rows))


def evaluate_photos(root,output,model=MODEL):
    for tag,names,options in [
        ('camera-grid',['camera'],dict(grid=True)),
        ('coffee-curved',['coffee'],{}),
        ('grass-gravel-noise',['grass','gravel'],dict(missing=1,distractor=root/'brick.png'))]:
        folder=output/tag
        inputs,truth=generate(folder,[root/(p+'.png') for p in names],seed=731,**options)
        result=folder/'result'
        run(inputs,result,model=model,compare=True,diagnose=True)
        tiles=[cv2.imdecode(np.fromfile(p,np.uint8),-1) for p in sorted(inputs.glob('*.png'))]
        rows=evaluate_case(inputs,result,truth,tiles)
        write_json(result/'metrics.json',rows)
        print(tag,rows,diagnose(result,truth,tiles),flush=True)


def supplement_experiment(root, output, baseline, model=MODEL):
    validation=output/'validation'
    inputs,truth=generate(validation,[root/'chelsea.png',root/'astronaut.png'],seed=822,
                          missing=1,distractor=root/'coins.png')
    def measure(inputs,truth,dest,budget):
        run(inputs,dest,model=model,compare=True,supplement=budget)
        tiles=[cv2.imdecode(np.fromfile(p,np.uint8),-1) for p in sorted(inputs.glob('*.png'))]
        row=next(r for r in evaluate_case(inputs,dest,truth,tiles,('soft',)))
        timing=json.loads((dest/'timing.json').read_text())
        candidates=json.loads((dest/'candidates.json').read_text())
        added=candidates[timing['count']:]
        row.update(added=len(added),added_correct=int(sum(label({**c,'T':np.array(c['T'])},truth,tiles) for c in added)),
                   seconds=timing['candidates']+timing['methods']['soft']['scoring']+timing['methods']['soft']['assembly'])
        return row
    trials={budget:measure(inputs,truth,validation/f'probe-{budget}',budget) for budget in (1,3)}
    chosen=max(trials,key=lambda k:(trials[k]['area']-(trials[k]['noise'] or 0)*.5-trials[k]['cross']*.25,-k))
    test=baseline/'grass-gravel-noise'
    truth=json.loads((test/'truth.json').read_text())
    base=next(r for r in json.loads((test/'result/metrics.json').read_text()) if r['method']=='soft')
    timing=json.loads((test/'result/timing.json').read_text())
    base.update(added=0,added_correct=0,seconds=timing['candidates']+timing['methods']['soft']['scoring']+timing['methods']['soft']['assembly'])
    result=measure(test/'input',truth,output/'test',chosen)
    write_json(output/'ablation.json',dict(chosen=chosen,validation=trials,baseline=base,supplement=result))
    print('Supplement',chosen,base,result,flush=True)

