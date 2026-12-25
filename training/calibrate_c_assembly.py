"""Paired development search and frozen evaluation of C assembly."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from backend import reconstruction as rec
from backend.c_calibration import CCalibration, calibration_path, load_calibration
from training.coco import index
from training.experiments import Config, atomic, generate, metrics, read
from training.evaluate_coco_seam import CALIBRATED
from training.tune_coco_seam import DATA, SOURCE

OUT = Path('evaluations/c-calibration')
SEED = 121683
MODES = ('grid', 'irregular', 'mixed')
MODELS = {}


def puzzle_specs(stage):
    rng = np.random.default_rng(SEED + (stage == 'holdout'))
    if stage == 'development':
        names = read(DATA/'manifest.json')['val']
        previous = Path('evaluations/coco-seam-tuned/logit-development/selection.json')
        used = {s for row in read(previous)['rows'] for s in row['ids']} if previous.exists() else set()
        names = [n for n in names if int(Path(n).stem) not in used]
        names = rng.choice(names, 24, replace=False)
        ids = [int(Path(n).stem) for n in names]
        data = dict(summary=dict(path=SOURCE.as_posix()),
                    rows={str(i):dict(file=n,boxes=[]) for i,n in zip(ids,names)})
    else:
        data = index()
        # Avoid the published E holdout as well as all development images.
        earlier = read(Path('evaluations/coco-seam-tuned/whole.json'))
        used = {s for row in earlier['cases'] for s in row['sources']}
        pool = [r['id'] for r in data['rows'].values()
                if r['split']=='final' and r['id'] not in used and 'bytes' in r]
        ids = rng.choice(pool, 36, replace=False).tolist()
    for k in range(0,len(ids),2):
        case = k//2
        mode = MODES[case%3]
        cfg = Config(sources=2, grid=mode=='grid', mixed=mode=='mixed', downstream=False,
                     pieces=16 if case%6==3 else 9, missing=.22 if case%4==2 else 0,
                     side=224, rotate=True)
        root = OUT/stage/mode/f'{case:02}'
        if not (root/'truth.json').exists():
            truth,_ = generate(root/'input',ids[k:k+2],cfg,SEED+case,data)
            atomic(root/'truth.json',truth)
        yield root


def variants(ck):
    threshold = rec.comparison_thresholds(CALIBRATED)['cnn']
    policy = ck['policy']
    base = dict(model_sha256=rec.model_digest(CALIBRATED),candidate_threshold=threshold,
                weak=policy['weak'],strong=policy['strong'],seed=policy['seed'],
                retry_quality=ck['retry']['quality'],witness_floor=0.,
                witness_radius=7.,appearance_origin=0.)
    yield 'existing',None
    configs = {
        'admission_only':dict(candidate_threshold=-1.422),
        'appearance_only':dict(appearance_origin=6.),
        'closure_only':dict(witness_floor=3.,witness_radius=6.),
    }
    for admission in (-3.3,-2.0,-.6):
        for level, values in {
            'open':(-1.6,1.5,-.6,-.9,-1.2,7.,6.),
            'balanced':(-.6,2.5,.1,.3,.6,6.,6.),
            'guarded':(.35,3.6,1.15,1.2,2.5,6.,6.),
        }.items():
            weak,strong,seed,retry,witness,radius,origin = values
            configs[f'{admission}_{level}']=dict(candidate_threshold=admission,weak=weak,
                strong=strong,seed=seed,retry_quality=retry,witness_floor=witness,
                witness_radius=radius,appearance_origin=origin)
    yield from ((tag,CCalibration(**{**base,**values})) for tag,values in configs.items())


def diagnose(destination, prepared, truth):
    _,tiles,cands = prepared
    audit = read(destination/'soft/audit.json')
    history = read(destination/'soft/merges.json')
    admission = audit[0]
    gate,eligible = map(set,(admission['candidate_gate'],admission['eligible']))
    correct = {i for i,c in enumerate(cands) if truth and rec.label(c,truth,tiles)}
    final_merges = {r['candidate'] for r in history if 'candidate' in r}
    attempts = {r['accepted'] for r in audit if 'accepted' in r}
    attempts.update(final_merges)
    attempts.update(r['replaced'] for r in history if 'replaced' in r)
    rejected = {}
    for stage in audit[1:]:
        for k,event in stage['checks'].items():
            rejected.setdefault(int(k),set()).add(event['reason'])
    pairs = {tuple(pair):set() for pair in truth['edges']} if truth else {}
    for i in correct:
        c = cands[i]
        pairs[c['i'],c['j']].add(i)
    missing,filtered,refused,untried = [],[],[],[]
    for pair,ids in sorted(pairs.items()):
        if not ids:
            missing.append(pair)
        elif ids & final_merges:
            continue
        elif not ids & eligible:
            filtered.append(dict(pair=pair,candidates=sorted(ids),
                                 failed='weak' if ids & gate else 'candidate_threshold'))
        elif ids & rejected.keys():
            refused.append(dict(pair=pair,candidates=sorted(ids & eligible),
                                reasons=sorted(set.union(*(rejected[i] for i in ids if i in rejected)))))
        else:
            untried.append(pair)
    exported = read(destination/'soft/groups.json')
    accepted_groups = [g for g in exported if g['reason']=='accepted']
    confirmed = set()
    if truth:
        for group in accepted_groups:
            poses = {int(Path(name).stem):np.array(pose) for name,pose in group['poses'].items()}
            for i,j,_ in group['seams']:
                i,j = sorted((i,j))
                if rec.label(dict(i=i,j=j,T=np.linalg.inv(poses[i])@poses[j]),truth,tiles):
                    confirmed.add((i,j))
    for rows in (filtered,refused):
        for row in rows:
            row['confirmed_in_output'] = row['pair'] in confirmed
    return dict(candidate_gate=len(gate),eligible=len(eligible),strong=len(admission['strong']),
                closed=len(admission['closed']),correct_not_retrieved=missing if truth else None,
                correct_filtered=filtered if truth else None,
                correct_rejected=refused if truth else None,
                correct_unused_without_rejection=untried if truth else None,
                false_accepted=[dict(candidate=i,pair=[cands[i]['i'],cands[i]['j']],
                    cross_source=truth['pieces'][cands[i]['i']]['source']!=truth['pieces'][cands[i]['j']]['source'])
                    for i in sorted(attempts-correct)] if truth else None,
                merge_rejection_reasons=dict(Counter(event['reason'] for stage in audit[1:]
                                                    for event in stage['checks'].values())),
                pending_reasons=dict(Counter(reason for g in exported if (reason:=g['reason'])!='accepted'
                                             for _ in g['poses'])))


def init_worker():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for tag,path in [('original',rec.MODEL),('new',CALIBRATED)]:
        model,ck = rec.load(path,'cpu')
        MODELS[tag] = (model,ck,rec.comparison_thresholds(path))


def run_case(job):
    stage,root,source,selected = job
    summary = root/'metrics.json'
    if summary.exists():
        return read(summary)
    truth = read(root/'truth.json') if stage!='history' else None
    prepared = rec.find_multiscale(source)
    variants_new = list(variants(MODELS['new'][1]))
    if stage=='development':
        jobs = [(tag,'new',c) for tag,c in variants_new]
    elif stage=='development-audit':
        jobs = [('existing','new',None),('selected','new',selected)]
    else:
        jobs = [('original','original',None),('existing','new',None),('selected','new',selected)]
    rows,score_cache = {},{}
    for tag,key,config in jobs:
        net,ck,thresholds = MODELS[key]
        if key not in score_cache:
            score_cache[key]=rec.score_candidates(prepared[2],net,'cpu')
        opts = rec.settings(ck)
        opts.methods=['soft']
        opts.thresholds=thresholds
        opts.c_calibration=config
        opts.audit=stage!='development'
        opts.decision_trace=opts.audit
        dest = root/tag
        rec.reconstruct(source,dest,opts,net,'cpu',ck,prepared,scored=score_cache[key])
        groups = [g for g in read(dest/'soft/groups.json') if g['reason']=='accepted']
        row,_ = metrics(groups,truth,prepared[1]) if truth else ({},None)
        row.update(sizes=sorted([len(g['poses']) for g in groups],reverse=True),
                   pending=len(prepared[1])-sum(len(g['poses']) for g in groups),
                   fragments=len(prepared[1]),
                   threshold=read(dest/'timing.json')['methods']['soft']['threshold'])
        if opts.audit and truth:
            report = diagnose(dest,prepared,truth)
            atomic(dest/'diagnosis.json',report)
            row['diagnosis']={field:len(report[field]) for field in
                              ('correct_filtered','correct_rejected','false_accepted')
                              if report[field] is not None}
        if not truth:
            row = {field:row[field] for field in ('sizes','pending')}
        rows[tag]=row
    result = dict(mode=root.parent.name,case=root.name,ids=truth['targets'] if truth else None,rows=rows)
    atomic(summary,result)
    return result


def aggregate(rows):
    tables = {}
    for mode in (*MODES,'all'):
        cases = [r['rows'] for r in rows if mode in ('all',r['mode'])]
        if not cases:
            continue
        tables[mode]={}
        for tag in cases[0]:
            values=[r[tag] for r in cases]
            ave={f:float(np.mean([r[f] for r in values])) for f in
                 ('geometryF1','wrong','pending','position','outputs')}
            ave['pending_rate']=float(np.mean([r['pending']/r['fragments'] for r in values]))
            ave['utility']=ave['geometryF1']-.30*ave['wrong']-.16*ave['pending_rate']
            tables[mode][tag]=ave
    return tables


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['development','development-audit','holdout','history'])
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    stage=args.stage
    OUT.mkdir(parents=True,exist_ok=True)
    config = None if stage=='development' else load_calibration(CALIBRATED)
    if stage!='development' and config is None:
        raise RuntimeError('Freeze development selection first')
    if stage=='history':
        jobs=[]
        for prefix in ('27cd1505','320bf73e'):
            source, = Path('user_data/jobs').glob(prefix+'*')
            root=OUT/'history'/prefix
            root.mkdir(parents=True,exist_ok=True)
            jobs.append((stage,root,source/'input',config))
    elif stage=='development-audit':
        jobs=[]
        for source in puzzle_specs('development'):
            root=OUT/stage/source.parent.name/source.name
            root.mkdir(parents=True,exist_ok=True)
            atomic(root/'truth.json',read(source/'truth.json'))
            jobs.append((stage,root,source/'input',config))
    else:
        jobs=[(stage,p,p/'input',config) for p in puzzle_specs(stage)]
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        rows=[]
        for r in pool.map(run_case,jobs):
            rows.append(r)
            print(r['mode'],r['case'],{tag:[round(v.get('geometryF1',0),4),v['sizes'],v['pending']]
                                      for tag,v in r['rows'].items()},flush=True)
    result={'cases':rows}
    if stage!='history':
        result['aggregates']=aggregate(rows)
    if stage=='development':
        init_worker()
        configs=dict(variants(MODELS['new'][1]))
        result['trials']={k:v.model_dump() if v else None for k,v in configs.items()}
        table=result['aggregates']['all']
        choice=max((tag for tag in configs if configs[tag]),key=lambda tag:table[tag]['utility'])
        result['selected']=choice
        print('Selected',choice,table[choice],flush=True)
    atomic(OUT/f'{stage}.json',result)
    if stage=='development':
        path=calibration_path(CALIBRATED)
        if path.exists() and read(path)!=configs[choice].model_dump():
            raise FileExistsError(f'Existing frozen calibration: {path}')
        atomic(path,configs[choice].model_dump())


if __name__=='__main__':
    main()
