"""Frozen COCO Val2017 whole-puzzle comparison for the seam fine-tune."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from backend import reconstruction as rec
from backend.fragmentation import write_json
from training.coco import index
from training.comparison import calibrate_thresholds
from training.experiments import Config, generate, metrics, plan, read
from training.tune_coco_seam import OUT, PREVIOUS, SEED

REPORT = Path('evaluations/coco-seam-tuned')
WEIGHTS = OUT / 'deployment.pt'
CALIBRATED = OUT.with_name('coco-seam-calibrated')/'deployment.pt'
MODELS = dict(original=rec.MODEL, previous=PREVIOUS, tuned=WEIGHTS, calibrated=CALIBRATED)


def cases():
    data = index()
    groups = plan(data, Config(count=30, sources=2, seed=SEED, split='final'))
    train_ids = {int(p.stem) for p in Path('dataset/coco2017/train2017').glob('*.jpg')}
    assert not train_ids.intersection(s for ids in groups for s in ids)
    assert len({s for ids in groups for s in ids}) == 60
    for k, ids in enumerate(groups):
        mode = ('grid','irregular','mixed')[k//10]
        cfg = Config(sources=2, split='final', grid=mode=='grid', mixed=mode=='mixed',
                     pieces=16 if (k%5==0 and mode=='grid') else 9,
                     missing=.22 if k%3==2 else 0, downstream=False)
        root = REPORT / mode / f'{k:02}'
        inputs = root / 'input'
        truth_path = root/'truth.json'
        if not truth_path.exists():
            truth, _ = generate(inputs, ids, cfg, SEED+k, data)
            write_json(truth_path, truth)
        yield mode, root, read(truth_path)


def evaluate(tags):
    names = ('geometryF1','position','wrong','utilization','countError')
    models = {tag:rec.load(MODELS[tag], 'cpu') for tag in tags}
    for mode, root, truth in cases():
        todo = [tag for tag in tags if not (root/tag/'metrics.json').exists()]
        if not todo:
            continue
        inputs = root/'input'
        prepared, _ = rec.adaptive_inputs(inputs)
        for tag in todo:
            net, checkpoint = models[tag]
            opts = rec.settings(checkpoint)
            opts.methods = ['fusion']
            destination = root/tag
            rec.reconstruct(inputs,destination,opts,net,'cpu',checkpoint,prepared)
            groups = [g for g in read(destination/'fusion/groups.json') if g['reason']=='accepted']
            result, _ = metrics(groups,truth,prepared[1])
            write_json(destination/'metrics.json',result)
            print(mode, root.name, tag, round(result['geometryF1'],4), flush=True)
    report_rows = []
    for mode, root, truth in cases():
        per_model = {tag:read(root/tag/'metrics.json') for tag in MODELS
                     if (root/tag/'metrics.json').exists()}
        report_rows.append(dict(mode=mode, case=root.name, sources=truth['targets'], scores=per_model))
    aggregates = {}
    for mode in ('grid','irregular','mixed','all'):
        rows = [r for r in report_rows if mode in (r['mode'],'all')]
        aggregates[mode] = {tag:{field:float(np.mean([r['scores'][tag][field] for r in rows]))
                                 for field in names} for tag in MODELS
                            if all(tag in r['scores'] for r in rows)}
    write_json(REPORT/'whole.json',dict(aggregates=aggregates, cases=report_rows))
    print(aggregates,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['controls','candidate','calibrate','adjusted','calibrate-adjusted'])
    action = parser.parse_args().action
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if action=='calibrate':
        calibrate_thresholds(WEIGHTS, REPORT/'comparison-calibration')
    elif action=='calibrate-adjusted':
        calibrate_thresholds(CALIBRATED, REPORT/'adjusted-comparison-calibration')
    elif action=='adjusted':
        evaluate(('calibrated',))
    elif action=='controls':
        evaluate(('original','previous'))
    else:
        evaluate(('tuned',))


if __name__=='__main__':
    main()
