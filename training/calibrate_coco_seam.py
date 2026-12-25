"""Calibrate E's absolute CNN logit using full COCO Train2017 validation puzzles."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from backend import fusion, reconstruction as rec
from backend.fragmentation import write_json
from training.evaluate_coco_seam import REPORT, WEIGHTS
from training.experiments import Config, generate, metrics
from training.grid_study import records
from training.tune_coco_seam import DATA, OUT, SOURCE, SEED

BIASES = (0., 1.5, 3., 4.5, 6.)
CALIBRATED = OUT.with_name('coco-seam-calibrated')/'deployment.pt'


def export(bias):
    net, ck = rec.load(WEIGHTS,'cpu')
    with torch.no_grad():
        net.net[-1].bias.add_(bias)
    ck['weights'] = net.state_dict()
    ck['cnn'] += bias
    for key in ('floor','weak','strong','seed'):
        ck['policy'][key] += bias
    ck['retry']['quality'] += bias
    CALIBRATED.parent.mkdir(parents=True,exist_ok=True)
    torch.save(ck,CALIBRATED)
    training = json.loads((OUT/'training.json').read_text())
    write_json(CALIBRATED.parent/'training.json',dict(**training,logit_bias=bias))



def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root = REPORT/'logit-development'
    root.mkdir(parents=True,exist_ok=True)
    names = json.loads((DATA/'manifest.json').read_text())['val']
    rng = np.random.default_rng(SEED)
    selected = rng.choice(names, 36, replace=False)
    rows = []
    device = 'cpu'
    net, _ = rec.load(WEIGHTS,device)
    with torch.no_grad():
        initial = net.net[-1].bias.clone()
    for k, paths in enumerate(selected.reshape(-1, 2)):
        mode = ('grid','irregular','mixed')[k%3]
        folder = root/f'{k:02}'
        input_folder = folder/'input'
        cfg = Config(sources=2,grid=mode=='grid',mixed=mode=='mixed',missing=.22 if k%2 else 0,
                     downstream=False)
        ids = [int(Path(name).stem) for name in paths]
        data = {'summary': {'path': SOURCE.as_posix()},
                'rows': {str(i):dict(file=name,boxes=[]) for i,name in zip(ids,paths)}}
        if (folder/'truth.json').exists():
            truth = json.loads((folder/'truth.json').read_text())
        else:
            truth,_ = generate(input_folder,ids,cfg,SEED+k,data)
            write_json(folder/'truth.json',truth)
        (_, tiles, cands), _ = rec.adaptive_inputs(input_folder)
        trials = []
        for shift in BIASES:
            with torch.no_grad():
                net.net[-1].bias.copy_(initial+shift)
            scores,_ = rec.score_candidates(cands,net,device)
            groups,edges,_,_ = fusion.solve(tiles,net,device,cands,scores['cnn'])
            row,_ = metrics(records(groups,edges),truth,tiles)
            trials.append({key:row[key] for key in ('geometryF1','wrong','position')})
        rows.append(dict(mode=mode,ids=ids,trials=trials))
        print(k,mode,[round(trial['geometryF1'],3) for trial in trials],flush=True)
    objectives = [float(np.mean([r['trials'][i]['geometryF1']-.15*r['trials'][i]['wrong']
                                 for r in rows])) for i in range(len(BIASES))]
    bias = BIASES[int(np.argmax(objectives))]
    write_json(root/'selection.json',dict(bias=bias,trials=BIASES,objectives=objectives,rows=rows))
    if bias:
        export(bias)
    print(dict(bias=bias,objectives=objectives),flush=True)


if __name__=='__main__':
    main()
