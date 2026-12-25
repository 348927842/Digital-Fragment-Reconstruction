"""Generate controlled cases, calibrate on separate sources and run offline evaluation."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from backend.fragmentation import cuts,fragment,photo,write_json
from backend.photo_library import grid_masks
from backend.reconstruction import ROOT,MODEL,EXAMPLE,load,run,score_candidates,find_multiscale,label,evaluate_case,write_image

from backend.reconstruction import comparison_calibration_path, model_digest

ASSETS=ROOT/'assets'
CASES=ASSETS/'comparison'
REPORT=ROOT/'docs/comparison'

def generate(folder,source,regular):
    rng=np.random.default_rng(source)
    size=195
    img=photo(source,size,[])
    cv2.line(img,(2,18),(193,176),(22,24,240),5)
    cv2.putText(img,'ARCHAEOLOGY',(3,104),cv2.FONT_HERSHEY_SIMPLEX,.7,(244,244,240),2)
    masks=list(grid_masks((size,size),3)) if regular else cuts(size,9,rng)
    order=rng.permutation(9); edges=[];pieces=[]
    inputs=folder/'input';inputs.mkdir(parents=True,exist_ok=True)
    for i,k in enumerate(order):
        m=masks[k]; angle=float(rng.choice([0,90,180,270]) if regular else rng.uniform(-180,180))
        tile,pose=fragment(img,m,angle)
        write_image(inputs/f'{i:03}.png',tile)
        pieces.append(dict(source=source,target=True,pose=pose))
        for j,l in enumerate(order[:i]):
            if np.count_nonzero(cv2.dilate(m.astype('uint8'),np.ones((3,3),np.uint8)) & masks[l])>=8:edges.append([j,i])
    truth=dict(edges=edges,pieces=pieces,targets=[source],area=size**2)
    write_json(folder/'truth.json',truth)
    return inputs,truth

def calibrate_thresholds(model_path,destination):
    torch.set_num_threads(2)
    net,_=load(model_path,'cpu')
    y=[]; vals={'pixel':[],'cnn':[]}
    for source in (601,602,603):
        for regular in (False,True):
            folder,truth=generate(destination/f'{source}-{int(regular)}',source,regular)
            _,tiles,cands=find_multiscale(folder)
            scores,_=score_candidates(cands,net,'cpu')
            y.extend(label(c,truth,tiles) for c in cands)
            for name in vals:vals[name].extend(scores[name])
    y=np.array(y)
    thresholds={}; details={}
    for name,scores in vals.items():
        scores=np.array(scores)
        # Same fixed operating point for each scorer, calibrated before evaluation.
        thresholds[name]=float(np.quantile(scores[y],.10))
        accepted=scores>=thresholds[name]
        details[name]=dict(recall=float(accepted[y].mean()),precision=float(y[accepted].mean()))
    write_json(comparison_calibration_path(model_path),dict(model_sha256=model_digest(model_path),thresholds=thresholds,validation=details,sources=[601,602,603], positives=int(y.sum()),count=len(y)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--calibrate-only', action='store_true')
    parser.add_argument('--photos', type=Path)
    parser.add_argument('--output', type=Path, default=REPORT/'real')
    parser.add_argument('--supplement-baseline', type=Path)
    args = parser.parse_args()
    if args.photos:
        from training.real_comparison import evaluate_photos,supplement_experiment
        if args.supplement_baseline:supplement_experiment(args.photos,args.output,args.supplement_baseline,args.model)
        else:evaluate_photos(args.photos,args.output,args.model)
        return
    calibrate_thresholds(args.model, REPORT/'validation')
    if args.calibrate_only:
        return
    tasks=[(tag,*generate(CASES/tag,701,regular)) for tag,regular in [('grid',True),('irregular',False)]]
    tasks.append(('example',EXAMPLE,json.loads((ASSETS/'regression.json').read_text())))
    for tag,folder,truth in tasks:
        out=REPORT/tag
        run(folder,out,model=args.model,compare=True)
        tiles=[cv2.imdecode(np.fromfile(p,np.uint8),-1) for p in sorted(folder.glob('*.png'))]
        rows=evaluate_case(folder,out,truth,tiles)
        write_json(out/'metrics.json',rows)
        print(tag, rows,flush=True)
if __name__=='__main__':main()
