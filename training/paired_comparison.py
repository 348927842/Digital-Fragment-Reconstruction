"""Run matched photo cuts plus a one-pose counterfactual on the mixed example."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from backend.paired import paired_cuts
from backend.reconstruction import MODEL,comparison_thresholds,evaluate_case,find_multiscale,load,reconstruct,run,settings,write_json
from training.real_comparison import generate


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def load_tiles(folder):
    return [cv2.imdecode(np.fromfile(p,np.uint8),-1) for p in sorted(folder.glob('*.png'))]


def crossing(root,output):
    inputs,truth=generate(output,[root/'grass.png',root/'gravel.png'],731,missing=1,distractor=root/'brick.png')
    d='cpu';torch.set_num_threads(2)
    model,ck=load(MODEL,d)
    opts=settings(ck);opts.audit=True;opts.thresholds=comparison_thresholds(MODEL)
    prepared=find_multiscale(inputs)
    base=output/'baseline';masked=output/'blocked'
    reconstruct(inputs,base,opts,model,d,ck,prepared)
    candidates=read(base/'candidates.json')
    history=read(base/'soft/merges.json')
    sources=[p['source'] for p in truth['pieces']]
    first=next(h for h in history if len({sources[i] for i in h['left']+h['right']})>1)
    index=first['candidate']
    opts.blocked_pose=index
    reconstruct(inputs,masked,opts,model,d,ck,prepared)
    assert read(masked/'candidates.json')==candidates
    assert all(h['candidate']!=index for h in read(masked/'soft/merges.json'))
    write_json(output/'counterfactual.json',dict(first=first,pose=candidates[index],
        sources={i:sources[i] for i in first['left']+first['right']},
        competitors=[candidates[i] for i in first['competitors']],
        baseline=evaluate_case(inputs,base,truth,prepared[1],('soft',))[0],
        blocked=evaluate_case(inputs,masked,truth,prepared[1],('soft',))[0]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--photos',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    results={}
    for filename in ('page.png','brick.png','rocket.jpg'):
        case=a.output/Path(filename).stem
        meta=paired_cuts((a.photos/filename).read_bytes(),case,731)
        rows={}
        for cut in ('grid','irregular'):
            root=case/cut;inputs=root/'input';result=root/'output'
            run(inputs,result,compare=True)
            rows[cut]=evaluate_case(inputs,result,read(root/'truth.json'),load_tiles(inputs))
        results[filename]=dict(**meta,results=rows)
    write_json(a.output/'paired_metrics.json',results)
    crossing(a.photos,a.output/'mixed')

if __name__=='__main__':main()
