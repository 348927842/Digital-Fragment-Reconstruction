"""Compare frozen models on held-out candidates without tuning on test scores."""
import json
from pathlib import Path
import numpy as np
import torch
from backend.reconstruction import load, MODEL, comparison_thresholds
from training.train import input_tensor

root=Path('dataset/seams5000')
output=Path('models/seams5000')

def measure(scores,y,g,threshold):
    pred=scores>=threshold
    hits=int((pred & y).sum())
    order=np.lexsort((-scores,g))
    winners=order[np.r_[True,np.diff(g[order])!=0]]
    covered=winners[np.isin(g[winners],np.unique(g[y]))]
    return dict(candidates=len(y), positives=int(y.sum()),precision=hits/max(1,int(pred.sum())),
                recall=hits/max(1,int(y.sum())),f1=2*hits/max(1,int(pred.sum()+y.sum())),
                top1=float(y[covered].mean()),queries=len(covered))

@torch.inference_mode()
def evaluate(path):
    model,ck=load(path,torch.device('cuda'))
    values=[]
    for i,file in enumerate(sorted((root/'samples/test').glob('*.npz'))):
        with np.load(file) as z:
            x=z['x']
            logits=np.concatenate([model(input_tensor(x,slice(j,j+512),'cuda')).cpu().numpy()
                                   for j in range(0,len(x),512)])
            values.append((logits-.6*z['shape'],z['y'],z['group']+1000*i,z['regular']))
    scores,y,g,reg=map(np.concatenate,zip(*values))
    report=dict(threshold=ck['cnn'],comparison=comparison_thresholds(path))
    for key,mask in [('all',np.ones(len(y),bool)),('grid',reg),('irregular',~reg)]:
        report[key]=measure(scores[mask],y[mask],g[mask],ck['cnn'])
        report[key]['comparisonF1']=measure(scores[mask],y[mask],g[mask],report['comparison']['cnn'])['f1']
    return report

if __name__=='__main__':
    stats={'baseline':evaluate(MODEL),'new':evaluate(output/'deployment.pt')}
    (output/'test.json').write_text(json.dumps(stats,indent=2))
    print(stats)
