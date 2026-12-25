"""GPU training with host-resident uint8 strips and validation-only calibration."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from backend.seam import Seam,device

def batches(root,split):
    files=sorted((root/'samples'/split).glob('*.npz'))
    if not files:raise ValueError('Run candidate preparation first')
    return files

def input_tensor(x,idx,d):
    return torch.from_numpy(x[idx]).to(d).permute(0,3,1,2).float()/255

def validation(model, root, d):
    scores=[]; labels=[]; groups=[]; pixels=[]; offset=0
    with torch.no_grad():
        for file in batches(root,'val'):
            with np.load(file) as z:
                x=z['x']; g=z['group']
                logits=np.concatenate([model(input_tensor(x,slice(i,i+128),d)).cpu().numpy() for i in range(0,len(x),128)])
                scores.append(logits-.6*z['shape']);labels.append(z['y'])
                groups.append(g+offset);pixels.append(z['pixel']);offset+=int(g.max())+1
    score,y,g,pixel=map(np.concatenate,(scores,labels,groups,pixels))
    f,t=scan(score,y)
    order=np.lexsort((-score,g)); ordered=g[order]
    winners=order[np.r_[True,ordered[1:]!=ordered[:-1]]]
    positive=np.unique(g[y]); covered=winners[np.isin(g[winners],positive)]
    hard=(~y)&(pixel<=np.quantile(pixel[~y],.1))
    def point(th):
        tp=int((y & (score>=th)).sum())
        return [tp/max(1,int((score>=th).sum())),tp/max(1,int(y.sum()))]
    precision,recall=point(t)
    return dict(accuracy=float(((score>=t)==y).mean()),precision=precision,recall=recall,
                f1=2*precision*recall/max(1e-12,precision+recall),pr=[point(x) for x in np.quantile(score,np.linspace(0,1,51))],f05=f,threshold=t,first=float(y[covered].mean()),hard_false_accept=float((score[hard]>=t).mean()),
                hard_count=int(hard.sum()),covered_queries=len(covered))

def scan(score,y):
    return max((float(1.25*y[score>=t].sum()/((score>=t).sum()+.25*y.sum())),float(t))
               for t in np.quantile(score,np.linspace(0,1,301)))

def train(a, monitor=None):
    torch.manual_seed(a.seed);torch.set_num_threads(2)
    d=device(a.device)
    if monitor and a.device=='cuda' and d.type!='cuda':raise RuntimeError('CUDA unavailable')
    if d.type=='cuda':torch.cuda.reset_peak_memory_stats()
    a.output=getattr(a,'output',None) or a.root
    a.output.mkdir(parents=True,exist_ok=True)
    resume=monitor and monitor.resume
    if not resume and any((a.output/name).exists() for name in ['best.pt','expanded.pt','training.json','epoch8.pt','epoch16.pt','epoch24.pt']):
        raise ValueError('训练输出已存在，请指定新的 --output')
    start=time.perf_counter(); model=Seam().to(d)
    patches=[];labels=[];pairs=[]; count=0
    for path in batches(a.root,'train'):
        with np.load(path) as data:
            y=data['y']; g=data['group']; pixel=data['pixel']
            shape=data['shape'];texture=data['x'].std(axis=(1,2)).mean(axis=1)
            same=data['same'] if 'same' in data else np.zeros(len(y),bool)
            for group in np.unique(g[y]):
                idx=np.flatnonzero(g==group)
                neg=idx[~y[idx]]; hard=np.unique(np.r_[neg[np.argsort(pixel[neg])[:3]],neg[np.argsort(shape[neg])[:2]],neg[np.argsort(texture[neg])[:1]]])
                for subset,cost in [(neg[same[neg]],pixel),(neg[~same[neg]],shape),(neg,-texture)]:
                    if len(subset):hard=np.union1d(hard,subset[np.argmin(cost[subset])])
                pairs.extend((count+pos,count+n) for pos in idx[y[idx]] for n in hard)
            patches.append(data['x']);labels.append(y);count+=len(y)
    x=np.concatenate(patches);y=np.concatenate(labels);del patches,labels
    pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
    val_count=sum(v['n'] for v in json.loads((a.root/'val_samples.json').read_text()).values())
    full_bytes=(count+val_count)*int(np.prod(x.shape[1:]))*4
    print('Full resident float32 train + validation strips (MiB)',round(full_bytes/2**20,1),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr); losses=[]
    amp=d.type=='cuda' and a.amp
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    rounds=[]; best=None
    step=0; order=None; total=0.
    if resume:
        state=torch.load(a.output/'checkpoint.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        if d.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'])
        rounds,best,order,step,total=(state[k] for k in ('rounds','best','order','step','total'))
        losses=[r['loss'] for r in rounds]
        start-=state['elapsed']
    def checkpoint():
        monitor.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if d.type=='cuda' else None,
            rounds=rounds,best=best,order=order,step=step,total=total,elapsed=time.perf_counter()-start))
    if monitor:monitor.ready(d,amp,rounds,count)
    for epoch in range(len(rounds),getattr(a,'epochs',8)):
        if order is None:order=torch.randperm(count)
        for idx in order[step:].split(a.batch):
            if monitor:
                start+=monitor.control(epoch,step,total,checkpoint)
            idx=idx.numpy()
            with torch.autocast('cuda',enabled=amp):
                logits=model(input_tensor(x,idx,d)).float()
            loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(y[idx]).to(d).float())
            if len(pairs):
                p,n=pairs[torch.randint(len(pairs),(32,)).numpy()].T
                loss+=.5*nn.functional.softplus(model(input_tensor(x,n,d))-model(input_tensor(x,p,d))).mean()
            opt.zero_grad();scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            total+=loss.item()*len(idx);step+=len(idx)
        losses.append(total/count)
        model.eval()
        row=dict(epoch=epoch+1,loss=losses[-1],**validation(model,a.root,d))
        model.train();rounds.append(row)
        snapshot=dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},cnn=row['threshold'],epoch=epoch+1)
        if epoch+1 in (8,16,24):torch.save(snapshot,a.output/f'epoch{epoch+1}.pt')
        if best is None or row['f05']>best['f05']:
            best=row
            if monitor:monitor.snapshot(snapshot)
            else:torch.save(snapshot,a.output/'best.pt')
        step=0;total=0.;order=None
        if monitor:
            checkpoint()
            monitor.epoch(row,best)
        print(row,flush=True)
        if epoch+1-best['epoch']>=a.patience:break
    peak=torch.cuda.max_memory_allocated() if d.type=='cuda' else None
    info=dict(device=str(d),name=torch.cuda.get_device_name() if peak else 'CPU',torch=str(torch.__version__),candidates=count,
              positive=int(y.sum()),negative=int((~y).sum()),ranking_pairs=len(pairs),epochs=len(rounds),batch_size=a.batch,seed=a.seed,optimizer="AdamW",lr=a.lr,amp=amp,patience=a.patience,loss=losses,rounds=rounds,best_epoch=best['epoch'],
              elapsed_seconds=time.perf_counter()-start,peak_allocated_bytes=peak,full_float_bytes=full_bytes)
    torch.save(dict(weights=model.cpu().state_dict()),a.output/'expanded.pt')
    (a.output/'training.json').write_text(json.dumps(info,indent=2));print(info)

def calibrate(a):
    d=device(a.device);torch.set_num_threads(2)
    baseline=torch.load(a.template,map_location='cpu')
    source=a.output or a.root
    ck=torch.load(source/'best.pt',map_location='cpu')
    model=Seam().to(d);model.load_state_dict(ck['weights']);model.eval()
    stats=validation(model,a.root,d)
    shift=stats['threshold']-baseline['cnn']
    policy={k:v+shift if k in ('floor','weak','strong','seed') else v for k,v in baseline['policy'].items()}
    retry=dict(baseline['retry'])
    retry['quality']+=shift
    if (source/'deployment.pt').exists():raise ValueError('部署权重已存在，拒绝覆盖')
    torch.save(dict(weights=ck['weights'],cnn=stats['threshold'],pixel=baseline['pixel'],policy=policy,retry=retry),source/'deployment.pt')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['train','calibrate'])
    p.add_argument('--root',type=Path,default=Path('dataset'))
    p.add_argument('--output',type=Path)
    p.add_argument('--template',type=Path,default=Path(__file__).resolve().parents[1]/'assets/model.pt')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    if a.epochs<1:p.error('--epochs must be positive')
    globals()[a.stage](a)
