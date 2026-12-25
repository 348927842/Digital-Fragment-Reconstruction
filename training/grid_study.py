"""Paired CPU trials on frozen development inputs."""
from training.experiments import Config, plan, index, generate, metrics, atomic, read, HOME
from backend import reconstruction as rec
import cv2, torch, sys, shutil
import numpy as np
from time import perf_counter
from pathlib import Path

ROOT=rec.ROOT/'evaluations/grid'
def cases():
    for n in (3,4,5,6):
        for mode in ('rotate','missing','noise'):
            yield f'grid{n}{mode}',Config(grid=True,count=1,pieces=n*n,missing=.2 if mode=='missing' else 0,
                    noise=.12 if mode=='noise' else 0,device='cpu',downstream=False,methods=['A','B','C'])
    yield 'gridIrregular',Config(count=1,device='cpu',downstream=False,methods=['A','B','C'])
    yield 'gridMixed',Config(grid=True,count=1,sources=2,device='cpu',downstream=False,methods=['A','B','C'])

def baseline():
    data=index()
    net,ck=rec.load(rec.MODEL,'cpu')
    for name,c in cases():
        dest=ROOT/name
        if (dest/'abc.json').exists():continue
        folder=dest/'input'
        if not folder.exists():
            truth,_=generate(folder,plan(data,c)[0],c,c.seed,data)
            rec.write_json(dest/'truth.json',truth)
        truth=read(dest/'truth.json')
        t=perf_counter()
        prep=rec.find_multiscale(folder)
        retrieval=perf_counter()-t
        a=rec.settings(ck)
        a.methods=['pixel','cnn','soft']
        a.thresholds=rec.comparison_thresholds(rec.MODEL)
        rec.reconstruct(folder,dest,a,net,'cpu',ck,prep)
        rows={}
        for k,m in zip('ABC',a.methods):
            groups=[g for g in read(dest/m/'groups.json') if g['reason']=='accepted']
            row,_=metrics(groups,truth,prep[1])
            timing=read(dest/'timing.json')['methods'][m]
            row.update(seconds=retrieval+timing['scoring']+timing['assembly'],candidateTime=retrieval,
                       scoring=timing['scoring'],assembly=timing['assembly'],feedback={})
            rows[k]=row
        atomic(dest/'abc.json',rows)
        print(name,truth['targets'],[r['geometryF1'] for r in rows.values()],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if 'baseline' in sys.argv:baseline()


def records(poses,edges):
    return [dict(poses={f'{i:03}.png':M.tolist() for i,M in g.items()},
                 seams=[[i,j,s] for i,j,s in edges if i in g and j in g],group=k)
            for k,g in enumerate(poses) if len(g)>=3]


def calibrate():
    from backend.grid import features,solve
    data=index()
    net,_=rec.load(rec.MODEL,'cpu')
    trials=[dict(weights=w,margin=m,floor=f) for w in
            ([.05,.75,.15,.05],[.1,.5,.25,.15],[.05,.4,.15,.4],[.1,.35,.45,.1])
            for m,f in ((.012,.49),(.004,.40),(.02,.54))]
    values=[]
    ids=plan(data,Config(count=5))[1:]
    for n,sources in zip((3,4,5,6),ids):
        folder=ROOT/f'cal{n}'/'input'
        if not folder.exists():
            truth,_=generate(folder,sources,Config(grid=True,pieces=n*n),4321,data)
            rec.write_json(folder.parent/'truth.json',truth)
        truth=read(folder.parent/'truth.json')
        tiles=[cv2.imread(str(f),-1) for f in sorted(folder.glob('*.png'))]
        prepared=features(tiles,net,'cpu')
        values.append([metrics(records(*solve(tiles,net,'cpu',p,prepared)[:2]),truth,tiles)[0]['geometryF1'] for p in trials])
    avg=np.mean(values,0)
    atomic(ROOT/'calibration.json',dict(ids=ids,results=values,trials=trials,mean=avg.tolist(),best=trials[int(avg.argmax())]))
    print(ids,avg,trials[int(avg.argmax())])


if __name__=='__main__' and 'calibrate' in sys.argv:calibrate()


def publish():
    net,ck=rec.load(rec.MODEL,'cpu')
    for name,c in cases():
        dest=ROOT/name
        if not (dest/'abc.json').exists():continue
        folder=dest/'input'
        files=sorted(folder.glob('*.png'))
        tiles=[cv2.imread(str(f),-1) for f in files]
        opts=rec.settings(ck)
        opts.methods=['fusion']
        opts.legacyE=True
        out=dest/'E'
        rec.reconstruct(folder,out,opts,net,'cpu',ck,(files,tiles,[]))
        truth=read(dest/'truth.json')
        groups=[g for g in read(out/'fusion/groups.json') if g['reason']=='accepted']
        row,_=metrics(groups,truth,tiles)
        timing=read(out/'timing.json')['methods']['fusion']
        overlap=sum(rec.raster({int(Path(n).stem):np.array(M) for n,M in g['poses'].items()},tiles)[1] for g in groups)
        assert not overlap
        row.update(overlapPixels=overlap,**timing,seconds=timing['scoring']+timing['assembly'],feedback={},candidates=0)
        from backend.grid import features,solve
        prepared=features(tiles,net,'cpu')
        ablation={}
        for label,w in [('pixel',[0,1,0,0]),('cnn',[0,0,0,1]),('withoutCNN',[.1,.5,.25,0])]:
            poses,edges,_,_=solve(tiles,net,'cpu',dict(weights=w),prepared)
            ablation[label]=metrics(records(poses,edges),truth,tiles)[0]['geometryF1']
        atomic(dest/'ablation.json',ablation)
        rows=read(dest/'abc.json')
        rows['E']=row
        root=HOME/name
        sample=root/'0'
        sample.mkdir(parents=True,exist_ok=True)
        for k,m in zip('ABCE',('pixel','cnn','soft','E/fusion')):
            r=rows[k]
            if k!='E':r.update(candidates=r.pop('candidateTime'))
            images=list((dest/m).glob('group_*.png'))
            r.update(groups=[int(f.stem.split('_')[1]) for f in images],semantic=0)
            for image in images:shutil.copyfile(image,sample/(k+image.name))
            atomic(sample/(k+'-poses.json'),[g for g in read(dest/m/'groups.json') if g['reason']=='accepted'])
        for file in ['input.jpg','truth.json']:shutil.copyfile(dest/file,sample/file)
        atomic(sample/'result.json',dict(ids=truth['targets'],missing=truth['missing'],methods=rows,cnnDevice='cpu'))
        atomic(root/'config.json',dict(c.model_dump(),methods=list('ABCE')))
        atomic(root/'status.json',dict(state='done',done=1,total=1,failed=0,device='cpu',elapsed=sum(v['seconds'] for v in rows.values())-2*rows['A']['candidates']-rows['B']['scoring']))
        print(name,round(row['geometryF1'],3),round(row['area'],3),round(row['utilization'],3),row['maximumCoreOverlap'],flush=True)


if __name__=='__main__' and 'publish' in sys.argv:publish()
