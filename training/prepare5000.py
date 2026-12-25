"""Prepare source-disjoint pairs of two-piece crops using the production matcher."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
from backend.fragmentation import fragment, cuts
from backend.matching import find_multiscale

root=Path('dataset/seams5000')
src=Path('dataset/coco2017/train2017')
seed=9137

def prepare(task):
    split, index, files = task
    path=root/'samples'/split/f'{index:04}.npz'
    if path.exists():return
    cv2.setNumThreads(1)
    rng=np.random.default_rng(seed+index+10000*['train','val','test'].index(split))
    rows=[]
    for step in range(0,len(files),2):
        tiles=[]; poses=[]
        regular=(index*25+step//2)%2==0
        for filename in files[step:step+2]:
            im=cv2.imread(str(src/filename))
            size=int(rng.choice([56,65,80,96]))
            if regular:
                im=cv2.resize(im,(2*size,2*size),interpolation=cv2.INTER_AREA)
                im=im[:size]
                mask=np.indices(im.shape[:2])[1]<size
                masks=[mask,~mask]
            else:
                im=cv2.resize(im,(size*2,size*2),interpolation=cv2.INTER_AREA)
                masks=cuts(size*2,2,rng)
            for mask in masks:
                tile,M=fragment(im,mask,rng.uniform(-180,180))
                tiles.append(tile);poses.append(np.asarray(M))
        _,_,cs=find_multiscale(None,inputs=([],tiles))
        for c in cs:
            i,j=c['i'],c['j']
            same=i//2==j//2
            h,w=tiles[j].shape[:2]
            corners=np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]])
            ok=same and np.linalg.norm(corners@(poses[i]@c['T']-poses[j])[:2].T,axis=1).mean()<7
            rows.append((c['patch'],ok,same,c['pixel'],c['shape'],step*4+i,regular))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**{k:np.asarray(v) for k,v in zip(['x','y','same','pixel','shape','group','regular'],zip(*rows))})
    tmp.replace(path)

if __name__=='__main__':
    files=sorted(p.name for p in src.glob('*.jpg'))
    assert len(files)==5000
    np.random.default_rng(seed).shuffle(files)
    splits=dict(train=files[:3500],val=files[3500:4250],test=files[4250:])
    root.mkdir(exist_ok=True)
    manifest=root/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==splits
    else:manifest.write_text(json.dumps(splits,indent=1))
    tasks=[(s,i,f[i:i+50]) for s,f in splits.items() for i in range(0,len(f),50)]
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(prepare,tasks)):print(i+1,'/100',flush=True)
    for s in splits:
        stats={}
        for file in sorted((root/'samples'/s).glob('*.npz')):
            with np.load(file) as z:
                y=z['y'];stats[file.stem]=dict(n=len(y),positive=int(y.sum()))
        (root/f'{s}_samples.json').write_text(json.dumps(stats))
        print(s,sum(x['n'] for x in stats.values()),sum(x['positive'] for x in stats.values()))
