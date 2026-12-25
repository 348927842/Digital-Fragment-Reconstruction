"""Expanded source-disjoint experiment. Dataset preparation is separate from inference."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from backend.fragmentation import cuts,fragment,photo,write_json
from backend.matching import find_multiscale

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def generate(a):
    root=a.root
    if (root/'inputs').exists() or (root/'originals').exists():raise ValueError('Choose a fresh --root for generation')
    mode=getattr(a,'mode',None) or ('real' if a.images else 'synthetic')
    if mode!='synthetic' and not a.images:
        a.images=Path(__file__).resolve().parents[1]/'dataset/coco2017/train2017'
    if mode=='synthetic':a.images=None
    if a.images and not a.images.is_dir():raise ValueError('缺少真实训练图片，请手动导入 dataset/coco2017/train2017')
    from training.coco import BASE,INDEX,index
    forbidden=set()
    if a.images:
        if (BASE/'val2017').exists() and not INDEX.exists():raise ValueError('请先完成验证集索引')
        if INDEX.exists():forbidden={r.get('digest') for r in index()['rows'].values()}
    rng=np.random.default_rng(a.seed)
    originals=root/'originals'; originals.mkdir(parents=True,exist_ok=True)
    paths=[] if not a.images else sorted(p for p in a.images.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'))
    if a.images and not paths:raise ValueError('No source images')
    images=[]; provenance=[]; seen=set()
    for idx in rng.permutation(len(paths)) if paths else range(a.sources):
        index_id=int(idx)
        if paths and (paths[idx].resolve().is_relative_to((BASE/'val2017').resolve()) or 'val2017' in paths[idx].parts or hashlib.sha256(paths[idx].read_bytes()).hexdigest() in forbidden):
            raise ValueError('拒绝使用 COCO 验证图片训练')
        if paths:
            img=cv2.imdecode(np.fromfile(paths[idx],np.uint8),1)
            if img is None:continue
            img=cv2.resize(img,(384,384))
        else:img=photo(100000+a.seed+index_id,384,[])
        digest=hashlib.sha256(img.tobytes()).hexdigest()
        if digest in seen:continue
        seen.add(digest); sid=len(images)
        images.append(img); provenance.append(str(paths[idx].resolve()) if paths else f'synthetic:{100000+a.seed+index_id}')
        cv2.imwrite(str(originals/f'{sid:03}.png'),img)
        if len(images)==(a.sources//2 if mode=='mixed' else a.sources):break
    if mode=='mixed':
        if not images:raise ValueError('没有可用真实图片')
        for i in range(len(images),a.sources):
            image=photo(100000+a.seed+i,384,[])
            images.append(image);provenance.append(f'synthetic:{i}')
            cv2.imwrite(str(originals/f'{i:03}.png'),image)
    n=len(images); split1=round(.7*n); split2=split1+round(.15*n)
    pools=np.split(rng.permutation(n),[split1,split2])
    if min(map(len,pools))<6:raise ValueError('Need at least six distinct sources per split')
    feature=np.array([np.r_[im.mean((0,1)),im.std((0,1)),np.abs(cv2.Laplacian(im,cv2.CV_32F)).mean()] for im in images])
    feature=(feature-feature.mean(0))/np.maximum(feature.std(0),1e-6)
    manifest={'seed':a.seed,'type':mode,'sources':provenance,'splits':{}}
    for split,pool,batches in zip(['train','val','test'],pools,a.batches):
        pool=list(map(int,pool)); target_count=Counter(); noise_count=Counter(); tasks=[]
        for b in range(batches):
            pieces=([6,12,20,16,20][b%5] if split=='train' else [12,20][b%2])
            anchor=min(pool,key=lambda s:target_count[s])
            choices=[s for s in pool if s!=anchor]
            delta=lambda s:np.linalg.norm(feature[s]-feature[anchor])
            # Pair among least-used sources; alternate close and contrasting photos.
            partner=min(choices,key=lambda s:(target_count[s],delta(s) if b%3!=0 else -delta(s)))
            targets=[anchor,partner]; target_count.update(targets)
            available=[s for s in choices if s!=partner]; distract=[]
            for j in range(4):
                s=min(available,key=lambda s:(noise_count[s],delta(s) if j%2==0 else -delta(s)))
                distract.append(s);available.remove(s)
            noise_count.update(distract)
            size=int(65*np.sqrt(pieces)); entries=[]
            for s in targets+distract:
                img=cv2.resize(images[s],(size,size),interpolation=cv2.INTER_AREA)
                for attempt in range(10):
                    try:
                        if split=='train' and b%5==3:
                            from backend.photo_library import grid_masks
                            masks=list(grid_masks((size,size),4))
                        else:masks=cuts(size,pieces,rng)
                        break
                    except RuntimeError:
                        if attempt==9:raise
                missing=int(rng.integers(pieces))
                for k,m in enumerate(masks):
                    if s in distract and k!=missing:continue
                    angle=float(rng.uniform(-180,180))
                    tile,M=fragment(img,m,angle)
                    entries.append((tile,dict(source=s,cell=k,pose=M,angle=angle,area=int(m.sum()),target=s in targets,missing=k==missing),m))
            rng.shuffle(entries)
            modes=([4]+(['single'] if b%4==0 else []) if split=='train' else [0,2,4]+(['single'] if b%4==0 else []))
            for mode in modes:
                single=mode=='single'; target=targets[:1] if single else targets
                chosen=[p for p in entries if (p[1]['source'] in target and (single or not p[1]['missing'])) or (not single and p[1]['source'] in distract[:mode])]
                name=f'b{b:03}_n{pieces}_'+('single' if single else f'mix{mode}')
                folder=root/'inputs'/split/name;folder.mkdir(parents=True)
                edges=[]
                for i,(tile,meta,m) in enumerate(chosen):
                    cv2.imwrite(str(folder/f'{i:03}.png'),tile)
                    dilated=cv2.dilate(m.astype('uint8'),np.ones((3,3),np.uint8))
                    edges.extend([j,i] for j,(_,q,mask) in enumerate(chosen[:i]) if meta['source']==q['source'] and (dilated*mask).sum()>=8)
                write_json(root/'truth'/split/(name+'.json'),dict(area=size**2,targets=target,pieces=[p[1] for p in chosen],edges=edges))
                tasks.append(dict(name=name,targets=target,noise=[] if single else distract[:mode],pieces=pieces))
        manifest['splits'][split]=dict(pool=pool,tasks=tasks,uses={s:dict(target=sum(s in t['targets'] for t in tasks),noise=sum(s in t['noise'] for t in tasks)) for s in pool})
    write_json(root/'manifest.json',manifest)

def cache_task(args):
    root,folder=args; split=folder.parent.name
    target=root/'cache'/split/(folder.name+'.npz')
    files=sorted(folder.glob('*.png'))
    digest=hashlib.sha256((Path(__file__).resolve().parents[1]/'backend/matching.py').read_bytes())
    for p in files:digest.update(p.name.encode()+p.read_bytes())
    key=digest.hexdigest()
    if target.exists():
        with np.load(target) as z:
            if str(z['key'])==key:return
    _,_,cs=find_multiscale(folder)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.partial.npz')
    np.savez_compressed(tmp,key=key,**{field:np.stack([c[field] for c in cs]) for field in cs[0]})
    tmp.replace(target)

def prepare(a):
    folders=sorted((a.root/'inputs').glob('*/*'))
    with ProcessPoolExecutor(a.workers) as workers:
        for _ in workers.map(cache_task,[(a.root,f) for f in folders]):pass
    from backend.reconstruction import label
    manifest=read(a.root/'manifest.json')
    for split in ('train','val'):
        stats={};folder=a.root/'samples'/split;folder.mkdir(parents=True,exist_ok=True)
        for task in manifest['splits'][split]['tasks']:
            name=task['name']; truth=read(a.root/'truth'/split/(name+'.json'))
            _,tiles,cs=packed(a.root,split,name)
            y=np.array([label(c,truth,tiles) for c in cs])
            group=np.array([(int(c['i']),*(c['anchor']//24).astype(int)) for c in cs])
            same=[truth['pieces'][c['i']]['source']==truth['pieces'][c['j']]['source'] for c in cs]
            np.savez(folder/(name+'.npz'),x=np.stack([c['patch'] for c in cs]),y=y,same=same,
                     group=np.unique(group,axis=0,return_inverse=True)[1],pixel=[c['pixel'] for c in cs],shape=[c['shape'] for c in cs])
            counts=Counter(truth['pieces'][int(c[k])]['source'] for c in cs for k in ('i','j'))
            positive=Counter(truth['pieces'][int(c['i'])]['source'] for c,ok in zip(cs,y) if ok)
            stats[name]=dict(n=len(y),positive=int(y.sum()),endpoints=dict(counts),positive_sources=dict(positive))
        write_json(a.root/(split+'_samples.json'),stats)

def packed(root,split,name):
    files=sorted((root/'inputs'/split/name).glob('*.png')); tiles=[cv2.imread(str(f),-1) for f in files]
    with np.load(root/'cache'/split/(name+'.npz')) as z:
        arrays={k:z[k] for k in z.files if k!='key'}
    cs=[{k:(v[i].item() if v[i].ndim==0 else v[i]) for k,v in arrays.items()} for i in range(len(arrays['i']))]
    return files,tiles,cs

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generate','prepare']);p.add_argument('--root',type=Path,default=Path('dataset'))
    p.add_argument('--seed',type=int,default=9137);p.add_argument('--sources',type=int,default=100);p.add_argument('--images',type=Path)
    p.add_argument('--batches',nargs=3,type=int,default=[35,8,8]);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--mode',choices=['synthetic','real','mixed'])
    a=p.parse_args();globals()[a.stage](a)
