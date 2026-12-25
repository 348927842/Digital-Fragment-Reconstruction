"""Generate source-disjoint recursive-cut puzzles and private evaluation records."""
import json
from pathlib import Path
import cv2
import numpy as np

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2),encoding="utf8")

def cuts(size,count,rng):
    y,x=np.indices((size,size) if isinstance(size,int) else size)
    parts=[np.ones(x.shape,bool)]
    while len(parts)<count:
        index=np.argmax([m.sum() for m in parts])
        mask=parts.pop(index)
        for _ in range(300):
            angle=rng.uniform(0,np.pi)
            u=x*np.cos(angle)+y*np.sin(angle)
            v=y*np.cos(angle)-x*np.sin(angle)
            span=np.ptp(u[mask])
            line=np.quantile(v[mask],rng.uniform(.4,.6))+span*rng.uniform(.06,.13)*np.sin(u/span*rng.uniform(6,13)+rng.uniform(0,6))
            children=[mask&(v<line),mask&(v>=line)]
            if all(m.sum()>.27*mask.sum() and cv2.connectedComponents(m.astype('uint8'))[0]==2 and cv2.distanceTransform(np.pad(m.astype('uint8'),1),2,3).max()>8 for m in children):
                parts.extend(children); break
        else: raise RuntimeError("Could not cut a non-degenerate region")
    return parts

def photo(source,size,paths):
    if paths:
        return cv2.resize(cv2.imdecode(np.fromfile(paths[source],np.uint8),1),(size,size))
    rng=np.random.default_rng(30000+source)
    img=cv2.resize(rng.integers(55,205,(8,8,3),dtype=np.uint8),(size,size),interpolation=cv2.INTER_CUBIC)
    for i in range(45):
        p=rng.integers(size,size=(2,2))
        cv2.line(img,*p,tuple(map(int,rng.integers(30,200,3))),2,cv2.LINE_AA)
    cv2.putText(img,f"ARCHIVE {source}",(12,size//2),0,.7,(42,52,62),2)
    return img

def fragment(img,m,angle):
    y,x=np.where(m)
    M=cv2.getRotationMatrix2D((0,0),angle,1)
    pts=np.column_stack([x,y])@M[:,:2].T
    lo=np.floor(pts.min(0))-2
    M[:,2]=-lo
    wh=tuple((np.ceil(pts.max(0))-lo+3).astype(int))
    tile=cv2.warpAffine(np.dstack([img,255*m.astype('uint8')]),M,wh,flags=cv2.INTER_NEAREST)
    tile[tile[:,:,3]==0]=0
    return tile,np.linalg.inv(np.vstack([M,[0,0,1]])).tolist()

