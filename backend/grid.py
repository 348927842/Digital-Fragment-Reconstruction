"""E: oriented rectangular edge graph. No ground-truth or filenames."""
from time import perf_counter
import cv2
import numpy as np
import torch
from backend.seam import tensor

DEFAULT=dict(weights=[.1,.5,.25,.15],width=6,steps=50000,floor=.40,margin=.004)
DIR=((0,-1),(1,0),(0,1),(-1,0))


def rectangle(tile):
    mask=np.uint8(tile[:,:,3]>=254)
    pts=cv2.findNonZero(mask)
    if pts is None:return
    center,(w,h),angle=cv2.minAreaRect(pts)
    if min(w,h)<16:return
    rect=np.count_nonzero(mask)/(w*h)
    if rect<.93:return
    contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    poly=cv2.approxPolyDP(contour,1.8,True)[:,0].astype(float)
    if len(poly)!=4:return
    sides=np.roll(poly,-1,axis=0)-poly
    unit=sides/np.linalg.norm(sides,axis=1)[:,None]
    if np.abs((unit*np.roll(unit,1,axis=0)).sum(1)).max()>.13:return
    R=cv2.getRotationMatrix2D((0,0),angle,1)[:,:2]
    p=(contour[:,0]-center)@R.T
    deviation=np.abs(np.abs(p)-[w/2,h/2]).min(1).mean()
    if deviation>1.05:return
    # Alpha area is invariant to rotation, unlike the bounding box of pixel centres.
    length=np.maximum(1,np.rint(np.array([w,h])*np.sqrt(mask.sum()/(w*h)))).astype(int)
    return np.array(center),R,tuple(length),float(min(1,rect)*np.exp(-deviation/3))


def strips(tile,box):
    center,R,(w,h),_=box
    y,x=np.indices((h,w))
    xy=(np.stack([x,y],2)-[(w-1)/2,(h-1)/2])@R+center
    pixels=cv2.remap(tile,xy.astype('float32'),None,cv2.INTER_NEAREST)
    result=[]
    for d in range(4):
        band=np.rot90(pixels,d)[:8,1:-1]
        # Nearest sampling and strict alpha prevent transparent colour bleed.
        band=band[:,np.rint(np.linspace(0,band.shape[1]-1,48)).astype(int)]
        result.append(band)
    return result


def features(tiles,model,device):
    boxes=[rectangle(t) for t in tiles]
    ids=[i for i,b in enumerate(boxes) if b is not None]
    if len(ids)<2:return boxes,[],np.empty((0,4))
    edges=[(i,d) for i in ids for d in range(4)]
    bands=np.array([b for i in ids for b in strips(tiles[i],boxes[i])])
    lengths=np.array([boxes[i][2][d%2] for i,d in edges])
    keys=[];rows=[]
    for l,(i,d) in enumerate(edges):
        js=[j for j in range(l+1,len(edges)) if i!=edges[j][0] and abs(lengths[l]-lengths[j])<=2]
        if not js:continue
        a=bands[l:l+1].astype('float32')
        b=bands[js,:,::-1].astype('float32')
        valid=(a[...,3]==255)&(b[...,3]==255)
        # Use one common, fully opaque normal profile per sampled position.
        ok=valid.all(1)
        A,B=a[...,:3],b[...,:3]
        def mean(x):
            return (np.abs(x).mean(-1)*ok).sum(1)/np.maximum(1,ok.sum(1))
        delta=B[:,0]-A[:,0]
        cost=mean(delta)
        for n in (3,5,8):
            slope=((A[:,0]-A[:,n-1])+(B[:,n-1]-B[:,0]))/(2*(n-1))
            cost+=mean(delta-slope)/3
        pixel=np.exp(-cost/48)
        def gradients(z):
            gray=z.mean(3)
            return np.stack([[cv2.Sobel(g,cv2.CV_32F,dx,1-dx,scale=.125)[1:4].mean(0)
                              for dx in (1,0)] for g in gray],axis=0).transpose(0,2,1)
        u,v=gradients(A),gradients(B)
        u[:,:,1]*=-1
        ok=ok & np.roll(ok,1,1)&np.roll(ok,-1,1)
        cosine=(u*v).sum(2)/(np.linalg.norm(u,axis=2)*np.linalg.norm(v,axis=2)+4)
        grad=.5*np.exp(-mean(u-v)/15)+.5*((cosine+1)*ok).sum(1)/np.maximum(1,2*ok.sum(1))
        patches=np.concatenate([np.broadcast_to(A,B.shape)[:,::-1],B],1)
        patches=np.where(ok[:,None,:,None],patches,0)[:,:,::2].astype('uint8')
        with torch.inference_mode():
            cnn=torch.sigmoid(model(tensor(patches,device))/3).cpu().numpy()
        for t,j in enumerate(js):
            if ok[t].sum()<32:continue
            k,e=edges[j]
            geom=min(boxes[i][3],boxes[k][3])*np.exp(-abs(lengths[l]-lengths[j])/5)
            keys.append((i,d,k,e))
            rows.append([geom,pixel[t],grad[t],cnn[t]])
    return boxes,keys,np.array(rows).reshape(-1,4)


def solve(tiles,model,device,params=None,prepared=None):
    cfg={**DEFAULT,**(params or {})}
    start=perf_counter()
    boxes,keys,X=prepared if prepared is not None else features(tiles,model,device)
    weights=np.array(cfg['weights'])
    scores=X@(weights/weights.sum())
    if cfg.get('adaptive') and len(keys):
        # Ambiguous straight cuts have little geometric discrimination.
        # Prefer gradient continuation over the CNN logit for close alternatives.
        best={}
        for (i,d,j,e),v in zip(keys,scores):
            for a in ((i,d),(j,e)):best.setdefault(a,[]).append(v)
        gaps={a:np.diff(sorted(vals)[-2:])[0] if len(vals)>1 else 1 for a,vals in best.items()}
        for n,(i,d,j,e) in enumerate(keys):
            uncertainty=max(0.,1-min(gaps[i,d],gaps[j,e])/.04)
            scores[n]+=.035*uncertainty*(X[n,2]-X[n,3])
    rank={};links={}
    for (i,d,j,e),s in zip(keys,scores):
        for a,b in [((i,d),(j,e)),((j,e),(i,d))]:
            rank.setdefault(a,[]).append((float(s),b))
            links[a,b]=float(s)
    for values in rank.values():values.sort(reverse=True)
    scoring=perf_counter()-start
    def quality(a,b):
        s=links.get((a,b),-1)
        if s<cfg['floor']:return -1
        gap=min(s-next((v for v,x in rank[k] if x!=other),0)
                for k,other in [(a,b),(b,a)])
        return s-cfg['floor']+min(.12,2*gap)
    def around(pos):
        for d,(x,y) in enumerate(DIR):yield d,(pos[0]+x,pos[1]+y)
    def local(layout,p,node):
        i,r=node
        vals=[]
        for d,q in around(p):
            if q not in layout:continue
            j,t=layout[q]
            a,b=(i,(d-r)%4),(j,(d+2-t)%4)
            vals.append(quality(a,b))
        if not vals or min(vals)<-.12:return -1
        return sum(vals)+.09*(len(vals)-1)
    def objective(layout):
        return sum(local(layout,p,v) for p,v in layout.items())/2
    budget=cfg['steps']
    unused=set(range(len(tiles)))
    groups=[];history=[];evidence=[]
    seeds=[]
    for (a,b),s in links.items():
        if a>b or rank[a][0][1]!=b or rank[b][0][1]!=a:continue
        if any(len(rank[k])>1 and s-rank[k][1][0]<cfg['margin'] for k in (a,b)):continue
        seeds.append((quality(a,b),a,b))
    for value,(i,d),(j,e) in sorted(seeds,reverse=True):
        if value<=0 or i not in unused or j not in unused or budget<=0:continue
        beam=[(value,{(0,0):(i,0),DIR[d]:(j,(d+2-e)%4)})]
        best=beam[0]
        while beam and budget>0:
            expanded={}
            for val,state in beam:
                left=unused-{v[0] for v in state.values()}
                for p,(k,r) in state.items():
                    for side,q in around(p):
                        if q in state:continue
                        a=(k,(side-r)%4)
                        for s,(z,h) in rank.get(a,[])[:4]:
                            if budget<=0:break
                            budget-=1
                            if z not in left:continue
                            node=(z,(side+2-h)%4)
                            gain=local(state,q,node)
                            if gain<=.07:continue
                            if sum(t in state for _,t in around(q))==1:
                                if rank[a][0][1]!=(z,h) or rank[z,h][0][1]!=a:continue
                                if min((s-rank[x][1][0] for x in (a,(z,h)) if len(rank[x])>1),default=1)<cfg['margin']:continue
                            trial={**state,q:node}
                            expanded[tuple(sorted(trial.items()))]=(val+gain,trial)
            beam=sorted(expanded.values(),key=lambda x:-x[0])[:cfg['width']]
            if beam and beam[0][0]>best[0]:best=beam[0]
        state=best[1]
        if len(state)<3:continue
        # Transactional pair swaps. Keep the previous layout on any broken loop.
        opt=objective(state)
        for p in list(state):
            for q in list(state):
                if p>=q or budget<=0:continue
                budget-=1
                swap={**state,p:state[q],q:state[p]}
                if any(local(swap,t,u)<0 for t,u in swap.items()):continue
                score=objective(swap)
                if score>opt+.01:state,opt=swap,score
        widths={};heights={}
        for (x,y),(k,r) in state.items():
            w,h=boxes[k][2][::(-1 if r%2 else 1)]
            widths[x]=max(w,widths.get(x,0))
            heights[y]=max(h,heights.get(y,0))
        poses={}
        for (x,y),(k,r) in state.items():
            center,R,_,_=boxes[k]
            M=np.eye(3)
            M[:2,:2]=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),r)@R
            M[:2,2]=[sum(v for u,v in widths.items() if u<x)+(widths[x]-1)/2,
                      sum(v for u,v in heights.items() if u<y)+(heights[y]-1)/2]-M[:2,:2]@center
            poses[k]=M
        # The rigid inverse of a raster rotation can protrude by one pixel.
        # Separate only colliding grid boundaries, never overwrite a neighbour.
        from backend.reconstruction import raster
        if len(poses)>1:
            for attempt in range(3):
                if raster(poses,tiles)[1]==0:break
                gaps=[set(),set()]
                for p,(k,_) in state.items():
                    for q,(z,_) in state.items():
                        if p>=q or max(abs(p[a]-q[a]) for a in (0,1))>1:continue
                        if raster({k:poses[k],z:poses[z]},tiles)[1]:
                            axis=0 if p[0]!=q[0] else 1
                            gaps[axis].add(min(p[axis],q[axis]))
                for p,(k,_) in state.items():
                    for axis in (0,1):
                        poses[k][axis,2]+=sum(x<p[axis] for x in gaps[axis])
            if raster(poses,tiles)[1]:continue
        for p,(k,r) in state.items():
            for side,q in around(p):
                if q not in state or p>=q:continue
                z,h=state[q]
                s=links[(k,(side-r)%4),(z,(side+2-h)%4)]
                evidence.append((k,z,s))
                history.append(dict(bridge=[k,z],quality=s,grid=True,direction=side))
        unused.difference_update(poses)
        groups.append(poses)
    groups.extend({i:np.eye(3)} for i in sorted(unused))
    return groups,evidence,history,dict(scoring=scoring,assembly=perf_counter()-start-scoring,
        threshold=cfg['floor'],rectangles=sum(b is not None for b in boxes),edges=len(keys),
        meanScore=float(np.mean([s for _,_,s in evidence])) if evidence else None,
        steps=cfg['steps']-budget)
