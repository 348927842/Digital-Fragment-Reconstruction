"""Reconsider singleton poses on exposed component boundaries."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from backend.matching import trace, _arc_features
from backend.assembly import refine_bridge
from backend.reconstruction import project, residual, raster, describe_group
from backend.texture import richness

DEFAULTS = dict(width=6, probes=20, min_length=38, max_fit=1.35, max_shape=2.15,
                max_core=.006, max_overlap=.045, opposition=.82, max_mae=32,
                max_chamfer=1.6, min_bend=1.5, min_turn=.14, margin=.45, min_score=3.3,
                max_richness=.75, max_steps=8)


def complete(groups, tiles, candidates, scores, floor, opts, history):
    cfg=opts.completion
    singles={next(iter(g)) for g in groups if len(g)==1}
    cross=any("geometry" in c for c in candidates) and sum(len(g)>=2 for g in groups)>1
    if (not singles and not cross) or not any(len(g)>=opts.min_pieces for g in groups):
        return groups
    points=[trace(t) for t in tiles]
    data=[_arc_features(t,p) for t,p in zip(tiles,points)]
    normals=[n for _,n in data]
    colors=[b[:,:2].mean(1) for b,_ in data]
    areas=[np.count_nonzero(t[:,:,3]>127) for t in tiles]
    cores=[]
    for t in tiles:
        core=t.copy()
        core[:,:,3]=cv2.erode(t[:,:,3],np.ones((5,5),np.uint8))
        cores.append(core)
    links={}
    for k,c in enumerate(candidates):
        i,j=c['i'],c['j']
        if (not cross and not ({i,j}&singles)) or scores[k]<floor or c['length']<cfg['min_length']:continue
        if c['error']>cfg['max_fit'] or c['shape']>cfg['max_shape']:continue
        if {i,j}&singles and richness(c['patch'],opts.policy['texture'])>cfg['max_richness']:continue
        links.setdefault((i,j),[]).append(k)

    def outline(state):
        world={i:project(M,points[i]) for i,M in state.items()}
        samples=[]
        for i,P in world.items():
            other=[v for j,v in world.items() if i!=j]
            mask=cKDTree(np.vstack(other)).query(P)[0]>3 if other else np.ones(len(P),bool)
            n=normals[i]@state[i][:2,:2].T
            turn=np.linalg.norm(np.roll(n,6,0)-np.roll(n,-6,0),axis=1)
            samples.append(np.column_stack([P,n,colors[i],turn,np.full(len(P),i)])[mask])
        return np.vstack(samples)

    def structure(state):
        pts=np.vstack([project(M,points[i]) for i,M in state.items()]).astype('float32')
        rect=cv2.minAreaRect(pts)
        box=cv2.boxPoints(rect)
        distances=[]
        for a,b in zip(box,np.roll(box,-1,axis=0)):
            v=b-a
            distances.append(np.abs((pts-a)@(v[::-1]*[1,-1]))/max(1,np.linalg.norm(v)))
        fill=sum(areas[i] for i in state)/max(1,np.prod(rect[1]))
        return min(1,fill),np.mean(np.min(distances,axis=0)<3)

    def search(A,B):
        if id(A) not in cache:
            base=outline(A)
            cache[id(A)]=(A,base,cKDTree(base[:,:2]),structure(A),raster(A,tiles)[1])
        _,base,tree,(old_fill,old_border),old_overlap=cache[id(A)]
        if not len(base):return []
        proposals=[]
        for i in A:
            for j in B:
                for k in links.get(tuple(sorted((i,j))),[]):
                    c=candidates[k]
                    transform=c.get('refinement',c['T']) if len(B)>1 else c['T']
                    T=transform if i<j else np.linalg.inv(transform)
                    pose=A[i]@T@np.linalg.inv(B[j])
                    anchor=project((A if i<j else B)[c['i']],c['anchor'])
                    if i>j:anchor=project(pose,anchor)
                    if tree.query(anchor)[0]>max(12,c['length']*.35):continue
                    # Keep short accurate hypotheses competitive against long flat arcs.
                    proposals.append((np.sqrt(c['length'])/(c['shape']*c['error']+.01),k,pose))
        best=[]
        for _,k,T in sorted(proposals,reverse=True)[:cfg['probes']]:
            moved=refine_bridge(A,{j:T@M for j,M in B.items()},points,normals)
            c=candidates[k]
            state={**A,**moved}
            if residual(state[c['i']]@c['T'],state[c['j']],tiles[c['j']])>=7:continue
            edge=outline(moved)
            if not len(edge):continue
            d,idx=tree.query(edge[:,:2])
            touch=d<3
            if touch.sum()<cfg['min_length']:continue
            p,q=edge[touch],base[idx[touch]]
            opposed=(p[:,2:4]*q[:,2:4]).sum(1)<-.55
            if opposed.mean()<cfg['opposition']:continue
            # Endpoint corners alone can make a straight cut appear curved.
            arc=p[opposed,:2]
            bend=np.linalg.svd(arc-arc.mean(0),compute_uv=False)[-1]/np.sqrt(len(arc))
            if bend<cfg['min_bend']:continue
            back=cKDTree(edge[:,:2]).query(base[:,:2])[0]
            if (back<3).sum()<cfg['min_length']:continue
            chamfer=(d[touch].mean()+back[back<3].mean())/2
            turn=np.minimum(p[:,7],q[:,7]).mean()
            mae=np.abs(p[:,4:7]-q[:,4:7]).mean()
            if chamfer>cfg['max_chamfer'] or turn<cfg['min_turn'] or mae>cfg['max_mae']:continue
            if any(raster({i:P,j:Q},cores)[1]>cfg['max_core']*min(areas[i],areas[j])
                   for i,P in A.items() for j,Q in moved.items()):continue
            overlap=raster(state,tiles)[1]-old_overlap-(raster(moved,tiles)[1] if len(B)>1 else 0)
            ratio=overlap/sum(areas[j] for j in B)
            if ratio>cfg['max_overlap']:continue
            fill,border=structure(state)
            contacts=len({(x,y) for x,y in zip(p[:,8],q[:,8]) if ((p[:,8]==x)&(q[:,8]==y)).sum()>=15})
            length=min(touch.sum(),(back<3).sum())
            if len(A)>1 and len(B)>1:
                if contacts<2 or fill<.6 or mae>20 or opposed.mean()<.87:continue
            value=(length/28+2*turn+opposed.mean()-abs(chamfer-1)-c['error']
                   -.5*c['shape']-mae/60-12*ratio+min(2,contacts-1)
                   +1.5*(fill-old_fill)+2*(border-old_border))
            best.append((float(value),k,state))
        return sorted(best,key=lambda x:-x[0])

    groups=list(groups)
    for _ in range(cfg['max_steps']):
        cache={}
        options=[]
        for g,A in enumerate(groups):
            if len(A)<opts.min_pieces:continue
            for j in sorted(singles):
                for score,k,state in search(A,{j:np.eye(3)}):
                    options.append((score,g,state,[k]))
        def choose(items):
            for value,g,state,keys in sorted(items,key=lambda x:-x[0]):
                if value<cfg['min_score']:break
                added=set(state)&singles
                if any(v>=value-cfg['margin'] and added.intersection(s) and
                       (h!=g or any(residual(state[j],s[j],tiles[j])>=7 for j in added.intersection(s)))
                       for v,h,s,_ in items):continue
                if describe_group(state,tiles,candidates,scores,floor,opts)[-1]=='accepted':
                    return g,state,keys,value
        selected=choose(options)
        if not selected:
            beam=[]
            for i,j in links:
                if i in singles and j in singles:
                    beam.extend(search({i:np.eye(3)},{j:np.eye(3)}))
            joint=[]
            for pair_score,k,B in sorted(beam,key=lambda x:-x[0])[:cfg['width']]:
                if pair_score<cfg['min_score']:continue
                for g,A in enumerate(groups):
                    if len(A)<opts.min_pieces:continue
                    for score,l,state in search(A,B):
                        if score>=cfg['min_score']:
                            joint.append((score+.25*pair_score,g,state,[k,l]))
            selected=choose(joint)
        if not selected:break
        g,state,keys,value=selected
        left=set(groups[g])
        for idx,k in enumerate(keys):
            c=candidates[k]
            pair=[c['i'],c['j']]
            a,b=([pair[0]],[pair[1]]) if idx==0 and len(keys)==2 else (sorted(left),sorted(set(state)-left))
            history.append(dict(candidate=int(k),bridge=pair,left=a,right=b,support=[pair],
                                cnn=float(scores[k]),quality=value,contact=c['length'],
                                fit_error=c['error'],retry=True,completion=True))
        singles.difference_update(state)
        groups[g]=state
        groups=[s for h,s in enumerate(groups) if h==g or not set(s).intersection(state)]
        if not singles:break
    # A newly placed singleton may expose a second independent contact.
    while cross:
        cache={}
        proposals=[]
        for h,B in enumerate(groups):
            if len(B)<2:continue
            for g,A in enumerate(groups[:h]):
                if len(A)<2:continue
                for score,k,state in search(A,B):
                    if score>=cfg['min_score'] and describe_group(state,tiles,candidates,scores,floor,opts)[-1]=='accepted':
                        proposals.append((score,g,h,k,state))
        if not proposals:break
        score,g,h,k,state=max(proposals,key=lambda x:x[0])
        c=candidates[k]
        pair=[c['i'],c['j']]
        history.append(dict(candidate=int(k),bridge=pair,left=sorted(groups[g]),right=sorted(groups[h]),
                            support=[pair],cnn=float(scores[k]),quality=score,contact=c['length'],
                            fit_error=c['error'],retry=True,completion=True,physical_support=True))
        groups[g]=state
        groups.pop(h)
    return groups
