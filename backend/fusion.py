"""General E. Build a scored rigid-pose graph independently of C's merge policy."""
from time import perf_counter
import cv2
import numpy as np
from backend import grid
from backend.matching import trace, _arc_features
from backend.assembly import refine_bridge
from backend.reconstruction import residual, raster

DEFAULT = dict(min_length=24, floor=.60, seed=.69, margin=.022, core=.009,
               weights=(.34,.21,.14,.31), trials=600)


def signals(c):
    a,b=np.split(c['patch'].astype(np.float32),2)
    a=a[::-1]
    valid=c['valid']
    delta=b[0]-a[0]
    costs=[np.abs(delta[valid[0]]).mean()]
    for w in (3,5,8):
        ok=valid[:w].all(0)
        if ok.sum()>=6:
            slope=(a[0]-a[w-1]+b[w-1]-b[0])/(2*(w-1))
            costs.append(np.abs((delta-slope)[ok]).mean())
    def gradient(x,sign):
        gray=x[:4].mean(2)
        return np.stack([cv2.Sobel(gray,-1,1,0,scale=.125),
                         sign*cv2.Sobel(gray,-1,0,1,scale=.125)],2)[1:3]
    ok=cv2.erode(valid[:4].all(0).astype('uint8')[None],np.ones((1,3),np.uint8))[0].astype(bool)
    if ok.sum()<5:return np.exp(-np.mean(costs)/30),.5,0.
    u,v=gradient(a,-1)[:,ok],gradient(b,1)[:,ok]
    nu,nv=np.linalg.norm(u,axis=2),np.linalg.norm(v,axis=2)
    coherence=(u*v).sum(2)/(nu*nv+9)
    grad=.6*np.exp(-np.abs(u-v).mean()/15)+.2*(1+coherence.mean())
    texture=min(1.,min(nu.mean(),nv.mean())/11)
    return np.exp(-np.mean(costs)/30),grad,texture


def score_arcs(cands,logits,regular,cfg):
    by_arc={}
    rows=[]
    for k,c in enumerate(cands):
        if c['i'] in regular or c['j'] in regular or logits[k]<-9:continue
        g=c.get('geometry')
        if not g or c['length']<cfg['min_length'] or g['mismatch']>.45:continue
        geom=(g['coverage']+g['opposition']+g['complementary']+
              np.exp(-g['mismatch']*3)+np.exp(-g['chamfer']/2)+np.exp(-c['error']/2))/6
        pixel,grad,texture=signals(c)
        cnn=1/(1+np.exp(-(logits[k]+.6*c['shape'])/2.5))
        x=c['anchor']
        y=(x-c['T'][:2,2])@c['T'][:2,:2]
        arcs=[(i,*np.floor(p/20)) for i,p in ((c['i'],x),(c['j'],y))]
        features=np.array([geom,pixel,grad,cnn])
        prior=features@cfg['weights']
        for arc in arcs:by_arc.setdefault(arc,[]).append((prior,k))
        rows.append((k,features,texture,arcs,prior))
    result={}
    for k,F,t,arcs,prior in rows:
        c=cands[k]
        other=max((s for a in arcs for s,j in by_arc[a] if j!=k),default=0)
        ambiguity=max(0.,1-abs(prior-other)/.08)
        bend=min(1.,c['geometry']['curvature']/.32) if not c['straight'] else 0.
        w=np.array(cfg['weights'],float)
        w*= [(.55+1.25*bend)*(2-t),(.55+.65*t)*(1.4-.4*bend),
             (.45+t)*(1+ambiguity),1+.25*t]
        w/=w.sum()
        score=float(F@w)
        if score>=cfg['floor']:
            result[k]=dict(score=score,weights=w.tolist(),features=F.tolist(),
                           texture=float(t),ambiguity=float(ambiguity))
    return result


def assemble(tiles,indices,cands,rows,cfg,*,initial=None):
    """A trial must agree with the component poses and preserve existing joints."""
    groups=list(initial) if initial is not None else [{i:np.eye(3)} for i in indices]
    if not rows:return groups,[],[]
    contours=[trace(t)[::2] for t in tiles]
    normals=[_arc_features(t,p)[1] for t,p in zip(tiles,contours)]
    cores=[t.copy() for t in tiles]
    for t in cores:t[:,:,3]=cv2.erode(t[:,:,3],np.ones((5,5),np.uint8))
    area=[np.count_nonzero(t[:,:,3]>127) for t in tiles]
    history=[]
    rejected=set()
    budget=cfg['trials']
    def strength(k):
        c=cands[k]
        return rows[k]['score']+.08*np.log(c['length']/50)-.045*c['shape']
    ranked=sorted(rows,key=strength,reverse=True)
    while budget>0:
        owner={i:g for g,G in enumerate(groups) for i in G}
        options={}
        for k in ranked:
            c=cands[k];i,j=c['i'],c['j']
            a,b=owner[i],owner[j]
            if a==b:continue
            T=groups[a][i]@c['T']@np.linalg.inv(groups[b][j])
            if a>b:a,b,T=b,a,np.linalg.inv(T)
            options.setdefault((a,b),[]).append((k,T))
        moves=[]
        for (a,b),choices in options.items():
            A,B=groups[a],groups[b]
            for k,T in choices[:8]:
                key=(tuple(A),tuple(B),k)
                if key in rejected:continue
                support=set()
                competitor=-1
                for l,U in choices[:32]:
                    c=cands[l];i,j=c['i'],c['j']
                    v=i if i in B else j
                    if residual(T@B[v],U@B[v],tiles[v])<6:support.add((i,j))
                    else:competitor=max(competitor,strength(l))
                if len(support)<2:
                    if rows[k]['score']<cfg['seed'] or strength(k)-competitor<cfg['margin']:continue
                    if min(len(A),len(B))>1 and (strength(k)<.77 or cands[k]['length']<55):continue
                moves.append((strength(k)+.11*min(3,len(support)-1),a,b,k,T,key))
        for _,a,b,k,T,key in sorted(moves,key=lambda x:-x[0]):
            if budget<=0:break
            budget-=1
            rejected.add(key)
            A=groups[a]
            B=refine_bridge(A,{i:T@M for i,M in groups[b].items()},contours,normals)
            state={**A,**B}
            support=set()
            for l,_ in options[a,b]:
                c=cands[l];i,j=c['i'],c['j']
                if residual(state[i]@c['T'],state[j],tiles[j])<7:support.add((i,j))
            c=cands[k]
            if (c['i'],c['j']) not in support:continue
            if len(support)<2 and (rows[k]['score']<cfg['seed'] or
                    (min(len(A),len(B))>1 and strength(k)<.77)):continue
            if any(raster({i:P,j:Q},cores)[1]>cfg['core']*min(area[i],area[j])
                   for i,P in A.items() for j,Q in B.items()):continue
            if raster(state,tiles)[1]>.035*sum(area[i] for i in state):continue
            history.append(dict(candidate=k,bridge=[c['i'],c['j']],support=sorted(support),
                                contact=c['length'],fit_error=c['error'],quality=rows[k]['score'],**rows[k]))
            groups[a]=state
            groups.pop(b)
            break
        else:break
    edges={}
    for state in groups:
        if len(state)<3:continue
        for k in ranked:
            c=cands[k];i,j=c['i'],c['j']
            if i in state and j in state and residual(state[i]@c['T'],state[j],tiles[j])<7:
                edges.setdefault((i,j),rows[k]['score'])
    return groups,[(i,j,s) for (i,j),s in edges.items()],history


def solve(tiles,model,device,cands,logits,params=None):
    cfg={**DEFAULT,**(params or {})}
    start=perf_counter()
    regular={i for i,t in enumerate(tiles) if grid.rectangle(t) is not None}
    curved=sorted(set(range(len(tiles)))-regular)
    rows=score_arcs(cands,logits,regular,cfg)
    scoring=perf_counter()-start
    groups,edges,history,stats=grid.solve(tiles,model,device,{'adaptive':True})
    groups=[g for g in groups if regular.issuperset(g)]
    parts,seams,joins=assemble(tiles,curved,cands,rows,cfg)
    edges.extend(seams)
    scoring+=stats['scoring']
    stats.update(scoring=scoring,assembly=perf_counter()-start-scoring,
                 mode='mixed' if regular and curved else 'irregular' if curved else 'grid',
                 irregular=len(curved),arcCandidates=len(rows),
                 meanScore=float(np.mean([s for _,_,s in edges])) if edges else None)
    return groups+parts,edges,history+joins,stats


def choose_model_layout(tiles, original, tuned):
    """Use the workbench's blind seam checks on both complete sets of accepted outputs."""
    from backend.selection import best_low_risk, fragment_features, layout_quality

    def layouts(groups):
        for number, state in enumerate(groups):
            if len(state) >= 3:
                image, _, shift = raster(state, tiles)
                poses = {f"{i:03}.png": shift @ pose for i, pose in state.items()}
                yield number, image, poses

    features = [fragment_features(tile) for tile in tiles]
    areas = [int(np.count_nonzero(tile[:, :, 3] > 127)) for tile in tiles]
    choices = []
    for groups, _, history, _ in (original, tuned):
        quality = layout_quality(tiles, features, areas, history, layouts(groups))
        choices.append({"quality": quality or {}})
    return best_low_risk(choices) is choices[1]
