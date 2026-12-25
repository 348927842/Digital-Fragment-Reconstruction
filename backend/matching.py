"""Continuous rigid hypotheses from reversed, arc-length sampled contour windows."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

def trace(tile):
    mask=np.uint8(tile[:,:,3]>127)
    contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)[:,0].astype(float)
    if cv2.contourArea(contour.astype('float32'),oriented=True)>0: contour=contour[::-1]
    closed=np.vstack([contour,contour[:1]])
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
    t=np.arange(0,arc[-1],1.)
    return np.column_stack([np.interp(t,arc,closed[:,k]) for k in (0,1)])

def windows(contour,length):
    idx=(np.arange(0,len(contour),3)[:,None]+np.linspace(0,length,24).astype(int))%len(contour)
    return contour[idx]

def descriptor(w):
    v=w[:,-1]-w[:,0]
    axis=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1)
    z=w-w[:,:1]
    return np.concatenate([(z*axis[:,None]).sum(2),(z*axis[:,None,::-1]*[-1,1]).sum(2)],1)

def fit(src,dst):
    a=src-src.mean(0); b=dst-dst.mean(0)
    theta=np.arctan2(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0]),np.sum(a*b))
    c,s=np.cos(theta),np.sin(theta)
    R=np.array([[c,-s],[s,c]])
    return np.vstack([np.column_stack([R,dst.mean(0)-R@src.mean(0)]),[0,0,1]])

def _arc_features(tile,contour,with_validity=False):
    # Sample inward along a smoothed contour normal, also at narrow tips.
    tangent=np.roll(contour,-3,axis=0)-np.roll(contour,3,axis=0)
    normal=tangent[:,::-1]*[1,-1]/np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),.01)
    p=np.rint(contour[:,None]+np.arange(1,9)[None,:,None]*normal[:,None]).astype(int)
    bounds=np.array(tile.shape[1::-1])-1
    inside=((p>=0)&(p<=bounds)).all(axis=-1)
    p=np.clip(p,0,bounds)
    samples=tile[p[:,:,1],p[:,:,0]]
    if with_validity:
        return samples[:,:,:3],normal,inside&(samples[:,:,3]>127)
    return samples[:,:,:3],normal

def _extend(i,j,center,other,length,contours,bands,normals,validity,straight=False,diagnostics=None):
    a,b=contours[i],contours[j]
    offsets=np.arange(-90,91)
    u=(center+offsets)%len(a); v=(other-offsets)%len(b)
    A,B=a[u],b[v]
    central=np.abs(offsets)<=length//2
    T=fit(B[central],A[central])
    record=None
    if diagnostics is not None:
        record=dict(i=i,j=j,initial=T.tolist(),stage='extension')
        diagnostics.append(record)
    for _ in range(2):
        delta=B@T[:2,:2].T+T[:2,2]-A
        dist=np.linalg.norm(delta,axis=1)
        opposed=(normals[j][v]@T[:2,:2].T*normals[i][u]).sum(1)<-.45
        good=(dist<3.0)&opposed
        # Smooth isolated raster defects; stop extending at a sustained gap.
        bad=np.convolve((~good).astype(int),np.ones(5,dtype=int),'same')>=4
        left=np.flatnonzero(bad[:90]); right=np.flatnonzero(bad[91:])
        selected=good&(offsets>(left[-1]-90 if len(left) else -91))&(offsets<(right[0]+1 if len(right) else 91))
        if selected.sum()<8:return None
        T=fit(B[selected],A[selected])
    if record is not None:record.update(stage="valid_pixels",T=T.tolist())
    ids=np.flatnonzero(selected)
    take=ids[np.linspace(0,len(ids)-1,24).astype(int)]
    top=bands[i][u[take]].transpose(1,0,2)
    lower=bands[j][v[take]].transpose(1,0,2)
    err=float(np.linalg.norm(B[selected]@T[:2,:2].T+T[:2,2]-A[selected],axis=1).mean())
    valid=validity[i][u[take]].T & validity[j][v[take]].T
    if valid[0].sum()<12:
        return None
    pixel=float(np.abs(top[0,valid[0]].astype(float)-lower[0,valid[0]]).mean())
    # Neutralize invalid pairs in the existing 16-row CNN strip.
    if not valid.all():
        top=np.where(valid[:,:,None],top,0)
        lower=np.where(valid[:,:,None],lower,0)
    # Penalise weak geometric evidence on nearly straight runs.
    pts=A[selected]; bend=np.linalg.svd(pts-pts.mean(0),compute_uv=False)[1]/np.sqrt(len(pts))
    shape=err+18/len(ids)+(1.5 if straight else 1/max(.25,bend))
    if record is not None:record["stage"]="before_cap"
    return dict(i=i,j=j,T=T,valid=valid,arc=(u[take],v[take]),straight=straight,shape=float(shape),pixel=pixel,patch=np.concatenate([top[::-1],lower]),anchor=pts.mean(0),length=int(len(ids)),error=err)

def straight_arcs(contour):
    """Use corner-bounded straight spans so featureless edges get a proposal."""
    polygon=cv2.approxPolyDP(contour.astype(np.float32),1.15,True)[:,0]
    if len(polygon)<3:
        return []
    indices=cKDTree(contour).query(polygon)[1]
    arcs=[]
    for start,end in zip(indices,np.roll(indices,-1)):
        length=int((end-start)%len(contour))
        if length<29:
            continue
        arc=contour[(start+np.arange(length+1))%len(contour)]
        chord=arc[-1]-arc[0]
        if np.linalg.norm(chord)<.95*length:
            continue
        arcs.append(((start+length//2)%len(contour),length))
    return arcs


def rank_local(options):
    # Within a geometric tier let the masked seam difference decide priority.
    # Remaining hypotheses still go to CNN and global consistency checks.
    queue=sorted(options,key=lambda c:c['shape'])
    while queue:
        cutoff=queue[0]['shape']+.5
        end=next((i for i,c in enumerate(queue) if c['shape']>cutoff),len(queue))
        yield from sorted(queue[:end],key=lambda c:c['pixel'])
        queue=queue[end:]


def find_multiscale(folder,diagnostics=None,*,owners=None,poses=None,probe_limit=5,geometry=True,pure=False,raw_contours=None,inputs=None,alternatives=0,stages=None):
    if inputs is None:
        files=sorted(folder.glob('*.png'))
        tiles=[cv2.imdecode(np.fromfile(f,np.uint8),-1) for f in files]
    else:
        files,tiles=inputs
    if not tiles or any(t is None or t.ndim!=3 or t.shape[2]!=4 for t in tiles):raise ValueError('Expected RGBA fragments')
    contours=[trace(t) for t in tiles]
    bands,normals,validity=zip(*[_arc_features(t,c,True) for t,c in zip(tiles,contours)])
    exposed=[np.ones(len(c),bool) for c in contours]
    if poses is not None:
        world=[c@poses[i][:2,:2].T+poses[i][:2,2] for i,c in enumerate(contours)]
        for i,c in enumerate(world):
            neighbors=[p for j,p in enumerate(world) if j!=i and owners[j]==owners[i]]
            if neighbors:exposed[i]=cKDTree(np.vstack(neighbors)).query(c)[0]>3
    pairs={}
    for length in ((22,40) if owners is not None else (12,22,40,64)):
        ws=[windows(c,length) for c in contours]
        def features(i,reverse):
            w=ws[i]; centers=np.arange(len(w))*3+length//2
            off=np.linspace(-length//2,length//2,8).astype(int)
            col=bands[i][(centers[:,None]+off)%len(contours[i]),:2].mean(2)
            if reverse:w=w[:,::-1]; col=col[:,::-1]
            if pure:return descriptor(w)/np.sqrt(24)
            return np.c_[descriptor(w)/np.sqrt(24),col.reshape(len(w),-1)/20]
        trees=[cKDTree(features(i,True)) for i in range(len(ws))]
        for i,w in enumerate(ws):
            x=features(i,False)
            reverse_tree = cKDTree(x) if alternatives and not pure and length in (12,22) else None
            for j in range(i+1,len(ws)):
                if owners is not None and owners[i]==owners[j]:continue
                distance,k=trees[j].query(x,k=min(8 if owners is not None else 3,len(ws[j])))
                distance=np.asarray(distance).reshape(len(x),-1)
                k=np.asarray(k).reshape(len(x),-1)
                used=set()
                for u in np.argsort(distance[:,0]):
                    if not exposed[i][(u*3+length//2)%len(contours[i])]:continue
                    zone=int(u*3//32)
                    if zone in used:continue
                    used.add(zone)
                    for d,v in zip(distance[u],k[u]):
                        if owners is None and d>distance[u,0]+.65:
                            break
                        if not exposed[j][(v*3+length//2)%len(contours[j])]:continue
                        c=_extend(i,j,u*3+length//2,v*3+length//2,length,contours,bands,normals,validity,diagnostics=diagnostics)
                        if c is not None:pairs.setdefault((i,j),[]).append(c)
                    if len(used)>=probe_limit:break
                if reverse_tree is not None:
                    # A good short cut on j may never win a probe zone on i.
                    reverse_distance, nearest = reverse_tree.query(trees[j].data)
                    visited = set()
                    for v in np.argsort(reverse_distance):
                        u = nearest[v]
                        zone = int(v*3//32)
                        if zone in visited or int(u*3//32) in used:
                            continue
                        visited.add(zone)
                        c = _extend(i,j,u*3+length//2,v*3+length//2,length,
                                    contours,bands,normals,validity,diagnostics=diagnostics)
                        if c is not None:
                            pairs.setdefault((i,j),[]).append(c)
                        if len(visited) == 2:
                            break
    straight=[straight_arcs(c) for c in contours] if owners is None else []
    for i,arcs in enumerate(straight):
        for j in range(i+1,len(tiles)):
            for u,n in arcs:
                for v,m in straight[j]:
                    if min(n,m)<.9*max(n,m):
                        continue
                    c=_extend(i,j,u,v,min(n,m)-4,contours,bands,normals,validity,straight=True,diagnostics=diagnostics)
                    if c is not None:
                        pairs.setdefault((i,j),[]).append(c)
    result=[]
    if stages is not None:
        stages.setdefault('generated', []).extend(c for options in pairs.values() for c in options)
    for (i,j),opts in pairs.items():
        # Retain alternatives per source arc before applying the pair cap.
        zones={}
        for c in opts:
            key=tuple(np.floor(c['anchor']/18).astype(int))
            zones.setdefault(key,[]).append(c)
        queues=[sorted(group,key=lambda c:c["shape"]) if pure else list(rank_local(group)) for group in zones.values()]
        queues.sort(key=lambda q:q[0]['shape'])
        saved=[]
        h,w=tiles[j].shape[:2]; corners=np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]])
        for _ in range(3):
            for queue in queues:
                for c in queue:
                    transformed=corners@c['T'][:2].T
                    if any(np.linalg.norm(transformed-prev,axis=1).mean()<4 for prev in saved):
                        continue
                    saved.append(transformed); result.append(c)
                    break
                else:
                    queue.clear()
                if len(saved)==12:break
            if len(saved)==12:break
        # Preserve the original representatives. Reserve a separate budget for
        # different endpoint poses, including full spans obscured by local fits.
        if alternatives and not pure:
            extra_count = 0
            for c in sorted(opts,key=lambda c:(not c['straight'], c['shape']+c['pixel']/32)):
                if not c['straight'] and (c['length'] < 20 or c['error'] > 1.4):
                    continue
                pose = corners @ c['T'][:2].T
                delta = np.linalg.norm(np.asarray(saved)-pose,axis=2)
                if np.any((delta.mean(axis=1)<4) & (delta.max(axis=1)<6)):
                    continue
                saved.append(pose)
                result.append(c)
                extra_count += 1
                if extra_count >= alternatives:
                    break
    if pure:
        return files,tiles,result
    local={}
    for c in result:
        key=(c['i'],*np.floor(c['anchor']/18).astype(int))
        local.setdefault(key,[]).append(c)
    legacy=[c for options in local.values() for c in rank_local(options)]
    if not geometry:return files,tiles,legacy
    _,_,extra=find_multiscale(folder,owners=owners,poses=poses,probe_limit=probe_limit,pure=True,inputs=(files,tiles),stages=stages)
    if raw_contours is not None:raw_contours.extend(extra)
    poses_by_pair={}
    for c in legacy:
        poses_by_pair.setdefault((c['i'],c['j']),[]).append(c)
    for c in extra:
        i,j=c['i'],c['j']
        h,w=tiles[j].shape[:2]
        corners=np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]])
        pool=poses_by_pair.setdefault((i,j),[])
        distances=np.array([np.linalg.norm(corners@(p['T']-c['T']).T,axis=1).mean() for p in pool])
        if len(pool) and distances.min()<4:
            near=pool[distances.argmin()]
            near['pure']=True
            if distances.min()>.1 and c['shape']<near['shape']:
                near['refinement']=c['T']
            continue
        c.update(added=True,pure=True)
        legacy.append(c)
        pool.append(c)
    for c in legacy:
        c['geometry']=arc_quality(c,contours,normals)
    if stages is not None:
        stages['retained'] = legacy
    return files,tiles,legacy


def arc_quality(c,contours,normals):
    i,j=c['i'],c['j']
    u,v=c['arc']
    R=c['T'][:2,:2].T
    a,b=contours[i][u],contours[j][v]@R+c['T'][:2,2]
    na,nb=normals[i][u],normals[j][v]@R
    d=np.linalg.norm(a[:,None]-b,axis=2)
    # Opposite traversals have matching signed turns after reversing the second.
    def turn(p):
        x,y=p[3:-3]-p[:-6],p[6:]-p[3:-3]
        return np.arctan2(x[:,0]*y[:,1]-x[:,1]*y[:,0],(x*y).sum(1))
    x,y=turn(a),turn(b)
    return dict(chamfer=float((d.min(0).mean()+d.min(1).mean())/2),
                opposition=float(np.mean((na*nb).sum(1)<-.65)),
                curvature=float(np.abs(x).mean()), mismatch=float(np.abs(x-y).mean()),
                complementary=float(np.mean(x*y>=-.02)),
                coverage=float(np.mean(np.diag(d)<2.5)))

