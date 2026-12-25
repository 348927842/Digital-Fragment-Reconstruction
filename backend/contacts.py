"""Inspect additional cross-group contacts along ordered closed contours."""
import numpy as np
from scipy.spatial import cKDTree

def runs(mask):
    if not mask.any():
        return []
    if mask.all():
        return [np.arange(len(mask))]
    starts=np.flatnonzero(mask & ~np.roll(mask,1))
    result=[]
    for start in starts:
        length=1
        while mask[(start+length)%len(mask)]:
            length+=1
        result.append((start+np.arange(length))%len(mask))
    return result

def contact_details(a,b,na,nb,ca,cb,min_run):
    distance,idx=cKDTree(a).query(b)
    back=cKDTree(b).query(a)[1]
    near=distance<2.5
    details=[]
    for run in runs(near):
        match=idx[run]
        delta=(np.diff(match)+len(a)//2)%len(a)-len(a)//2
        breaks=np.flatnonzero(np.abs(delta)>3)+1
        for segment in np.split(run,breaks):
            m=idx[segment]
            mutual=np.abs(back[m]-segment)
            mutual=np.minimum(mutual,len(b)-mutual)<=2
            dots=(na[m]*nb[segment]).sum(1)
            # A coincident boundary with inward normals pointing the same way
            # contradicts a shared cut. Corner normals and ambiguous mappings
            # alone are insufficient to veto a bridge.
            contradictory=mutual & (dots>.5)
            reject=(len(segment)>=min_run and len(np.unique(m))>=min_run*.7
                    and contradictory.mean()>=.8)
            details.append(dict(a=m,b=segment,dots=dots,mutual=mutual,
                                mae=float(np.abs(ca[m]-cb[segment]).mean()),reject=bool(reject)))
    return details
