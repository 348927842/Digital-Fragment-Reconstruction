"""Geometry checks on generated alpha masks, without photo or model dependencies."""
import numpy as np
from backend.completion import complete
from backend.reconstruction import settings


def scene(curved):
    y,x=np.indices((150,400))
    edge=300+(16*np.sin(y/13) if curved else 0)
    masks=[x<100,(x>=100)&(x<200),(x>=200)&(x<edge),x>=edge]
    tiles=[]
    for mask in masks:
        tile=np.full((*x.shape,4),110,np.uint8)
        tile[:,:,3]=mask*255
        tiles.append(tile)
    groups=[{i:np.eye(3) for i in range(3)},{3:np.eye(3)}]
    cs=[dict(i=i,j=i+1,T=np.eye(3),length=140,shape=1.,error=.8,
             anchor=np.array([100.*(i+1),75.]),patch=np.full((16,24,3),110,np.uint8))
        for i in range(3)]
    return groups,tiles,cs


def run(curved,score=-3.,shift=0):
    groups,tiles,cs=scene(curved)
    cs[-1]['T'][0,2]=shift
    history=[]
    result=complete(groups,tiles,cs,np.array([4.,4.,score]),-4.,settings({'policy':{}}),history)
    return result,history


def test_curved_flat_color_seam():
    result,history=run(True)
    assert len(result)==1 and history[-1]['completion']


def test_straight_featureless_edge_is_not_enough():
    assert not run(False)[1]


def test_reject_penetration_and_below_floor():
    assert not run(True,shift=-30)[1]
    assert not run(True,score=-5.)[1]


def test_pair_beam_can_bridge_short_exposed_arc():
    groups,tiles,cs=scene(True)
    y,x=np.indices(tiles[-1].shape[:2])
    upper=y<45+13*np.sin(x/10)
    lower=tiles[-1].copy()
    lower[upper,3]=0
    tiles[-1][~upper,3]=0
    tiles.append(lower)
    groups.append({4:np.eye(3)})
    cs.append(dict(cs[-1],i=3,j=4,anchor=np.array([350.,45.])))
    opts=settings({'policy':{}})
    opts.completion.update(min_length=90,min_score=2.)
    hist=[]
    result=complete(groups,tiles,cs,np.ones(4),-4.,opts,hist)
    assert len(result)==1 and len(hist)==2 and hist[-1]['right']==[3,4]


def test_geometry_veto_precedes_network():
    from backend.reconstruction import score_candidates
    c=dict(i=0,anchor=np.zeros(2),pixel=0.,shape=1.,error=.5,
           geometry=dict(chamfer=2.2))
    scores,_=score_candidates([c],None,'cpu')
    assert all(values[0]<-100 for values in scores.values())


def test_pure_retrieval_independent_of_colour(tmp_path):
    from backend.matching import find_multiscale
    from backend.reconstruction import write_image
    groups,tiles,_=scene(True)
    def poses():
        for i,t in enumerate(tiles[:2]):
            write_image(tmp_path/f'{i}.png',t)
        return [c['T'] for c in find_multiscale(tmp_path,pure=True)[2]]
    before=poses()
    tiles[1][:,:,:3]=np.random.default_rng(123).integers(0,256,tiles[1][:,:,:3].shape)
    assert before
    np.testing.assert_allclose(before,poses())


def test_single_bridge_rotation_conflict():
    from backend.assembly import bridge_check
    contours=[np.array([[0.,0],[80.,0],[80.,80],[0.,80]])]*4
    def pose(deg,x,y):
        r=np.deg2rad(deg)
        return np.array([[np.cos(r),-np.sin(r),x],[np.sin(r),np.cos(r),y],[0,0,1]])
    A={0:pose(0,0,0),1:pose(0,80,0)}
    B={2:pose(15,0,80),3:pose(15,78,101)}
    assert bridge_check(A,B,dict(geometry={}),{(0,2):1},contours,[6400]*4) in ('rollback_axis','rollback_gap')
