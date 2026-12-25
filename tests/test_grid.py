import numpy as np
from backend.grid import rectangle,solve
from backend.fragmentation import fragment
from backend.reconstruction import load,MODEL
import torch


def test_rotated_rectangle():
    mask=np.ones((46,73),bool)
    img=np.zeros((46,73,3),np.uint8)
    tile,_=fragment(img,mask,37)
    assert sorted(rectangle(tile)[2])==[46,73]
    mask[10:,30:]=False
    assert rectangle(fragment(img,mask,37)[0]) is None


def test_no_forced_fill_and_alpha():
    torch.set_num_threads(2)
    model,_=load(MODEL,'cpu')
    t=np.full((48,48,4),255,np.uint8)
    t[:2,:,3]=128
    groups,edges,_,_=solve([t]*6,model,'cpu')
    assert not edges and len(groups)==6


def test_occupancy_and_budget():
    from backend.grid import DEFAULT
    boxes=[(np.zeros(2),np.eye(2),(40,40),1.)]*5
    keys=[(0,1,1,3),(1,2,2,0),(2,3,3,1),(0,2,3,0)]
    gs,ev,_,timing=solve([np.full((40,40,4),255,np.uint8)]*5,None,'cpu',prepared=(boxes,keys,np.ones((4,4))))
    assert sorted(map(len,gs))==[1,4] and len(ev)==4
    assert sorted(i for g in gs for i in g)==list(range(5))
    assert timing['steps']<=DEFAULT['steps']
    assert len({tuple(M[:2,2]) for M in gs[0].values()})==4
