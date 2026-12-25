import numpy as np
from backend.texture import DEFAULTS, richness, rerank
from backend.assembly import choose_layout, evidence, soft_merge
from backend.reconstruction import settings


def edge(i,j,x):
    return dict(i=i,j=j,anchor=np.array([40.,20.]),length=40,error=.5,
                pixel=0.,shape=1.,patch=np.full((16,24,3),120,np.uint8),
                T=np.array([[1.,0.,x],[0.,1.,0.],[0.,0.,1.]]))


def test_layout_contest_defers_ties_and_rolls_back_on_independent_evidence():
    left = {0: np.eye(3), 3: np.eye(3)}
    right = {1: np.eye(3), 2: np.eye(3)}
    leader = (4., 0, 1, np.eye(3), {(0,1): 4., (0,2): 3.}, 0, left, right, [])
    rival = (3.6, 0, 1, np.eye(3), {(0,1): 3.6, (0,2): 3.}, 1, left, right, [])
    notes = []
    def note(candidate, reason, **details):
        notes.append((candidate, reason, details))
    assert choose_layout([leader, rival], set(), {'margin': .5}, note) is None
    assert {entry[1] for entry in notes} == {'layout_deferred'}
    independent = (*rival[:4], {(0,1): 3.6, (2,3): 3.}, *rival[5:])
    assert choose_layout([leader, independent], set(), {'margin': .5}, note) is independent
    assert notes[-1] == (0, 'layout_rollback', {'winner': 1})


def test_flat_and_detailed():
    flat=edge(0,1,40)['patch']
    assert richness(flat,DEFAULTS)==0
    assert richness(np.random.default_rng(0).integers(0,256,flat.shape,np.uint8),DEFAULTS)>.8


def test_ambiguous_flat_seam_waits():
    tiles=[np.full((40,40,4),255,np.uint8)]*3
    cs=[edge(0,1,40),edge(0,2,40)]
    policy=dict(weak=-3,strong=0,margin=.15,error=1.4,length=25,
                contact_mae=30,texture=DEFAULTS)
    audit=[]
    groups=soft_merge(tiles,cs,np.array([5.,4.7]),0,policy,audit=audit)
    assert len(groups)==3
    assert audit[0]['checks'][0]['reason']=='ambiguous'


def test_independent_pose_support():
    tiles=[np.full((40,40,4),255,np.uint8)]*3
    cs=[edge(0,1,40),edge(0,2,80),edge(1,2,40)]
    scores=np.ones(3)*5
    for x,expected in [(40,{0,1,2}),(20,set())]:
        cs[2]=edge(1,2,x)
        _,_,closed=rerank(tiles,cs,scores,0,dict(weak=-3),*evidence(cs,scores),DEFAULTS)
        assert closed==expected


def test_baseline_and_config_isolation():
    ck={'policy':{}}
    settings(ck).policy['texture']['top_k']=1
    assert settings(ck).policy['texture']['top_k']==3
    assert settings(ck,adaptive=False).policy=={}

