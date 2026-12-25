"""Regressions for the supported reconstruction and photo library."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.contacts import contact_details
from backend.matching import find_multiscale
from backend.photo_library import gallery,save_set
from backend.reconstruction import EXAMPLE,ROOT,label,residual,run,write_image
from backend.assembly import soft_merge


def test_stable_example_unicode(tmp_path):
    source=tmp_path/"中文碎片"
    source.mkdir()
    for p in EXAMPLE.glob("*.png"):
        (source/p.name).write_bytes(p.read_bytes())
    out=tmp_path/"中文结果"
    run(source,out)
    groups=json.loads((out/"soft/groups.json").read_text(encoding="utf8"))
    images=list((out/"soft").glob("group_*.png"))
    assert len(images)==sum(g["reason"]=="accepted" for g in groups)==2
    for p in images:
        img=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),-1)
        assert img.shape[2]==4 and np.any(img[:,:,3]==0)
    for p in [out/"input.jpg",out/"soft/overview.jpg"]:
        assert cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1) is not None
    with pytest.raises(OSError,match="不存在"):
        write_image(out/"不存在"/"正式.png",np.zeros((4,4,4),np.uint8))


def test_curved_candidates():
    _,tiles,cs=find_multiscale(EXAMPLE)
    truth=json.loads((ROOT/"assets/regression.json").read_text())
    covered={(c["i"],c["j"]) for c in cs if label(c,truth,tiles)}
    assert covered
    previous={}
    for c in cs:
        pair=c["i"],c["j"]
        poses=previous.setdefault(pair,[])
        assert all(residual(c["T"],p,tiles[c["j"]])>=4 for p in poses)
        poses.append(c["T"])


def test_photo_storage(tmp_path):
    root=tmp_path/"中文图库"
    photo=np.random.default_rng(8).integers(0,256,(120,150,3),dtype=np.uint8)
    data=cv2.imencode(".jpg",photo)[1].tobytes()
    a=save_set("../城市.jpg",data,12,root,seed=123)
    b=save_set("../城市.jpg",data,12,root,seed=123)
    assert a!=b and set(gallery(root))=={a,b}
    for name,(folder,meta) in gallery(root).items():
        assert meta["seed"]==123 and len(meta["files"])==12
        assert (folder/meta["original"]).read_bytes()==data
        for f in meta["files"]:
            image=cv2.imdecode(np.frombuffer((folder/"fragments"/f).read_bytes(),np.uint8),-1)
            assert image.shape[2]==4 and np.any(image[:,:,3]==0)
    with pytest.raises(ValueError):
        save_set("坏照片.jpg",b"garbage",12,root)
    assert set(gallery(root))=={a,b}


def test_contact_and_overlap():
    a=np.column_stack([np.arange(20)*2.,np.zeros(20)])
    n=np.tile([0.,1.],(20,1));color=np.zeros((20,3))
    assert not any(r["reject"] for r in contact_details(a,a[:4],n,n[:4],color,color[:4],8))
    assert not any(r["reject"] for r in contact_details(a,a,n,-n,color,color+200,8))
    assert any(r["reject"] for r in contact_details(a,a,n,n,color,color,8))
    tile=np.zeros((50,50,4),np.uint8);tile[5:45,5:45]=[40,50,60,255]
    candidate=dict(i=0,j=1,T=np.eye(3),anchor=np.array([5.,20.]),length=40,error=.1)
    policy=dict(weak=0,strong=1,margin=.15,error=1.4,length=25,contact_run=6,contact_mae=30)
    audit=[]
    groups=soft_merge([tile,tile],[candidate],np.array([5.]),0,policy,audit=audit)
    assert len(groups)==2 and audit[0]["checks"][0]["reason"]=="overlap"


def test_recover_split_requires_two_distinct_contacts():
    from backend.assembly import recover_split

    def pose(x, y):
        return np.array([[1., 0., 40*x], [0., 1., 40*y], [0., 0., 1.]])

    # Complementary L shapes. The end of the second component is misplaced.
    tiles = [np.full((40, 40, 4), 255, np.uint8) for _ in range(6)]
    groups = [{0: pose(0, 0), 1: pose(0, 1), 2: pose(1, 0)},
              {3: pose(2, 0), 4: pose(2, 1), 5: pose(3, 1)}]
    history = [dict(left=[3, 4], right=[5], bridge=[4, 5], candidate=0)]
    edges = [dict(i=i, j=j, T=pose(x, y), length=40, error=.5, pixel=5)
             for i,j,x,y in [(4,5,1,0), (4,5,-1,0), (2,3,1,0), (1,5,1,0)]]
    policy = dict(length=25, contact_mae=35)
    for candidates in [edges[:3], edges[:3]+[edges[2]], edges]:
        result = recover_split(groups, tiles, candidates, np.ones(len(candidates)), 0, history, policy)
        assert len(result) == (1 if candidates is edges else 2)
    np.testing.assert_allclose(result[0][5], pose(1, 1))
    assert history[0]['candidate'] == 1
