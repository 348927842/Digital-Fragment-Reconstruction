"""Straight-edge ambiguity checks using generated RGBA tiles."""
import numpy as np
import cv2

from backend.matching import find_multiscale
from backend.reconstruction import run, write_image
import json


def squares(folder, solid=False):
    folder.mkdir()
    y,x=np.indices((64,192))
    image=np.full((64,192,3),110,np.uint8)
    if not solid:
        image[np.abs(y-(8+x*.5))<4]=(250,250,250)
        image[:,128:]=110
    for name,start in [('00',0),('01',128),('02',64)]:
        tile=np.zeros((68,68,4),np.uint8)
        tile[2:-2,2:-2,:3]=image[:,start:start+64]
        tile[2:-2,2:-2,3]=255
        write_image(folder/(name+'.png'),tile)


def test_straight_seam_ranking(tmp_path):
    folder=tmp_path/'line'
    squares(folder)
    _,_,candidates=find_multiscale(folder)
    right=[c for c in candidates if c['i']==0 and c['anchor'][0]>63 and 26<c['anchor'][1]<42]
    geometry=sorted(right,key=lambda c:(round(c['shape'],3),c['j']))
    def correct(c):
        return c['j']==2 and np.allclose(c['T'][:2],[[1,0,63],[0,1,0]],atol=2)
    before=next(i for i,c in enumerate(geometry,1) if correct(c))
    after=next(i for i,c in enumerate(right,1) if correct(c))
    print(f'Right edge: {len(right)} distinct candidates, rank {before} -> {after}; MAE {right[after-1]["pixel"]:.2f}')
    assert len({c['j'] for c in right})==2
    assert before>after==1


def test_solid_stays_pending(tmp_path):
    folder=tmp_path/'solid'
    squares(folder,solid=True)
    _,_,candidates=find_multiscale(folder)
    assert len(candidates)>1 and all(c['pixel']==0 for c in candidates)
    output=tmp_path/'output'
    run(folder,output)
    groups=json.loads((output/'soft/groups.json').read_text())
    assert len(groups)==3 and all(g['reason']!='accepted' for g in groups)
