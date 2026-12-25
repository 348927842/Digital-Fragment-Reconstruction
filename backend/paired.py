"""Matched-size photo cuts with private evaluation labels."""
from pathlib import Path
import cv2
import numpy as np
from backend.fragmentation import cuts,fragment,write_json
from backend.photo_library import grid_masks,decode_photo
from backend.reconstruction import write_image


def paired_cuts(data: bytes, output: Path, seed: int):
    image=decode_photo(data)
    height,width=image.shape[:2]
    if max(width,height)/min(width,height)>12:
        raise ValueError('照片宽高比过大。')
    scale=195/np.sqrt(width*height)
    w,h=round(width*scale),round(height*scale)
    image=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    # Distinct streams keep the ordering and rotation identical between cuts.
    rng=np.random.default_rng(seed)
    order=rng.permutation(9)
    angles=rng.uniform(-180,180,9)
    for cut,masks in [('grid',list(grid_masks((h,w),3))),
                      ('irregular',cuts((h,w),9,np.random.default_rng(seed)))]:
        root=output/cut
        folder=root/'input';folder.mkdir(parents=True)
        pieces=[];edges=[]
        for i,index in enumerate(order):
            mask=masks[index]
            tile,pose=fragment(image,mask,float(angles[i]))
            write_image(folder/f'{i:03}.png',tile)
            pieces.append(dict(source='photo',target=True,pose=pose,original_piece=int(index),angle=float(angles[i])))
            adjacent=cv2.dilate(mask.astype('uint8'),np.ones((3,3),np.uint8))
            for j,other in enumerate(order[:i]):
                if (adjacent&masks[other]).sum()>=8:edges.append([j,i])
        write_json(root/'truth.json',dict(area=w*h,width=w,height=h,edges=edges,targets=['photo'],pieces=pieces))
    return dict(width=w,height=h,seed=seed)
