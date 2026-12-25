import numpy as np
import pytest

from backend.vision import original_box, views


@pytest.mark.parametrize('turns', range(4))
def test_rotated_box_in_original_coordinates(turns):
    image = np.zeros((53, 87, 4), np.uint8)
    image[4:42, 9:79] = [255, 255, 255, 255]
    image[11:25, 30:54, :3] = 0
    image[28:38, 12:17] = [255, 0, 0, 0]
    frame, pose = list(views(image))[turns]
    assert np.any((frame == 127).all(axis=2))
    y, x = np.where((frame == 0).all(axis=2))
    box = [x.min(), y.min(), x.max()+1, y.max()+1]
    assert original_box(box, pose) == [30, 11, 54, 25]


def test_analysis_only_uses_output(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import api, vision
    from uuid import uuid4
    import cv2
    identifier = uuid4().hex
    folder = tmp_path / identifier
    out = folder / 'output' / 'soft'
    out.mkdir(parents=True)
    monkeypatch.setattr(api, 'JOBS', tmp_path)
    api.save_job(folder, id=identifier, status='succeeded', groups=[dict(id=3)])
    image = np.full((12, 16, 4), 255, np.uint8)
    (out / 'group_003.png').write_bytes(cv2.imencode('.png', image)[1].tobytes())

    def inspect(pixels, mode):
        np.testing.assert_array_equal(image, pixels)
        return dict(mode=mode)
    monkeypatch.setattr(vision, 'recognize', inspect)
    client = TestClient(api.app)
    url = f'/api/jobs/{identifier}/images/'
    assert client.post(url+'3?mode=ocr').json() == {'mode':'ocr'}
    assert client.post(url+'2').status_code == 404
    assert client.post(url+'3?mode=invalid').status_code == 422
    assert client.post(url+'pixel/3').status_code == 404

from backend import vision


def box(label, confidence, x=0):
    return dict(label=label, confidence=confidence, box=[x,0,x+100,100])


def test_conflict_and_votes():
    rows = [[box('a',.71)], [box('b',.8),box('a',.6)], [box('a',.66)], []]
    assert vision.fuse(rows) == rows[0]
    assert vision.fuse([[box('a',.9),box('b',.7)]]) == [box('a',.9)]


def test_neighbors_and_rotations():
    pair = [box('x',.9),box('x',.8,23)]
    assert vision.fuse([pair]*4) == pair
    assert len(vision.fuse([[box('a',.8)],[box('a',.7,3)]])) == 1
    assert len(vision.fuse([[box('x',.9)],[box('y',.85,120)]])) == 2


def test_no_text():
    assert vision.read_text(lambda frame:(None,None), [(None,None)]*4) == []


@pytest.mark.parametrize('alpha',[0,255])
def test_blank(alpha):
    im = np.full((80,80,4),[30,100,200,alpha],np.uint8)
    assert vision.recognize(im,'clip')['results']['clip']['value']['top3']==[]


def test_missing(monkeypatch):
    im=np.random.default_rng(0).integers(0,255,(80,80,4),dtype=np.uint8)
    im[:,:,3]=255
    im[2:-2,:,3]=0
    assert vision.recognize(im,'clip')['results']['clip']['status']=='skipped'
    im[:50,:,3]=255
    monkeypatch.setattr(vision,'run_model',lambda *args:dict(status='ok'))
    assert vision.recognize(im,'clip')['results']['clip']['status']=='ok'


def test_partial_and_cpu(monkeypatch):
    calls=[]
    def load(name,gpu):
        calls.append((name,gpu))
        if gpu or name=='clip':
            raise ValueError('secret/path')
        return lambda f:(None,None)
    monkeypatch.setattr(vision,'available',lambda name:True)
    monkeypatch.setattr(vision,'load_model',load)
    monkeypatch.setattr(vision,'detect',lambda *args:[box('x',.9)])
    im=np.random.default_rng(0).integers(0,255,(80,80,4),dtype=np.uint8)
    im[:,:,3]=255
    r=vision.recognize(im,'auto')['results']
    assert r['yolo']['device']=='CPU' and r['ocr']['value']==[]
    assert r['clip']['status']=='error' and 'secret' not in str(r)
    assert calls[:2]==[('yolo',True),('yolo',False)]


def test_equal_evaluation(tmp_path):
    import json
    from training.vision_eval import evaluate, METHODS
    row=dict(results={k:dict(value=v,seconds=.1,load_seconds=.2) for k,v in
                      [('yolo',[box('a',.8)]),('ocr',[dict(text='abc')]),
                       ('clip',dict(label='scene',confidence=.7))]},cosine=.9)
    (tmp_path/'data').write_text(json.dumps({m:[row] for m in METHODS}))
    scores=evaluate(tmp_path,{'data':dict(scene='scene',objects=['a','b'],text='abd')})
    assert scores['pixel']==scores['cnn']==scores['soft']
    assert scores['cnn']['cer']==1/3 and scores['cnn']['f1']==2/3
    assert evaluate(tmp_path,{'data':{}})['cnn']['scene'] is None
