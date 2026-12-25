import json
import shutil
from types import SimpleNamespace
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import training_center as tc
from training.worker import Monitor, Stopped
from training.train import train


def test_registry(tmp_path,monkeypatch):
    monkeypatch.setattr(tc,'HOME',tmp_path)
    monkeypatch.setattr(tc,'POINTER',tmp_path/'current.json')
    app=FastAPI()
    app.include_router(tc.router)
    client=TestClient(app)
    folder=tmp_path/'experiment'
    folder.mkdir()
    tc.atomic(folder/'config.json',{})
    assert client.post('/api/trainer/start',json={'dataset':'../models'}).status_code==422
    assert client.post('/api/trainer/start',json={'epochs':0}).status_code==422
    assert client.post('/api/trainer/deploy/experiment').status_code==409
    assert client.get('/api/trainer/download/missing').status_code==404
    assert client.post('/api/trainer/deploy/rollback').status_code==409
    assert tc.active_model()==tc.MODEL
    assert client.get('/api/trainer/download/original').content==tc.MODEL.read_bytes()


def test_checkpoint_matches_uninterrupted_cli(tmp_path):
    source=tc.ROOT/'dataset/seams5000/samples'
    if not source.exists():pytest.skip('local dataset unavailable')
    import numpy as np
    for split in ('train','val'):
        folder=tmp_path/'samples'/split
        folder.mkdir(parents=True)
        for file in (source/split).glob('*.npz'):
            with np.load(file) as z:
                if z['y'].any() and not z['y'].all():
                    n=len(z['y'])
                    shutil.copyfile(file,folder/file.name)
                    break
    tc.atomic(tmp_path/'val_samples.json',dict(val=dict(n=n)))
    args=SimpleNamespace(**tc.Options(device='cpu',epochs=2,batch=8).model_dump(),
                         output=tmp_path/'reference',root=tmp_path)
    train(args)
    with pytest.raises(ValueError):train(args)
    ref=torch.load(args.output/'expanded.pt',weights_only=True)['weights']
    args.output=tmp_path/'interrupted'
    args.output.mkdir()
    class Interrupt(Monitor):
        def control(self,epoch,step,total,checkpoint):
            if step and not epoch:
                checkpoint()
                raise Stopped()
            return super().control(epoch,step,total,checkpoint)
    m=Interrupt(args.output,False)
    m.epochs=2
    with pytest.raises(Stopped):train(args,m)
    m=Monitor(args.output,True)
    m.epochs=2
    train(args,m)
    actual=torch.load(args.output/'expanded.pt',weights_only=True)['weights']
    assert all(torch.equal(ref[k],actual[k]) for k in ref)
    assert len(json.loads((args.output/'training.json').read_text())['rounds'])==2
