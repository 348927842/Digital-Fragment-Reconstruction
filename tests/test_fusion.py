import json
import numpy as np
import torch
from backend import reconstruction as rec, assembly
from backend.fusion import score_arcs, DEFAULT
from training.experiments import Config


def test_irregular_e_is_independent(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    def forbidden(*args,**kwargs):
        raise AssertionError('E may not run C')
    monkeypatch.setattr(assembly,'soft_merge',forbidden)
    net,ck=rec.load(rec.MODEL,'cpu')
    folder=rec.ROOT/'assets/comparison/irregular/input'
    opts=rec.settings(ck)
    opts.methods=['fusion']
    prep=rec.find_multiscale(folder)
    for legacy in [True,False]:
        opts.legacyE=legacy
        rec.reconstruct(folder,tmp_path,opts,net,'cpu',ck,prep)
        groups=json.loads((tmp_path/'fusion/groups.json').read_text(encoding='utf8'))
        assert any(g['reason']=='accepted' for g in groups)==(not legacy)
        assert sorted(n for g in groups for n in g['poses'])==sorted(f.name for f in prep[0])


def test_texture_and_ambiguity():
    c=dict(i=0,j=1,T=np.eye(3),anchor=np.zeros(2),straight=False,shape=1.,
           length=80,error=.5,valid=np.ones((8,24),bool),patch=np.full((16,24,3),100,np.uint8),
           geometry=dict(mismatch=.03,curvature=.35,chamfer=.5,coverage=1.,opposition=1.,complementary=1.))
    low=score_arcs([c],[6.],set(),DEFAULT)[0]
    stripe=np.random.default_rng(4).integers(0,255,(8,24,3),dtype=np.uint8)
    c['patch']=np.concatenate([stripe[::-1],stripe])
    high=score_arcs([c,dict(c,j=2)],[6.,6.],set(),DEFAULT)[0]
    assert low['weights'][0]>high['weights'][0]
    assert high['ambiguity']==1
    assert not score_arcs([c],[6.],{1},DEFAULT)


def test_mixed_config():
    import pytest
    with pytest.raises(ValueError):Config(mixed=True,sources=1)
    assert Config(mixed=True,sources=2).mixed


def test_grid_guard_preserves_shared_scores(monkeypatch):
    from backend import grid
    straight = np.full((48, 48, 4), 255, np.uint8)
    curved = straight.copy()
    curved[12:, 12:, 3] = 0
    tiles = [straight]*7 + [curved]
    groups = [{i: np.eye(3) for i in ids} for ids in ((0, 1, 2), (3, 4, 5), (6,), (7,))]
    monkeypatch.setattr(grid, "solve", lambda *args: (groups, [], [], {}))
    candidates = [dict(i=0, j=j, T=np.eye(3)) for j in (1, 2, 3, 6, 7)]
    candidates[1]["T"][0, 2] = 9
    scores = np.ones(5)
    guarded, count = rec.guard_grid_candidates(tiles, candidates, scores, None, "cpu")
    assert count == 3
    assert np.isfinite(guarded).tolist() == [True, False, False, True, False]
    assert np.all(scores == 1)


def test_weight_selection_respects_manual_model_and_missing_artifact(monkeypatch, tmp_path):
    straight = np.full((48, 48, 4), 255, np.uint8)
    curved = straight.copy()
    curved[12:, 12:, 3] = 0
    custom = tmp_path/"manual.pt"
    assert rec.fusion_weights([curved], custom) == custom
    assert rec.fusion_weights([straight], rec.MODEL) == rec.MODEL
    monkeypatch.setattr(rec, "ROOT", tmp_path)
    assert rec.fusion_weights([curved], rec.MODEL) == rec.MODEL
    tuned = tmp_path/"models/coco-seam-calibrated/deployment.pt"
    tuned.parent.mkdir(parents=True)
    tuned.write_bytes(b"wrong checkpoint")
    assert rec.fusion_weights([straight, curved], rec.MODEL) == rec.MODEL


def test_c_retries_when_guard_rejects_all(tmp_path, monkeypatch):
    folder = rec.ROOT/"assets/comparison/grid/input"
    prepared = rec.find_multiscale(folder)
    net, ck = rec.load(rec.MODEL, "cpu")
    opts = rec.settings(ck)
    opts.thresholds = rec.comparison_thresholds(rec.MODEL)
    opts.grid_guard = True
    monkeypatch.setattr(rec, "guard_grid_candidates", lambda tiles, cands, scores, *args:
                        (np.full_like(scores, -np.inf), len(cands)))
    rec.reconstruct(folder, tmp_path, opts, net, "cpu", ck, prepared)
    timing = json.loads((tmp_path/"timing.json").read_bytes())
    assert timing["methods"]["soft"]["gridFallback"]
    groups = json.loads((tmp_path/"soft/groups.json").read_bytes())
    assert any(g["reason"] == "accepted" for g in groups)


def test_e_compares_only_low_risk_layouts(monkeypatch):
    from backend import selection
    from backend.fusion import choose_model_layout

    original = ([], [], [], {})
    tuned = ([], [], [], {})
    def quality(risk, coverage):
        return dict(risk=risk, reliable_coverage=coverage, usage=1, fill=1)
    for risk, coverage, expected in [("high", .99, False), ("low", .8, True), ("low", .6, False)]:
        results = iter([quality("low", .6), quality(risk, coverage)])
        monkeypatch.setattr(selection, "layout_quality", lambda *args: next(results))
        assert choose_model_layout([], original, tuned) is expected
