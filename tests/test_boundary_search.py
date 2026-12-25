import json

import numpy as np

from backend import boundary_search as bs, fusion, reconstruction as rec


def test_exposed_masks_and_independent_pool():
    contours = [np.array([[0., 0.], [20., 0.]])] * 3
    shift = np.eye(3)
    shift[0, 2] = 20
    masks = bs.exposed_contours(contours, [{0:np.eye(3), 1:shift}, {2:np.eye(3)}])
    assert masks[0].tolist() == [True, False]
    assert masks[1].tolist() == [False, True]
    assert masks[2].all()
    folder = rec.ROOT / 'assets/comparison/irregular/input'
    _, tiles, candidates = rec.find_multiscale(folder)
    initial = [{i:np.eye(3)} for i in range(len(tiles))]
    snapshot = [c['T'].copy() for c in candidates]
    pool = bs.retrieve(tiles, initial, candidates)
    assert pool
    assert np.array_equal(snapshot, [c['T'] for c in candidates])
    for row in pool:
        i,j = row['i'],row['j']
        assert all(rec.residual(row['T'],c['T'],tiles[j]) >= 2 - 1e-8
                   for c in candidates if (i,j)==(c['i'],c['j']))


def test_preserve_groups_and_skip_finished_or_regular(monkeypatch):
    seed = [{0:np.eye(3),1:np.eye(3)}, {2:np.eye(3)}]
    groups, edges, history = fusion.assemble([], (), [], {}, fusion.DEFAULT, initial=seed)
    assert groups == seed and groups is not seed and not history and not edges
    def forbidden(*args):
        raise AssertionError('no exposed inter-group search needed')
    monkeypatch.setattr(bs, 'retrieve', forbidden)
    report = [dict(poses={f'{i:03}.png':pose for i,pose in g.items()}) for g in seed]
    for rows, regular in [(report[:1],set()),(report,{2})]:
        changes, pool, stats = bs.retry('soft', [], rows, [], None, None, None, 0, regular)
        assert not changes and not pool and not stats['accepted']


def test_secondary_search_does_not_change_primary_results(tmp_path):
    folder = rec.ROOT / 'assets/comparison/irregular/input'
    for mode in [False,True]:
        dest = tmp_path / str(mode)
        rec.run(folder,dest,compare=True,fusion=True,ce_only=True,boundary_search=mode)
    assert (tmp_path/'False/candidates.json').read_bytes() == (tmp_path/'True/candidates.json').read_bytes()
    for method in ('soft','fusion'):
        old, new = [tmp_path/str(mode)/method for mode in [False,True]]
        def groups(path):
            return [set(row['poses']) for row in json.loads((path/'groups.json').read_bytes())]
        assert all(any(part <= final for final in groups(new)) for part in groups(old))
        assert sorted(f for g in groups(new) for f in g) == sorted(p.name for p in folder.glob('*.png'))
        merges = json.loads((old/'merges.json').read_bytes())
        assert json.loads((new/'merges.json').read_bytes())[:len(merges)] == merges


def test_weak_bridge_requires_independent_component_path(monkeypatch):
    from backend import selection
    tiles = [np.full((10, 10, 4), 255, np.uint8)] * 4
    state = {i:np.eye(3) for i in range(4)}
    joins = [dict(bridge=[0,1])]
    contacts = [dict(pair=[0,1],risk='weak',closed=True),
                dict(pair=[0,2],risk='low',closed=True)]
    monkeypatch.setattr(selection, 'measure', lambda *a, **kw: (.92,.001,contacts))
    assert not bs.validate(state, {0:0,1:1,2:1,3:0}, tiles, [], joins, set())
    contacts.append(dict(pair=[1,2],risk='low',closed=True))
    assert bs.validate(state, {0:0,1:1,2:2,3:0}, tiles, [], joins, set())
    contacts.append(dict(pair=[1,3],risk='high'))
    assert not bs.validate(state, {0:0,1:1,2:2,3:0}, tiles, [], joins, set())
