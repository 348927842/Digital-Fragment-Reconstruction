import numpy as np
import pytest
from training.experiments import metrics


def pose(x, y=0):
    return np.array([[1.0, 0, x], [0, 1.0, y], [0, 0, 1.0]])


def score(
    order=(0, 1, 2),
    split=False,
    angle=False,
    noise=False,
    missing=False,
    merge=False,
    bad=False,
    confirmed=False,
):
    tiles = [np.full((24, 24, 4), 255, np.uint8) for i in range(4)]
    pieces = [
        dict(
            target=i < 3,
            source=(i // 2 if merge else 0) if i < 3 else 2,
            pose=pose(24 * i),
            area=576,
        )
        for i in range(4)
    ]
    truth = dict(
        pieces=pieces,
        targets=[0, 1] if merge else [0],
        area=576 * (4 if missing else 3),
        edges=[[0, 1]] if merge else [[0, 1], [1, 2]],
        missing=[[0, 3]] if missing else [],
    )
    M = np.array([[0.0, -1, 30], [1.0, 0, 10], [0, 0, 1.0]]) if angle else pose(0)
    state = {f"{i}.png": M @ pose(24 * j) for j, i in enumerate(order)}
    if noise:
        state["3.png"] = M @ pose(72)
    rows = [
        dict(
            poses=state,
            seams=[[0, 2, 1]] if bad else [[0, 1, 1], [1, 2, 1]] if confirmed else [],
        )
    ]
    if split:
        rows.append(dict(poses={"2.png": state.pop("2.png")}, seams=[]))
    return metrics(rows, truth, tiles)[0]


def test_contacts_do_not_depend_on_confirmation():
    r = score()
    assert (
        r["legacyStrict"] == r["success"] == 0
        and r["strictAdjacency"] == r["geometricSuccess"] == 1
    )
    assert r["recall"] == 0 and r["geometryF1"] == 1
    assert score(confirmed=True)["legacyStrict"] == 1


def test_global_rotation():
    assert score(angle=True)["geometryF1"] == score(angle=True)["geometricSuccess"] == 1


def test_wrong_order_and_wrong_edge():
    assert score((0, 2, 1))["geometricSuccess"] == 0
    assert score((0, 2, 1))["wrongContacts"]
    assert score(bad=True)["legacyStrict"] == 0 and score(bad=True)["errors"] == [
        [0, 2]
    ]


def test_missing_area():
    r = score(missing=True)
    assert r["area"] == 0.75 and r["recoverableArea"] == 1 and not r["geometricSuccess"]


@pytest.mark.parametrize("case", ["noise", "merge", "split"])
def test_invalid_structure(case):
    r = score(**{case: True})
    assert (
        not r["geometricSuccess"]
        and not r["strictAdjacency"]
        and not r["practicalSuccess"]
    )
    if case == "noise":
        assert r["position"] == 1 and r["distractors"] == [3]


def test_normalized_layout_and_letterbox_free_input(tmp_path, monkeypatch):
    import cv2
    from training import experiments as e
    from training.propagation import resize

    src = np.random.default_rng(32).integers(0, 255, (150, 300, 3), dtype="uint8")
    path = tmp_path / "test.png"
    path.write_bytes(cv2.imencode(".png",src)[1].tobytes())
    monkeypatch.setattr(e, "path_for", lambda *args: path)
    data = {"rows": {"2": {"boxes": []}}}
    records = []
    for size in [224, 448]:
        cfg = e.Config(aspect=True, side=size, propagation=True)
        truth, masks = e.generate(tmp_path / str(size), [2], cfg, 42, data)
        assert resize(src, cfg).shape[:2] == (size // 2, size)
        assert np.all(np.sum(masks, axis=0) == 1)
        assert truth["area"] == size * size // 2
        records.append([(p["angle"], p["cell"]) for p in truth["pieces"]])
    assert records[0] == records[1]


def test_offline_propagation_and_unmatched_outputs():
    from training.propagation import stages

    def sample(found):
        return {
            "yolo": dict(value=[dict(label="人")] if found else [], seconds=0.1)
        }, np.eye(2)

    truth = dict(targets=[1], annotations={1: [[1, 0, 0, 20, 20]]})
    data = {"summary": {"categories": {"1": "person"}}}
    refs = [[sample(True), sample(True), sample(False)]]
    result = {"reports": [sample(False)[0], sample(True)[0]], "cosine": 0.4}
    scores = stages(refs, truth, result, {0: 1}, data)
    assert scores["loss"]["recall"] == [0, 1, 0, 1]
    assert scores["stages"][0]["sizeRecall"] == [1, None, None]
    assert scores["stages"][-1]["precision"] == 0
