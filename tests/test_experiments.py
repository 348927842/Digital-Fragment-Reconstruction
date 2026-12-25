import json, zipfile
from types import SimpleNamespace
import numpy as np
import pytest
from backend import feedback
from training import coco, dataset
from training.experiments import Config, generate, metrics, plan


def test_zip(tmp_path):
    archive = tmp_path / "val2017.zip"
    with pytest.raises(ValueError):
        coco.extract(tmp_path, archive, "val2017/")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("val2017/../escape.jpg", "bad")
    with pytest.raises(ValueError):
        coco.extract(tmp_path, archive, "val2017/")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("val2017/ok.jpg", "content")
    coco.extract(tmp_path, archive, "val2017/")
    p = tmp_path / "val2017/ok.jpg"
    stamp = p.stat().st_mtime_ns
    coco.extract(tmp_path, archive, "val2017/")
    assert stamp == p.stat().st_mtime_ns and archive.exists()


def test_splits():
    data = dict(
        rows={
            i: dict(id=i, split="dev" if i < 50 else "final", texture=30, boxes=[])
            for i in range(100)
        }
    )
    c = Config(count=10, sources=2, noise=0.2)
    a = plan(data, c)
    assert a == plan(data, c) and all(len(set(row)) == 4 for row in a)
    b = plan(data, c.model_copy(update=dict(split="final")))
    assert set(sum(a, [])).isdisjoint(sum(b, []))
    with pytest.raises(ValueError):
        Config(pieces=36, sources=2)


def test_no_training_fallback(tmp_path):
    with pytest.raises(ValueError, match="真实训练图片"):
        dataset.generate(
            SimpleNamespace(mode="mixed", root=tmp_path, images=tmp_path / "absent")
        )


def test_matching_penalizes_splits_and_noise():
    I = np.eye(3).tolist()
    truth = dict(
        targets=[2, 4],
        area=20,
        edges=[[0, 1], [2, 3]],
        missing=[],
        pieces=[
            dict(source=s, pose=I, area=10, target=s != 8) for s in [2, 2, 4, 4, 8]
        ],
    )
    tiles = [np.ones((10, 10, 4), np.uint8) * 255] * 5

    def group(ids, edges):
        return dict(poses={f"{i:03}.png": I for i in ids}, seams=edges)

    perfect = [group([2, 3], [[2, 3, 1]]), group([0, 1], [[0, 1, 1]])]
    r, m = metrics(perfect, truth, tiles)
    assert m == {0: 4, 1: 2} and r["success"] == r["area"] == r["f1"] == 1
    r, _ = metrics(
        [perfect[0], group([0, 4], [[0, 4, 1]]), group([1], [])], truth, tiles
    )
    assert (
        r["f1"] == 0.5
        and r["noise"] == 1
        and r["countError"] == 1
        and r["position"] == 0.75
    )
    assert metrics([], truth, tiles)[0]["f1"] == 0


def test_feedback_unavailable(monkeypatch):
    def fail():
        raise RuntimeError()

    monkeypatch.setattr(feedback, "encoder", fail)
    assert feedback.refine([], [], [], [], 0, {}, None, {})[1]["status"] == "fallback"


@pytest.mark.skipif(not coco.INDEX.exists(), reason="local COCO not indexed")
def test_real_input_and_feedback(tmp_path):
    from training import experiments as e

    d = coco.index()
    assert d["summary"]["complete"] and len(d["rows"]) == 5000
    assert d["summary"]["categories"]["17"] == "cat"
    names = e.category_ids(d["summary"]["categories"])
    assert names["猫"] == 17 and names["人"] == 1 and names["toothbrush"] == 90
    cfg = Config(count=1, downstream=False)
    e.atomic(tmp_path / "config.json", cfg.model_dump())
    e.run(tmp_path)
    r = e.read(tmp_path / "0/result.json")
    assert set(r["methods"]) == set("ABCD")
    assert len({x["candidates"] for x in r["methods"].values()}) == 1
    assert r["methods"]["D"]["feedback"]["status"] == "ok"
    assert not (tmp_path / "0/input").exists()
    assert not (tmp_path / "0/truth.json").is_relative_to(coco.BASE)
    ids = plan(d, Config(count=1, sources=2, noise=0.1))[0]
    t, _ = generate(
        tmp_path / "pieces", ids, Config(count=1, sources=2, noise=0.1), 22, d
    )
    assert len(t["pieces"]) == 19 and set(t["targets"]) == set(ids[:2])
    assert all(
        t["pieces"][i]["source"] == t["pieces"][j]["source"] for i, j in t["edges"]
    )


@pytest.mark.skipif(not coco.INDEX.exists(), reason="local COCO not indexed")
def test_pause_resume_cancel(tmp_path):
    import time, threading
    from training import experiments as e

    e.atomic(
        tmp_path / "config.json",
        Config(count=3, downstream=False, save=False).model_dump(),
    )
    mark = tmp_path / "control"
    mark.write_text("pause")

    def worker():
        with pytest.raises(SystemExit):
            e.run(tmp_path)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def wait(state):
        for _ in range(200):
            p = tmp_path / "status.json"
            if p.exists() and e.read(p)["state"] == state:
                return
            time.sleep(0.05)
        pytest.fail(state)

    wait("paused")
    mark.write_text("resume")
    wait("running")
    mark.write_text("cancel")
    thread.join(30)
    wait("cancelled")
