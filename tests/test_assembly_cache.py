import numpy as np

from backend.reconstruction import AssemblyProfile, assemble


def test_greedy_reuses_only_unchanged_group_checks():
    tile = np.full((16, 16, 4), 255, np.uint8)
    tiles = [tile] * 4

    def candidate(i, j, x):
        pose = np.eye(3)
        pose[0, 2] = x
        return dict(i=i, j=j, T=pose, length=16, error=0.)

    candidates = [
        candidate(0, 1, 0),   # Reject, then encounter again after 2 and 3 merge.
        candidate(2, 3, 16),
        candidate(0, 2, 16),  # Changes the group containing 0.
        candidate(0, 1, -16),
    ]
    scores = np.array([4., 3., 2., 1.])
    baseline, cached = AssemblyProfile(), AssemblyProfile()
    history, cached_history = [], []
    before = assemble(tiles, candidates, scores, 0., history, cache=False, profile=baseline)
    after = assemble(tiles, candidates, scores, 0., cached_history, profile=cached)

    assert history == cached_history
    assert [step['candidate'] for step in history] == [1, 2, 3]
    assert [list(group) for group in before] == [list(group) for group in after]
    for original, optimized in zip(before, after):
        for index, pose in original.items():
            np.testing.assert_array_equal(pose, optimized[index])
    assert cached.proposals == baseline.proposals == 6
    assert cached.overlap_rejections == baseline.overlap_rejections == 3
    assert cached.cached_rejections == 1
    assert baseline.raster_calls == 18
    assert cached.raster_calls == 5
