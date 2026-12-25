from backend.selection import border_overlap, rank_alternatives
import numpy as np


def test_only_thin_supported_overlap_can_pass():
    seam = dict(pair=[0, 1], reasons=['碎片明显重叠'], overlap=.06, longest=60, valid=50,
                gap=1, contrast=18, correlation=.94, mismatch=5, conflict=.01)
    graph = {0: {2}, 1: {2}, 2: {0, 1}}
    mask = np.ones((30, 30), bool)
    def check(offset=28, links=graph, **changes):
        return border_overlap(dict(seam, **changes), links, [(0, 0, mask), (offset, 0, mask)])
    assert check()
    assert not check(offset=27)
    assert not check(links={0: set(), 1: set()})
    assert not check(overlap=.1)
    assert not check(correlation=None)
    assert not check(conflict=.6)
    assert not check(contrast=1)
    assert not check(reasons=['碎片明显重叠', '连续轮廓同向，几何冲突'])


def test_discount_requires_connected_evidence_and_preserves_multiple_sources():
    def coverage(reference, risk='low', loops=1., fill=.98, reverse=False, total=1.):
        def method(groups, status, support):
            return dict(quality=dict(_components=groups, risk=status, loop_support=support,
                                     reliable_coverage=1., fill=.8, seams=[dict(closed=True)],
                                     overlap=0., score=.9, usage=1.))
        split = method([(set(range(5)), .8), ({5,6,7}, .7), ({8,9,10,11}, 1.)], 'low', 1.)
        other = method([(reference, fill)], risk, loops)
        other['quality']['reliable_coverage'] = total
        rank_alternatives([other, split] if reverse else [split, other], [1]*12)
        assert '_components' not in split['quality']
        return split['quality']['reliable_coverage']

    all_ids = set(range(12))
    assert coverage(all_ids) == coverage(set(range(8)), reverse=True) == .925
    assert coverage(set(range(7))) == 1.
    assert coverage(all_ids, 'high') == 1.
    assert coverage(all_ids, loops=.5) == 1.
    assert coverage(all_ids, fill=.6) == 1.
    assert coverage(set(range(8)), total=.7) == 1.
