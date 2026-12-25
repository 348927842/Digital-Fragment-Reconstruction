from backend.selection import rank_layout, review_final_risk, fallback_key


def layout(overlap=.05, geometry=True, broken=False):
    seams = [dict(pair=[i,(i+1)%10],risk='low',closed=True) for i in range(10)]
    if broken:
        seams.pop()
    seams.append(dict(pair=[0,5],risk='high',overlap=overlap,geometry_conflict=geometry))
    q=dict(usage=1.,fill=.96,loop_support=1.,overlap=.01,seams=seams,
           reliable_coverage=1.,risk='high')
    rank_layout(q)
    assert q['risk']=='high' and 'risk_penalty' not in q
    review_final_risk(q,[1]*10)
    return q


def test_local_penalty_needs_independent_support():
    weak=layout(0,False)
    medium=layout()
    assert weak['risk']==medium['risk']=='low'
    assert medium['score'] < weak['score'] < weak['raw_score']
    assert medium['seams'][-1]['risk']=='high'
    assert layout(.14)['risk']=='high'
    unsupported=layout(broken=True)
    assert unsupported['risk']=='uncertain'
    assert fallback_key({'quality':unsupported}) < fallback_key({'quality':dict(risk='uncertain',score=.4)})


def test_conflicts_cannot_support_each_other():
    q=layout()
    q['seams'][0].update(risk='high',geometry_conflict=True,overlap=.05)
    q['risk']='high'
    rank_layout(q)
    review_final_risk(q,[1]*10)
    assert q['risk']=='uncertain'
    assert q['affected_area']==.3
    assert not q['seams'][-1]['independent_support']
