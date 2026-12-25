"""Metrics from persisted candidate scores, independent of inference."""
from collections import Counter
from itertools import groupby

from backend.reconstruction import positive_queries


def seam_curves(candidates, edges, thresholds):
    queries=positive_queries(candidates)
    positives=sum(c['ok'] for c in candidates)
    covered=len({(c['i'],c['j']) for c in candidates if c['ok']})
    result=dict(queries=len(queries),positives=positives,candidates=len(candidates),
                covered=covered,edges=edges,series={})
    for method in ('pixel','cnn'):
        ordered=sorted(candidates,key=lambda c:-c[method])
        first=Counter(next(i for i,c in enumerate(sorted(q,key=lambda c:-c[method]),1) if c['ok']) for q in queries)
        total=0;top=[]
        for k in range(1,max(map(len,queries),default=0)+1):
            total+=first[k]
            top.append(dict(k=k,hits=total,rate=total/len(queries)))
        def point(threshold,tp,accepted):
            return dict(threshold=threshold,tp=tp,accepted=accepted,
                        recall=tp/positives if positives else None,
                        precision=tp/accepted if accepted else None)
        pr=[];tp=accepted=0
        if positives:
            for value,ties in groupby(ordered,key=lambda c:c[method]):
                bucket=list(ties);tp+=sum(c['ok'] for c in bucket);accepted+=len(bucket)
                pr.append(point(value,tp,accepted))
        threshold=thresholds[method]
        selected=[c for c in ordered if c[method]>=threshold]
        result['series'][method]=dict(top=top,pr=pr,
            deployment=point(threshold,sum(c['ok'] for c in selected),len(selected)))
    return result
