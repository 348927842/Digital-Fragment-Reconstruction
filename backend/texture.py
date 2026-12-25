"""Local seam ranking. Only fragments and retrieved hypotheses enter this module."""
import cv2
import numpy as np

DEFAULTS = dict(rank=.5, pixel=.05, entropy=3., variance=625., gradient=16., appearance_discount=.45,
                fit=3., shape=1., closure=4., radius=7., support=2.,
                contact_samples=7, opposition=.75, top_k=3, close=1.0, low=.55, witness_floor=0.)


def richness(patch, cfg):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    values = []
    for strip in np.split(gray, 2):
        hist = np.bincount(strip.ravel() >> 4, minlength=16)
        p = hist[hist > 0] / strip.size
        entropy = -(p * np.log2(p)).sum()
        dx, dy = [cv2.Sobel(strip, cv2.CV_32F, x, 1-x, scale=1/8) for x in (0,1)]
        values.append((min(1, entropy/cfg['entropy']) +
                       min(1, strip.var()/cfg['variance']) +
                       min(1, cv2.magnitude(dx,dy).mean()/cfg['gradient'])) / 3)
    return min(values)


def rerank(tiles, cands, scores, threshold, policy, quality, margins, cfg):
    from backend.reconstruction import residual
    ranks = scores.copy().astype(float)
    risk = np.zeros(len(scores))
    graph = {}
    active = np.flatnonzero((scores >= threshold) & (quality >= policy['weak']))
    for k in active:
        c = cands[k]
        # Repeated high-frequency patterns can be locally rich but non-distinctive.
        risk[k] = max(1-richness(c['patch'], cfg),
                      1-min(1, abs(margins[k])/cfg['close']))
        # C has no separate MAE term. Discount its learned appearance logit,
        # retaining the original contour penalty and the calibrated admission gate.
        ranks[k] -= cfg["pixel"]*(1-risk[k])*c["pixel"]/8
        ranks[k] -= risk[k]*(cfg['appearance_discount']*max(0, scores[k]+.6*c['shape']-cfg.get('appearance_origin',0.))
                             + cfg['fit']*c['error'] + cfg['shape']*c['shape'])
        if quality[k] >= cfg['witness_floor']:
            i,j = c['i'],c['j']
            graph.setdefault(i,{}).setdefault(j,[]).append(c['T'])
            graph.setdefault(j,{}).setdefault(i,[]).append(np.linalg.inv(c['T']))
    closed = set()
    for k in active:
        c = cands[k]
        a,b = graph.get(c['i'],{}),graph.get(c['j'],{})
        # One distinct third fragment must reproduce the same rigid pose.
        if any(residual(U, c['T']@V, tiles[h]) < cfg['radius']
               for h in a.keys() & b.keys() for U in a[h] for V in b[h]):
            closed.add(k)
            ranks[k] += cfg['closure']*risk[k]
    return ranks, risk, closed
