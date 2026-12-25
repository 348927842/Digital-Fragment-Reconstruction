"""Evidence-gated component fusion for the multiscale matcher."""
import numpy as np
from scipy.spatial import cKDTree
from backend.matching import trace,_arc_features

def strength(c,score):
    return score+1.5*np.log(max(c['length'],1)/24)-c['error']

def evidence(cands,scores,competitors=None,top_k=3):
    """Competition for the same local arc on either endpoint."""
    q=np.array([strength(c,s) for c,s in zip(cands,scores)])
    best={}
    keys=[]
    for k,c in enumerate(cands):
        x=c['anchor']; y=(x-c['T'][:2,2])@c['T'][:2,:2]
        arcs=[(c['i'],*np.floor(x/18)),(c['j'],*np.floor(y/18))]
        keys.append(arcs)
        for a in arcs:best.setdefault(a,[]).append(k)
    margins=[]
    for k,arcs in enumerate(keys):
        comp=[]
        alternatives=[]
        for h in set(index for arc in arcs for index in best[arc]):
            if h==k:continue
            c,b=cands[k],cands[h]
            if (c['i'],c['j'])==(b['i'],b['j']):
                # Nearby rigid predictions of one seam corroborate one another.
                probe=np.array([[0,0,1],[60,0,1],[0,60,1]])
                if np.linalg.norm(probe@(c['T'][:2]-b['T'][:2]).T,axis=1).mean()<7:continue
            comp.append(q[h])
            if competitors is not None and np.isfinite(q[h]):alternatives.append(h)
        if competitors is not None:competitors[k]=sorted(alternatives,key=lambda h:(-q[h],h))[:top_k]
        top=max((v for v in comp if np.isfinite(v)),default=-100)
        margins.append(q[k]-top if np.isfinite(q[k]) else -np.inf)
    return q,np.array(margins)

def choose_layout(trials, closed, policy, note):
    """Keep trial poses private until independent contacts resolve the contest."""
    if not trials:
        return None
    if len(trials) == 1:
        return trials[0]

    def rank(trial):
        priority, _, _, _, support, k, left, *_ = trial
        endpoints = {i for pair in support for i in pair}
        independent = min(len(endpoints & left.keys()), len(endpoints - left.keys()))
        return priority + 2*min(2, independent-1) + 1.5*(k in closed)

    ordered = sorted(trials, key=rank, reverse=True)
    if rank(ordered[0])-rank(ordered[1]) < policy['margin']:
        for trial in trials:
            note(trial[5], 'layout_deferred')
        return None
    for trial in ordered[1:]:
        note(trial[5], 'layout_rollback', winner=int(ordered[0][5]))
    return ordered[0]


def square_witnesses(tiles, cands, eligible, quality, width):
    """Two disjoint two-hop paths predicting the same opposite corner."""
    from backend.grid import rectangle
    from backend.reconstruction import residual
    rectangles = {i for i,t in enumerate(tiles) if rectangle(t) is not None}
    graph = {}
    slots = {}
    for k in sorted(eligible,key=lambda k:-quality[k]):
        c = cands[k]
        i,j = c['i'],c['j']
        if i not in rectangles or j not in rectangles:
            continue
        for a,b,T in ((i,j,c['T']),(j,i,np.linalg.inv(c['T']))):
            point = T[:2,:2] @ (np.array(tiles[b].shape[1::-1])/2) + T[:2,2]
            direction = point - np.array(tiles[a].shape[1::-1])/2
            angle = np.arctan2(direction[1],direction[0])
            slot = (a,round(angle*2/np.pi)%4)
            if slots.get(slot,0) < width:
                slots[slot] = slots.get(slot,0)+1
                graph.setdefault(a,[]).append((b,T,k,direction))
    witnesses = set()
    for i,links in graph.items():
        paths = {}
        for j,T,k,axis in links:
            for h,U,l,other in graph.get(j,[]):
                if i==h or abs(axis @ T[:2,:2] @ other) > .2*np.linalg.norm(axis)*np.linalg.norm(other):
                    continue
                pose = T @ U
                for previous,corner,first,second,side in paths.get(h,[]):
                    if corner==j or abs(axis @ side) > .2*np.linalg.norm(axis)*np.linalg.norm(side):
                        continue
                    if residual(previous,pose,tiles[h]) < 6:
                        witnesses.update((k,l,first,second))
                paths.setdefault(h,[]).append((pose,j,k,l,axis))
    return witnesses


def soft_merge(tiles,cands,scores,threshold,policy,history=None,audit=None,retry=None,initial=None,*,profile=None,preferred=(),decision_trace=False):
    from backend.reconstruction import raster,residual,project
    draw=raster if profile is None else profile.raster
    if profile is not None:profile.above_threshold=int(np.count_nonzero(scores>=threshold))
    # Keep pure-only alternatives for deferred recovery so correlated
    # near-duplicates cannot displace seeds by changing their margins.
    if any(c.get('added') for c in cands):
        scores=np.where([c.get('added',False) for c in cands],-np.inf,scores)
    cfg=policy.get('texture')
    competitors={} if audit is not None or cfg else None
    quality,margin=evidence(cands,scores,competitors)
    eligible=np.where((scores>=threshold)&(quality>=policy['weak']))[0]
    width = policy.get('layout_width', 0)
    closed = set()
    if cfg:
        from backend.texture import rerank
        original=quality
        adjusted,risk,closed=rerank(tiles,cands,scores,threshold,policy,quality,margin,cfg)
        adjusted[np.setdiff1d(np.arange(len(scores)),eligible)]=-np.inf
        quality,margin=evidence(cands,adjusted,competitors,cfg['top_k'])
        local=quality.copy()
        quality[eligible]=original[eligible]+cfg["rank"]*(quality[eligible]-original[eligible])
        deferred={k for k in eligible if margin[k]<policy['margin'] or
                  (risk[k]>=cfg['low'] and margin[k]<cfg['close'])}
    if width:
        squares = square_witnesses(tiles,cands,eligible,quality,width)
        closed.update(squares)
        if squares:
            quality[list(squares)] += 3.
    strong={k for k in eligible if quality[k]>=policy['strong'] and margin[k]>=policy['margin'] and cands[k]['error']<=policy['error'] and cands[k]['length']>=policy['length']}
    if audit is not None and decision_trace:
        audit.append(dict(stage='admission',threshold=float(threshold),
                          candidate_gate=np.flatnonzero(scores>=threshold).tolist(),
                          eligible=eligible.tolist(),strong=sorted(map(int,strong)),
                          closed=sorted(map(int,closed)) if cfg else []))
    # Anti-aliasing and fitted contour centrelines can overlap by 1-2 pixels
    # along a long joint. Evaluate structural penetration on the mask cores.
    import cv2
    cores=[]
    for tile in tiles:
        core=tile.copy()
        core[:,:,3]=cv2.erode(tile[:,:,3],np.ones((5,5),np.uint8))
        cores.append(core)
    by_pair={}
    for k,c in enumerate(cands):
        if np.isfinite(scores[k]):by_pair.setdefault((c['i'],c['j']),[]).append(c)
    groups=initial.copy() if initial is not None else [{i:np.eye(3)} for i in range(len(tiles))]
    outlines=[trace(t) for t in tiles]
    contours=[pts[::2] for pts in outlines]
    features=[_arc_features(t,p) for t,p in zip(tiles,outlines)]
    colors=[band[::2,:2].mean(1) for band,_ in features]
    normals=[normal[::2] for _,normal in features]
    areas=[np.count_nonzero(t[:,:,3]) for t in tiles]
    retrying=False
    postponed=set()
    while True:
        checks={}
        def note(k,reason,**values):
            if audit is not None:checks[int(k)]=dict(reason=reason,**values)
        owner={i:g for g,state in enumerate(groups) for i in state}
        opts={}
        active=eligible
        accepted_strong=strong
        if retrying:
            active=np.where((scores>=threshold)&(quality>=policy['weak'])&
                            (margin>=retry['margin']))[0]
            accepted_strong={k for k in active if cands[k]['length']>=retry['length'] and
                             cands[k]['error']<=retry['error'] and quality[k]>=retry['quality']}
        for k in active:
            c=cands[k]; i,j=c['i'],c['j']; g,h=owner[i],owner[j]
            if g==h or (retrying and min(len(groups[g]),len(groups[h]))<2):continue
            T=groups[g][i]@c['T']@np.linalg.inv(groups[h][j])
            if g>h:g,h=h,g; T=np.linalg.inv(T)
            opts.setdefault((g,h),[]).append((k,T))
        proposals=[]
        for (g,h),choices in opts.items():
            for k,T in choices:
                if cfg and k in deferred:
                    if len(competitors[k])>=cfg['top_k'] and local[competitors[k][-1]]>local[k]:
                        note(k,'outside_top_k');continue
                elif k not in accepted_strong and margin[k]<policy['margin']:
                    note(k,'margin');continue
                support={}
                for l,U in choices:
                    c=cands[l]; i,j=c['i'],c['j']
                    moving=j if j in groups[h] else i
                    if residual(T@groups[h][moving],U@groups[h][moving],tiles[moving])<=6:
                        support[i,j]=max(quality[l],support.get((i,j),-100))
                if cfg and k in deferred and len(support)<2 and k not in closed:
                    note(k,'ambiguous');continue
                if len(support)<2 and k not in accepted_strong and not (width and k in closed):
                    note(k,'single_evidence',support=len(support))
                    if retrying:continue
                    seed= min(len(groups[g]),len(groups[h]))==1
                    if not seed or quality[k]<policy.get('seed',policy['strong']) or margin[k]<policy['margin']:continue
                    if max(len(groups[g]),len(groups[h]))>=3:continue
                proposals.append((quality[k]+min(3,len(support)-1)*(1+cfg['support']*risk[k] if cfg else 1),g,h,T,support,k))
        ordered = sorted(proposals,key=lambda p:(p[-1] not in preferred,-p[0]))
        trials = []
        for priority,g,h,T,support,k in ordered:
            if (g,h) in postponed:
                continue
            if trials:
                first = trials[0]
                if (g,h) != first[1:3] or first[0]-priority > 4:
                    continue
                rep = next(iter(groups[h]))
                if any(residual(T@groups[h][rep],t[3]@groups[h][rep],tiles[rep]) < 7 for t in trials):
                    continue
            if profile is not None:profile.proposals+=1
            representative=next(iter(groups[h]))
            conflict=any(gg==g and hh==h and abs(priority-rank)<policy['margin'] and
                         residual(T@groups[h][representative],U@groups[h][representative],tiles[representative])>8
                         for rank,gg,hh,U,_,_ in proposals)
            if conflict and not width:
                note(k,'competition');continue
            A=groups[g]; B={i:T@M for i,M in groups[h].items()}
            B=refine_bridge(A,B,contours,normals)
            if len(A)+len(B)>=3:
                refined=relax_contacts({**A,**B},contours,normals,colors)
                A={i:refined[i] for i in A}; B={i:refined[i] for i in B}
            # The refined bridge must retain support at its original pose tolerance.
            consistent={}
            for pair,value in support.items():
                i,j=pair
                P=A.get(i,B.get(i)); Q=A.get(j,B.get(j))
                if any(residual(P@c['T'],Q,tiles[j])<=7 for c in by_pair[pair]):
                    consistent[pair]=value
            if not consistent or (cfg and k in deferred and k not in closed and len(consistent)<2) or (min(len(A),len(B))>=2 and len(consistent)==1 and k not in accepted_strong):
                note(k,'refined_support',support=len(consistent));continue
            support=consistent
            # Check every physically visible cross-component contact, including
            # seams other than the proposed bridge; enforce overlap per fragment.
            # Short incidental contacts are less reliable after a long,
            # unambiguous bridge has been checked against the mask cores.
            contact_samples=10 if retrying and k in accepted_strong else 7
            valid=True
            geometry=[]
            # A weak pair can be staged privately. Before extending a layout,
            # require a second physical contact even on the retry path.
            needs_contact=(cfg and risk[k]>=cfg['low'] and quality[k]<policy['strong']
                           and k not in closed and len(A)+len(B)>2 and len(support)<2)
            for i,P in A.items():
                if not valid:break
                pts=project(P,contours[i]); tree=cKDTree(pts)
                for j,Q in B.items():
                    other=project(Q,contours[j])
                    if np.any(pts.max(0)+3<other.min(0)) or np.any(other.max(0)+3<pts.min(0)):continue
                    pair=tuple(sorted((i,j)))
                    if pair not in support and (tree.query(other)[0]<2.5).sum()>=(1 if 'contact_run' in policy else contact_samples):
                        fixed,moving=(P,Q) if i<j else (Q,P)
                        if not any(residual(fixed@c['T'],moving,tiles[pair[1]])<7 for c in by_pair.get(pair,[])):
                            # A short contact can be absent from retrieval. Test it
                            # directly at the proposed layout before vetoing a bridge.
                            distance,indices=tree.query(other)
                            touch=distance<2.5
                            normal_a=normals[i][indices[touch]]@P[:2,:2].T
                            normal_b=normals[j][touch]@Q[:2,:2].T
                            opposite=np.mean((normal_a*normal_b).sum(1)<-.5)
                            mae=np.abs(colors[i][indices[touch]]-colors[j][touch]).mean()
                            reject=opposite<.75 or mae>policy['contact_mae']
                            if 'contact_run' in policy:
                                from backend.contacts import contact_details
                                segments=contact_details(pts,other,normals[i]@P[:2,:2].T,
                                    normals[j]@Q[:2,:2].T,colors[i],colors[j],policy['contact_run'])
                                reject=any(seg['reject'] for seg in segments)
                            if reject:
                                note(k,'contact',pair=list(pair),opposite=float(opposite),mae=float(mae))
                                valid=False; break
                    if needs_contact and pair not in support:
                        distance,indices=tree.query(other)
                        touch=distance<2.5
                        if touch.sum()>=cfg['contact_samples']:
                            na=normals[i][indices[touch]]@P[:2,:2].T
                            nb=normals[j][touch]@Q[:2,:2].T
                            if np.mean((na*nb).sum(1)<-.5)>=cfg['opposition']:
                                needs_contact=False
                    _,over,_=draw({i:P,j:Q},cores)
                    if audit is not None:geometry.append(dict(pair=list(pair),core_overlap=int(over),limit=.012*min(areas[i],areas[j])))
                    if over>.012*min(areas[i],areas[j]):
                        if profile is not None:profile.overlap_rejections+=1
                        note(k,'overlap',pair=list(pair),pixels=int(over),limit=.012*min(areas[i],areas[j]))
                        valid=False; break
            # Trial poses stay private until the whole layout passes validation.
            if valid and min(len(A),len(B))>=2 and 'geometry' in cands[k]:
                reason=bridge_check(A,B,cands[k],support,contours,areas)
                if reason:
                    note(k,reason,support=len(support));continue
            if valid and needs_contact:
                note(k,'weak_texture');continue
            if valid:
                trials.append((priority,g,h,T,support,k,A,B,geometry))
                if len(trials) >= max(1,width):
                    break
        chosen = choose_layout(trials, closed if cfg else set(), policy, note)
        if chosen is not None:
            postponed.clear()
            priority,g,h,T,support,k,A,B,geometry = chosen
            if profile is not None:profile.merge_sizes.append([len(A),len(B),len(A)+len(B)])
            if history is not None:
                c=cands[k]
                history.append(dict(candidate=int(k),left=sorted(A),right=sorted(B),bridge=[c['i'],c['j']],support=[list(p) for p in support],
                                    cnn=float(scores[k]),quality=float(quality[k]),margin=float(margin[k]),
                                    contact=c['length'],fit_error=c['error'],strong=bool(k in accepted_strong),retry=retrying))
                if cfg:history[-1].update(risk=float(risk[k]),closed=k in closed,deferred=k in deferred)
                if audit is not None:history[-1].update(competitors=competitors[k],geometry=geometry,refined_support=len(support),contact_veto=False,competition_veto=False)
                if width and len(trials)>1:
                    history[-1]['layouts'] = [int(t[5]) for t in trials]
            if audit is not None and decision_trace:
                audit.append(dict(retry=retrying,checks=checks,accepted=int(k),
                                  threshold=float(threshold)))
            groups[g]={**A,**B}; groups.pop(h)
        elif trials:
            if audit is not None and decision_trace:
                audit.append(dict(retry=retrying,checks=checks,accepted=None,
                                  threshold=float(threshold)))
            postponed.add(trials[0][1:3])
            continue
        else:
            if audit is not None:
                audit.append(dict(retry=retrying,checks=checks,
                                  threshold=float(threshold)))
            if retry is not None and not retrying:
                postponed.clear()
                retrying=True
                continue
            return groups





def refine_bridge(A,B,contours,normals):
    """Bounded point-to-plane alignment of all visible opposing outlines."""
    from backend.reconstruction import project
    target=np.vstack([project(P,contours[i]) for i,P in A.items()])
    n_target=np.vstack([normals[i]@P[:2,:2].T for i,P in A.items()])
    source=np.vstack([project(Q,contours[j]) for j,Q in B.items()])
    n_source=np.vstack([normals[j]@Q[:2,:2].T for j,Q in B.items()])
    tree=cKDTree(target); motion=np.eye(3)
    for _ in range(4):
        points=project(motion,source); distance,idx=tree.query(points)
        n=n_target[idx]
        active=(distance<5)&(((n_source@motion[:2,:2].T)*n).sum(1)<-.55)
        if active.sum()<10:break
        p=points[active]; pivot=p.mean(0); a=n[active]
        rhs=((target[idx[active]]-p)*a).sum(1)-1.
        rot=(p[:,0]-pivot[0])*a[:,1]-(p[:,1]-pivot[1])*a[:,0]
        design=np.column_stack([a,rot]); weights=1/np.maximum(1,np.abs(rhs)/2)
        lhs=design.T@(weights[:,None]*design)+np.diag([2.,2.,250.])
        dx,dy,theta=np.linalg.solve(lhs,design.T@(weights*rhs))
        theta=np.clip(theta,-.035,.035); c,s=np.cos(theta),np.sin(theta)
        R=np.array([[c,-s],[s,c]]); step=np.eye(3);step[:2,:2]=R
        step[:2,2]=pivot-R@pivot+np.clip([dx,dy],-2,2)
        next_motion=step@motion
        if np.linalg.norm(project(next_motion,source)-source,axis=1).mean()>5:break
        motion=next_motion
    return {j:motion@Q for j,Q in B.items()}

def relax_contacts(state,contours,normals,colors):
    """Solve small rigid pose corrections jointly, retaining the initial layout prior."""
    from backend.reconstruction import project
    ids=list(state); poses=dict(state)
    for _ in range(3):
        points=[project(poses[i],contours[i]) for i in ids]
        centers=[p.mean(0) for p in points]
        ns=[normals[i]@poses[i][:2,:2].T for i in ids]
        trees=[cKDTree(p) for p in points]
        blocks=[]; residuals=[]
        for h,p in enumerate(points):
            for j in range(h+1,len(ids)):
                b=points[j]
                if np.any(p.max(0)+5<b.min(0)) or np.any(b.max(0)+5<p.min(0)):continue
                dist,idx=trees[h].query(b,k=3)
                compatible=(ns[h][idx]*ns[j][:,None]).sum(2)<-.55
                chroma=np.abs(colors[ids[h]][idx]-colors[ids[j]][:,None]).mean(2)
                costs=dist+.09*chroma+10*(~compatible)
                at=np.arange(len(b)); pick=costs.argmin(1)
                good=(dist[at,pick]<5)&compatible[at,pick]&(chroma[at,pick]<50)
                if good.sum()<6:continue
                ix=idx[at,pick][good]; a=p[ix]; bb=b[good]; n=ns[h][ix]
                # Angles use units of 1/50 rad, comparable to a pixel translation.
                block=np.zeros((len(a),3*len(ids)))
                for slot,pts,sgn in [(h,a,-1),(j,bb,1)]:
                    v=pts-centers[slot]
                    jac=np.column_stack([n,(v[:,0]*n[:,1]-v[:,1]*n[:,0])/50])
                    block[:,3*slot:3*slot+3]=sgn*jac
                blocks.append(block); residuals.append(((a-bb)*n).sum(1)-1.)
        if not blocks:break
        J=np.vstack(blocks); rhs=np.concatenate(residuals)
        H=J.T@J+np.eye(J.shape[1])*3
        correction=np.linalg.solve(H,J.T@rhs).reshape(-1,3)
        for slot,(dx,dy,angle) in enumerate(correction):
            theta=np.clip(angle/50,-.025,.025); c,s=np.cos(theta),np.sin(theta)
            R=np.array([[c,-s],[s,c]]); step=np.eye(3);step[:2,:2]=R
            center=centers[slot];step[:2,2]=center-R@center+np.clip([dx,dy],-1.5,1.5)
            i=ids[slot]; proposal=step@poses[i]
            if np.linalg.norm(project(proposal,contours[i])-project(state[i],contours[i]),axis=1).mean()<4:
                poses[i]=proposal
    return poses


def recover_split(groups, tiles, cands, scores, threshold, history, policy):
    """Revisit the last join of a stalled component before closing a rectangle."""
    import cv2
    from backend.reconstruction import project, residual, raster

    if len(groups) < 2 or sum(len(g) >= 3 for g in groups) < 2:
        return groups
    hulls = [cv2.convexHull(trace(t).astype(np.float32)).reshape(-1, 2) for t in tiles]
    areas = [int((t[:, :, 3] > 127).sum()) for t in tiles]
    eligible = [int(k) for k in np.flatnonzero(scores >= threshold)
                if cands[k]['length'] >= policy['length']
                and cands[k]['error'] <= 1.7 and cands[k]['pixel'] <= policy['contact_mae']]
    eligible.sort(key=lambda k: strength(cands[k], scores[k]), reverse=True)

    def footprint(state):
        points = np.vstack([project(M, hulls[i]) for i, M in state.items()])
        w, h = cv2.minAreaRect(points.astype(np.float32))[1]
        return (w + 1) * (h + 1)

    def join(a, b, k):
        e = cands[k]
        i, j = e['i'], e['j']
        if i in a:
            T = a[i] @ e['T'] @ np.linalg.inv(b[j])
        else:
            T = a[j] @ np.linalg.inv(e['T']) @ np.linalg.inv(b[i])
        return {**a, **{n: T @ M for n, M in b.items()}}

    def variants(state):
        yield state, None
        for row in reversed(history):
            if set(row['left'] + row['right']) != state.keys():
                continue
            a = {i: state[i] for i in row['left']}
            b = {i: state[i] for i in row['right']}
            alternatives = [k for k in eligible if k != row['candidate']
                            and [cands[k]['i'], cands[k]['j']] == row['bridge']]
            for k in alternatives[:8]:
                yield join(a, b, k), k
            break

    def supports(state, k):
        e = cands[k]
        i, j = e['i'], e['j']
        return residual(state[i] @ e['T'], state[j], tiles[j]) < 7

    groups = groups.copy()
    while True:
        owner = {i: n for n, g in enumerate(groups) for i in g}
        links = {}
        for k in eligible:
            e = cands[k]
            a, b = sorted((owner[e['i']], owner[e['j']]))
            if a != b and min(len(groups[a]), len(groups[b])) >= 3:
                links.setdefault((a, b), []).append(k)
        best = None
        for (a, b), keys in links.items():
            A, B = groups[a], groups[b]
            area = sum(areas[i] for i in (*A, *B))
            if area / (footprint(A) + footprint(B)) > .88:
                continue
            options = [(x, B, k) for x, k in variants(A)]
            options.extend((A, y, k) for y, k in variants(B) if k is not None)
            for x, y, revised in options:
                for k in keys[:16]:
                    state = join(x, y, k)
                    fill = area / footprint(state)
                    if not .94 <= fill <= 1.04:
                        continue
                    pairs = {(cands[l]['i'], cands[l]['j']) for l in keys if supports(state, l)}
                    if len(pairs) < 2:
                        continue
                    _, overlap, _ = raster(state, tiles)
                    if overlap > .025 * area:
                        continue
                    rank = fill - overlap / area
                    if best is None or rank > best[0]:
                        best = rank, a, b, state, k, revised, pairs
        if best is None:
            return groups
        _, a, b, state, k, revised, pairs = best
        if revised is not None:
            alt = cands[revised]
            row = next(r for r in reversed(history)
                       if r['bridge'] == [alt['i'], alt['j']])
            old = row['candidate']
            left_ids, right_ids = row['left'], row['right']
            row.clear()
            row.update(candidate=revised, replaced=old, bridge=[alt['i'], alt['j']],
                       left=left_ids,
                       right=sorted(right_ids), support=[[alt['i'], alt['j']]],
                       contact=alt['length'], fit_error=alt['error'], cnn=float(scores[revised]),
                       quality=float(strength(alt, scores[revised])), retry=True)
        e = cands[k]
        history.append(dict(candidate=k, left=sorted(groups[a]), right=sorted(groups[b]),
                            bridge=[e['i'], e['j']], support=sorted(pairs), retry=True,
                            revised_candidate=revised, contact=e['length'], fit_error=e['error'],
                            cnn=float(scores[k]), quality=float(strength(e, scores[k]))))
        groups[a] = state
        groups.pop(b)


def bridge_check(A,B,c,support,contours,areas):
    import cv2
    from backend.reconstruction import project
    def fill(state):
        pts=np.vstack([project(M,contours[i]) for i,M in state.items()])
        rect=cv2.minAreaRect(pts.astype('float32'))
        return sum(areas[i] for i in state)/max(1,np.prod(rect[1]))
    combined=fill({**A,**B})
    if combined<.75*min(fill(A),fill(B)):
        return 'rollback_gap'
    if len(support)>1:return None
    g=c['geometry']
    def direction(state):
        votes=[]
        for i,M in state.items():
            poly=cv2.approxPolyDP(project(M,contours[i]).astype('float32'),1.5,True)[:,0]
            for x,y in np.roll(poly,-1,axis=0)-poly:
                length=np.hypot(x,y)
                if length>=45:votes.append(length*np.exp(4j*np.arctan2(y,x)))
        if votes and abs(sum(votes))>.85*sum(map(abs,votes)):return sum(votes)
    a,b=direction(A),direction(B)
    if a is not None and b is not None:
        if abs(np.angle(a/b))>np.deg2rad(4*7):return 'rollback_axis'
        if g['coverage']>=.8 and g['opposition']>=.85 and c['length']>=45 and combined>.45:return None
    # A subpixel fit can support a shorter, nearly straight arc.
    if (g['coverage']>=.95 and g['opposition']>=.95 and g['chamfer']<.75
            and c['error']<.8 and c['length']>=45 and combined>.45):
        return None
    if (g['coverage']<.9 or g['opposition']<.9 or g['chamfer']>1.35
            or g['mismatch']>.15 or c['length']<60):
        return 'rollback_arc'
    if combined<.65 and not c['straight']:
        return 'rollback_sparse'
    return None
