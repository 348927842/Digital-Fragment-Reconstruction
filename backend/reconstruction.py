"""Unknown-count fragment assembly. run reads only the supplied fragments and weights."""
import argparse
from dataclasses import dataclass, field
import hashlib
from types import SimpleNamespace
import json
from time import perf_counter
from pathlib import Path
import cv2
import numpy as np
import torch
from backend.fragmentation import write_json
from backend.matching import find_multiscale
from backend.seam import Seam,tensor,device

def project(M,points):
    return np.asarray(points)@M[:2,:2].T+M[:2,2]

def residual(A,B,tile):
    h,w=tile.shape[:2]
    pts=[[0,0],[w,0],[0,h],[w,h]]
    return np.linalg.norm(project(A,pts)-project(B,pts),axis=1).mean()

def label(c,truth,tiles):
    i,j=c['i'],c['j']
    if [i,j] not in truth['edges']: return False
    a,b=[np.array(truth['pieces'][k]['pose']) for k in (i,j)]
    return residual(a@c['T'],b,tiles[j])<7

def raster(state,tiles):
    pts=np.vstack([project(M,[[0,0],tiles[i].shape[1::-1],[tiles[i].shape[1],0],[0,tiles[i].shape[0]]]) for i,M in state.items()])
    low=np.floor(pts.min(0)); wh=tuple((np.ceil(pts.max(0))-low+1).astype(int))
    shift=np.eye(3); shift[:2,2]=-low
    canvas=np.zeros((*wh[::-1],4),np.uint8); overlap=0
    for i,M in state.items():
        tile=cv2.warpAffine(tiles[i],(shift@M)[:2],wh,flags=cv2.INTER_NEAREST)
        mask=tile[:,:,3]>127
        overlap+=np.count_nonzero(mask&(canvas[:,:,3]>127))
        canvas[mask]=tile[mask]
    return canvas,overlap,shift

def coverage(img):
    mask=np.uint8(img[:,:,3]>127)
    pts=cv2.findNonZero(mask)
    rect=cv2.minAreaRect(pts); box=cv2.boxPoints(rect)
    # Require long observed support on all four exterior lines.
    xy=pts[:,0]
    for a,b in zip(box,np.roll(box,-1,axis=0)):
        v=b-a; length=np.linalg.norm(v)
        if length<12:return None
        axis=v/length
        near=xy[np.abs((xy-a)@(axis[::-1]*[1,-1]))<1.6]
        hist=np.histogram((near-a)@axis,bins=20,range=(0,length))[0]
        if (hist>0).sum()<17:return None
    return min(1.,float(mask.sum()/max(1,np.prod(np.array(rect[1])+1))))

@dataclass
class AssemblyProfile:
    above_threshold: int = 0
    proposals: int = 0
    overlap_rejections: int = 0
    cached_rejections: int = 0
    raster_calls: int = 0
    raster_seconds: float = 0.
    merge_sizes: list = field(default_factory=list)

    def raster(self, state, tiles):
        start = perf_counter()
        result = raster(state, tiles)
        self.raster_calls += 1
        self.raster_seconds += perf_counter() - start
        return result


def assemble(tiles,cands,scores,threshold,history=None,*,cache=True,profile=None):
    groups=[{i:np.eye(3)} for i in range(len(tiles))]
    # Tokens identify an exact group state even when list indices shift.
    tokens=list(range(len(tiles)))
    next_token=len(tokens)
    stats=[(0,np.count_nonzero(tile[:,:,3])) for tile in tiles] if cache else None
    rejected=set()
    draw=raster if profile is None else profile.raster
    order=np.where(scores>=threshold)[0]
    if profile is not None:profile.above_threshold=len(order)
    order=order[np.argsort(-scores[order])]
    while True:
        owner={i:g for g,state in enumerate(groups) for i in state}
        for k in order:
            c=cands[k]; i,j=c['i'],c['j']; g,h=owner[i],owner[j]
            if g==h:continue
            if profile is not None:profile.proposals+=1
            key=(tokens[g],tokens[h],k)
            if cache and key in rejected:
                if profile is not None:
                    profile.overlap_rejections+=1
                    profile.cached_rejections+=1
                continue
            T=groups[g][i]@c['T']@np.linalg.inv(groups[h][j])
            merged={**groups[g],**{i:T@M for i,M in groups[h].items()}}
            if cache:
                old1,area1=stats[g]
                old2,area2=stats[h]
                area=min(area1,area2)
            else:
                _,old1,_=draw(groups[g],tiles); _,old2,_=draw(groups[h],tiles)
            _,over,_=draw(merged,tiles)
            if not cache:
                area=min(sum(np.count_nonzero(tiles[i][:,:,3]) for i in groups[t]) for t in (g,h))
            if over-old1-old2>.035*area:
                if profile is not None:profile.overlap_rejections+=1
                if cache:rejected.add(key)
                continue
            if profile is not None:profile.merge_sizes.append([len(groups[g]),len(groups[h]),len(merged)])
            if history is not None:history.append(dict(candidate=int(k),bridge=[i,j],contact=c["length"],fit_error=c["error"]))
            if cache:
                replaced={tokens[g],tokens[h]}
                rejected={key for key in rejected if key[0] not in replaced and key[1] not in replaced}
                tokens[g]=next_token; tokens.pop(h); next_token+=1
                stats[g]=(over,area1+area2); stats.pop(h)
            groups[g]=merged; groups.pop(h); break
        else:return groups

def montage(images):
    cells=[]
    for img in images:
        tile=np.full((104,104,3),40,np.uint8)
        f=96/max(img.shape[:2]); thumb=cv2.resize(img,None,fx=f,fy=f)
        h,w=thumb.shape[:2]; dest=tile[:h,:w]; m=thumb[:,:,3]>127
        dest[m]=thumb[:,:,:3][m]; cells.append(tile)
    while len(cells)%6:cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i:i+6]) for i in range(0,len(cells),6)])

def write_image(path, image):
    try:
        ok, encoded = cv2.imencode(path.suffix, image)
        if not ok:
            raise OSError("OpenCV encoding failed")
        path.write_bytes(encoded.tobytes())
    except (cv2.error, OSError) as error:
        raise OSError(f"Cannot export image {path}: {error}") from error


def write_overview(dest,tiles,panels,pending):
    rows=[]
    for title,items in [('Mixed input',tiles),('Reconstructed',panels),('Pending',pending)]:
        bar=np.zeros((26,624,3),np.uint8); cv2.putText(bar,title,(8,19),0,.6,(255,255,255),1)
        rows.append(bar)
        if items:rows.append(montage(items))
    write_image(dest/'overview.jpg',np.vstack(rows))


METHODS=('pixel','cnn','soft')

def geometric_tiers(cands):
    costs=[]
    best={}
    for c in cands:
        g=c.get('geometry')
        zone=(c['i'],*np.floor(c['anchor']/18)) if g else None
        cost=0.
        secondary=False
        if g:
            if (g['chamfer']>1.85 or g['opposition']<.75 or g['coverage']<.7
                    or g['complementary']<.65 or c['error']>1.95):
                cost=np.inf
            elif c.get('added') and not c['straight'] and (c['length']<50 or c['shape']>1.55):
                secondary=True
            elif not c['straight'] and g['curvature']>.13 and c['length']>=40:
                cost=c['shape']+g['mismatch']+.4*g['chamfer']
                best[zone]=min(cost,best.get(zone,np.inf))
        costs.append((zone,cost,secondary))
    return np.array([2 if not np.isfinite(v) else int(secondary or v>best.get(z,v)+1.)
                     for z,v,secondary in costs])


def score_candidates(cands,model,d):
    start=perf_counter()
    shape=np.array([c['shape'] for c in cands])
    tiers=geometric_tiers(cands)
    pixel=3-np.array([c['pixel'] for c in cands])/8-.6*shape
    pixel_time=perf_counter()-start
    start=perf_counter()
    with torch.inference_mode():
        parts=[];batch=128;k=0
        valid=np.flatnonzero(tiers!=2)
        while k<len(valid):
            try:
                with torch.autocast('cuda',enabled=str(d).startswith('cuda')):
                    part=model(tensor([cands[i]['patch'] for i in valid[k:k+batch]],d))
                parts.append(part.float().cpu().numpy())
                k+=batch
            except torch.cuda.OutOfMemoryError:
                if batch==1:raise
                batch//=2
                torch.cuda.empty_cache()
        logits=np.zeros(len(cands))
        if parts:logits[valid]=np.concatenate(parts)
    cnn=logits-.6*shape
    for values in (cnn,pixel):
        values[tiers==2]=-1000.
        values[tiers==1]=np.minimum(values[tiers==1],-3.5)
    return {'cnn':cnn,'pixel':pixel},{'cnn':perf_counter()-start,'pixel':pixel_time}


def describe_group(state,tiles,cands,score,threshold,a):
    """Confirmed evidence only. Layout contact is evaluated independently offline."""
    img,_,shift=raster(state,tiles); cov=coverage(img) if len(state)>=3 else None
    seams={}
    for k in np.where(score>=threshold)[0]:
        c=cands[k]; i,j=c['i'],c['j']
        if i in state and j in state and residual(state[i]@c['T'],state[j],tiles[j])<7:
            seams[i,j]=max(seams.get((i,j),-np.inf),score[k])
    reason='accepted'
    if len(state)<a.min_pieces:reason='too few pieces'
    elif len(seams)<max(1,len(state)-1):reason='weak seam support'
    elif cov is not None and cov<a.coverage:reason='insufficient estimated coverage'
    return img,shift,cov,seams,reason


def adaptive_inputs(folder):
    """Separate shape families using the masks alone. Retain the original tray indices."""
    from backend.grid import rectangle
    files=sorted(folder.glob('*.png'))
    tiles=[cv2.imdecode(np.fromfile(f,np.uint8),-1) for f in files]
    regular={i for i,t in enumerate(tiles) if rectangle(t) is not None}
    irregular=[i for i in range(len(files)) if i not in regular]
    candidates=[]
    if len(irregular)>=2:
        subset=([files[i] for i in irregular],[tiles[i] for i in irregular])
        _,_,candidates=find_multiscale(folder,inputs=subset)
        for c in candidates:
            c['i'],c['j']=irregular[c['i']],irregular[c['j']]
    return (files,tiles,candidates),regular


def guard_grid_candidates(tiles, cands, scores, model, device):
    """Veto incompatible poses without replacing C's candidate indices or assembly."""
    from backend.grid import rectangle, solve
    regular = {i for i, tile in enumerate(tiles) if rectangle(tile) is not None}
    if not regular:
        return scores, 0
    groups, _, _, _ = solve(tiles, model, device, {"adaptive": True})
    owners = {i: group for group in groups if len(group) >= 3 for i in group}
    guarded = scores.copy()
    for k, candidate in enumerate(cands):
        i, j = candidate["i"], candidate["j"]
        if (i in regular) != (j in regular):
            guarded[k] = -np.inf
        elif i in owners and j in owners:
            group = owners[i]
            if group is not owners[j] or residual(group[i] @ candidate["T"], group[j], tiles[j]) >= 7:
                guarded[k] = -np.inf
    return guarded, int(np.isneginf(guarded).sum())


def fusion_weights(tiles, base):
    from backend.grid import rectangle
    if Path(base).resolve() != MODEL.resolve() or all(rectangle(t) is not None for t in tiles):
        return base
    tuned = ROOT / "models/coco-seam-calibrated/deployment.pt"
    if tuned.is_file() and model_digest(tuned) == "5ed06a1ec1043e005c5739806607944572392038e81504c828dd42c3d7b41ece":
        return tuned
    return base


def reconstruct(folder,out,a,model,d,ck,prepared=None,*,scored=None,profile=False,greedy_cache=True):
    start=perf_counter()
    trace_log=[] if getattr(a,'diagnose',False) else None
    regular=set()
    if getattr(a,'automatic',False):
        prepared,regular=adaptive_inputs(folder)
    if prepared is None:
        budget = getattr(a,'candidate_alternatives',0)
        if budget:
            files,tiles,cands = find_multiscale(folder,trace_log,alternatives=budget)
        else:
            files,tiles,cands = find_multiscale(folder) if trace_log is None else find_multiscale(folder,trace_log)
    else:
        files,tiles,cands = prepared
    timing={'candidates':perf_counter()-start if prepared is None or getattr(a,'automatic',False) else None,'count':len(cands),'methods':{}}
    scores,score_times=score_candidates(cands,model,d) if scored is None else scored
    export_started=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    write_image(out/'input.jpg',montage(tiles))
    if trace_log is not None:write_json(out/'retrieval.json',trace_log)
    def save_candidates():
        write_json(out/'candidates.json',[dict(id=k,i=c['i'],j=c['j'],T=c['T'].tolist(),anchor=c['anchor'].tolist(),shape=c['shape'],mae=c['pixel'],fit_error=c['error'],geometry=c.get('geometry'),pure=c.get('pure',False),added=c.get('added',False),**{m:float(s[k]) for m,s in scores.items()}) for k,c in enumerate(cands)])
    save_candidates()
    timing['shared_export']=perf_counter()-export_started
    for method in getattr(a,'methods',['pixel','cnn','cycle']):
        mode='cnn' if method in ('cycle','soft','feedback','fusion') else method
        score=scores[mode]; threshold=getattr(a,'thresholds',{}).get(mode,ck[mode]) if a.threshold is None else a.threshold
        dest=out/method; dest.mkdir(exist_ok=True)
        (dest/'groups.json').unlink(missing_ok=True)
        (dest/'secondary.json').unlink(missing_ok=True)
        for stale in dest.glob('group_*.png'):stale.unlink()
        history=[]
        audit=None
        method_opts=a
        c_config=None
        vetoed = 0
        grid_fallback = False
        stats=AssemblyProfile() if profile else None
        started=perf_counter()
        if method=='fusion' and not getattr(a,'legacyE',False):
            from backend.fusion import choose_model_layout, solve
            params = getattr(a, 'fusion_options', None)
            original = solve(tiles, model, d, cands, score, params)
            groups, edges, history, grid_time = original
            if grid_time['irregular']:
                grid_time['scoring'] += score_times['cnn']
            base = getattr(a, 'fusion_base', None)
            if base is not None:
                selected = fusion_weights(tiles, base)
                if selected != base:
                    fusion_model, _ = load(selected, d)
                    updated, times = score_candidates(cands, fusion_model, d)
                    tuned = solve(tiles, fusion_model, d, cands, updated['cnn'], params)
                    start_check = perf_counter()
                    prefer_tuned = choose_model_layout(tiles, original, tuned)
                    scoring = grid_time['scoring'] + tuned[3]['scoring'] + times['cnn']
                    assembly = grid_time['assembly'] + tuned[3]['assembly'] + perf_counter() - start_check
                    if prefer_tuned:
                        groups, edges, history, grid_time = tuned
                    else:
                        selected = base
                    grid_time.update(scoring=scoring, assembly=assembly, comparedModels=True)
                grid_time['model_sha256'] = model_digest(selected)
        elif method=='fusion' or len(regular)==len(tiles):
            from backend.grid import solve
            groups,edges,history,grid_time=solve(tiles,model,d,getattr(a,'grid_options',None))
        elif method in ('soft','feedback'):
            from backend.assembly import soft_merge
            threshold=getattr(a,'thresholds',{}).get('cnn',a.policy.get('floor',threshold))
            if method=='soft' and (c_config:=getattr(a,'c_calibration',None)) is not None:
                from backend.c_calibration import calibrated_options
                method_opts=calibrated_options(a,c_config)
                threshold=c_config.candidate_threshold
            audit=[] if getattr(a,'audit',False) else None
            if getattr(a,'blocked_pose',None) is not None:
                blocked=a.blocked_pose
                score=score.copy()
                score[blocked]=-np.inf
            ungated = score
            if method == 'soft' and getattr(a, 'grid_guard', False) and not getattr(a, 'supplement', 0):
                score, vetoed = guard_grid_candidates(tiles, cands, score, model, d)

            def merge_soft():
                return soft_merge(tiles,cands,score,threshold,method_opts.policy,history,audit=audit,
                                  retry=getattr(method_opts,'retry',None),profile=stats,
                                  decision_trace=getattr(method_opts,'decision_trace',False))

            groups=merge_soft()
            if getattr(a,'supplement',0) and len(groups)>1:
                owners={i:k for k,g in enumerate(groups) for i in g}
                _,_,extra=find_multiscale(folder,owners=owners,poses={i:M for g in groups for i,M in g.items()},probe_limit=a.supplement)
                known={}
                for c in cands:known.setdefault((c['i'],c['j']),[]).append(c['T'])
                added=[]
                for c in sorted(extra,key=lambda c:c['shape']+c['pixel']/8):
                    if len(added)>=2*len(tiles):break
                    pair=c['i'],c['j']
                    prior=known.setdefault(pair,[])
                    if any(residual(c['T'],T,tiles[c['j']])<4 for T in prior):continue
                    prior.append(c['T']);added.append(c)
                if added:
                    extra_scores,_=score_candidates(added,model,d)
                    cands=[*cands,*added]
                    scores={k:np.r_[scores[k],extra_scores[k]] for k in scores}
                    score=scores['cnn']
                    groups=soft_merge(tiles,cands,score,threshold,method_opts.policy,history,retry=method_opts.retry,initial=groups,profile=stats)
                    save_candidates()
                timing['added']=len(added)
            from backend.assembly import recover_split
            def finish_soft(parts):
                parts = recover_split(parts, tiles, cands, score, threshold, history, method_opts.policy)
                if getattr(method_opts,'completion',None) and method_opts.policy.get('texture'):
                    from backend.completion import complete
                    parts=complete(parts,tiles,cands,score,threshold,method_opts,history)
                return parts

            groups = finish_soft(groups)
            if vetoed and not any(
                len(g) >= method_opts.min_pieces and
                describe_group(g, tiles, cands, score, threshold, method_opts)[-1] == 'accepted'
                for g in groups
            ):
                # Sparse grids can remove every supported component. Retry the original C once.
                grid_fallback = True
                score = ungated
                history.clear()
                if audit is not None:
                    audit.clear()
                groups = finish_soft(merge_soft())
        else:groups=assemble(tiles,cands,score,threshold,history,cache=greedy_cache,profile=stats)
        if regular and len(regular)<len(tiles):
            from backend.grid import solve
            grid_groups,edges,grid_history,grid_time=solve(tiles,model,d)
            # C had no candidates touching a rectangle. E returns other shapes as isolates.
            groups=[g for g in groups if regular.isdisjoint(g)]
            groups.extend(g for g in grid_groups if regular.issuperset(g))
            history.extend(grid_history)
        if method=='feedback':
            from backend.feedback import refine
            groups,info=refine(groups,tiles,cands,score,threshold,a.policy,a.retry,getattr(a,'params',{}))
            timing['feedback']=info
        timing['methods'][method]=dict(scoring=score_times[mode],assembly=perf_counter()-started,threshold=threshold)
        if vetoed:
            timing['methods'][method]['gridVetoed'] = vetoed
            timing['methods'][method]['gridFallback'] = grid_fallback
        if c_config is not None:timing['methods'][method]['cCalibration']=c_config.model_dump()
        export_started=perf_counter()
        if method=='fusion' or len(regular)==len(tiles):timing['methods'][method]=grid_time
        if getattr(a,'automatic',False):
            timing['routing']=dict(C=len(tiles)-len(regular),E=len(regular))
        if method=='soft' and audit is not None:write_json(dest/'audit.json',audit)
        write_json(dest/'merges.json',history)
        report=[]; pending=[]; panels=[]
        for g,state in enumerate(groups):
            is_grid=method=='fusion' or regular.issuperset(state)
            if is_grid:
                img,_,shift=raster(state,tiles)
                cov=coverage(img) if len(state)>=3 else None
                seams={(i,j):s for i,j,s in edges if i in state and j in state}
                reason='accepted' if len(state)>=3 else 'insufficient fusion evidence' if method=='fusion' else 'insufficient grid evidence'
            else:
                img,shift,cov,seams,reason=describe_group(state,tiles,cands,score,threshold,method_opts)
            if reason=='accepted':
                write_image(dest/f'group_{g:03}.png',img); panels.append(img)
            else:pending.extend(tiles[i] for i in state)
            report.append(dict(group=g,algorithm='E' if is_grid else 'C' if method=='soft' else method,reason=reason,status=('局部重建，完整度未知' if reason=='accepted' and cov is None else reason),coverage=cov,poses={files[i].name:(shift@M).tolist() for i,M in state.items()},seams=[[i,j,float(v)] for (i,j),v in seams.items()]))
        write_overview(dest,tiles,panels,pending)
        write_json(dest/'groups.json',report)
        timing['methods'][method]['export']=perf_counter()-export_started
        if stats is not None:timing['methods'][method]['profile']=vars(stats)
    if getattr(a,'boundary_search',False):
        from backend.boundary_search import retry_output
        retry_output(out,tiles,model,d,a,timing)
    if getattr(a,'thresholds',None):
        timing['candidate_thresholds']=a.thresholds
    write_json(out/'timing.json',timing)

def evaluate(a):
    records=[]
    split=getattr(a,'split','test')
    for folder in sorted((a.root/'inputs'/split).iterdir()):
        out=a.output/folder.name
        truth=json.loads((a.root/'truth'/split/(folder.name+'.json')).read_text())
        files=sorted(folder.glob('*.png')); tiles=[cv2.imread(str(p),-1) for p in files]
        records.extend(evaluate_case(folder,out,truth,tiles,a.methods))
    write_json(a.output/'metrics.json',records)
    for r in records:print(r['batch'],r['method'],*[round(x,3) if x is not None else '-' for x in list(r.values())[2:]])


def labelled_candidates(out,truth,tiles):
    cands=json.loads((out/'candidates.json').read_text(encoding='utf8'))
    for c in cands:
        c['T']=np.array(c['T'])
        c['ok']=bool(label(c,truth,tiles))
    return cands


def positive_queries(candidates):
    groups={}
    for c in candidates:
        key=(c['i'],*np.floor(np.array(c['anchor'])/24))
        groups.setdefault(key,[]).append(c)
    return [g for g in groups.values() if any(c['ok'] for c in g)]


def evaluate_case(folder,out,truth,tiles,methods=METHODS):
    records=[]
    meta=truth['pieces']; targets=truth['targets']
    cands=labelled_candidates(out,truth,tiles)
    qs=positive_queries(cands)
    covered={(c['i'],c['j']) for c in cands if c['ok']}
    for method in methods:
        mode='cnn' if method in ('cycle','soft','feedback','fusion') else method
        groups=json.loads((out/method/'groups.json').read_text())
        hit=set(); wrong=0; joined=0; noise=set(); accepted=0; areas={s:0 for s in targets}
        for group in groups:
            state={int(Path(k).stem):np.array(v) for k,v in group['poses'].items()}
            for i in state:
                for j in state:
                    if i>=j:continue
                    joined+=1; wrong+=meta[i]['source']!=meta[j]['source']
                    if label(dict(i=i,j=j,T=np.linalg.inv(state[i])@state[j]),truth,tiles):hit.add((i,j))
                if len(state)>1 and not meta[i]['target']:noise.add(i)
            if group['reason']!='accepted':continue
            accepted+=1
            for anchor,P in state.items():
                s=meta[anchor]['source']
                if s not in targets:continue
                align=np.array(meta[anchor]['pose'])@np.linalg.inv(P)
                side=int(np.sqrt(truth['area']))
                width,height=truth.get('width',side),truth.get('height',side)
                union=np.zeros((height,width),np.uint8)
                for i,M in state.items():
                    if meta[i]['source']==s and residual(align@M,np.array(meta[i]['pose']),tiles[i])<7:
                        union|=cv2.warpAffine(tiles[i][:,:,3],(align@M)[:2],(width,height),flags=cv2.INTER_NEAREST)&cv2.warpAffine(tiles[i][:,:,3],np.array(meta[i]['pose'])[:2],(width,height),flags=cv2.INTER_NEAREST)
                areas[s]=max(areas[s],np.count_nonzero(union))
        distract=sum(not p['target'] for p in meta)
        records.append(dict(batch=folder.name,method=method,coverage=len(covered)/max(1,len(truth['edges'])),first=(sum(max(q,key=lambda c:c[mode])['ok'] for q in qs)/len(qs) if qs else None),adj=len(hit)/max(1,len(truth['edges'])),outputs=accepted,count_ok=int(accepted==len(targets)),cross=wrong/max(1,joined),noise=len(noise)/distract if distract else None,area=sum(areas.values())/(len(targets)*truth['area'])))
        from training.texture_study import contacts
        records[-1]['geometryF1']=contacts(groups,truth,tiles)['geometryF1']
        if method=='fusion':records[-1].update(first=None,coverage=None)
    return records

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets/model.pt"
EXAMPLE = ROOT / "assets/example"

def settings(ck, pixel=False, *, adaptive=True):
    from backend.texture import DEFAULTS
    from backend.completion import DEFAULTS as completion
    return SimpleNamespace(methods=["soft", "pixel"] if pixel else ["soft"],
                           threshold=None,min_pieces=3,coverage=.8,completion=completion.copy() if adaptive else None,
                           policy={**ck["policy"], "texture": DEFAULTS.copy()} if adaptive else ck["policy"],retry=ck.get("retry"))

def load(path, d):
    ck=torch.load(path,map_location=d)
    model=Seam().to(d);model.load_state_dict(ck["weights"])
    return model.eval(),ck

def comparison_calibration_path(model):
    model = Path(model)
    if model.resolve() == MODEL.resolve():
        return ROOT / 'assets/comparison_thresholds.json'
    return model.with_suffix('.comparison.json')


def model_digest(model):
    with Path(model).open('rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


def comparison_thresholds(model):
    path = comparison_calibration_path(model)
    if not path.is_file():
        raise ValueError(f'缺少当前权重的对比校准文件：{path}。请运行 python -m training.comparison --model "{model}" --calibrate-only')
    calibration = json.loads(path.read_text(encoding='utf-8'))
    if calibration.get('model_sha256') != model_digest(model):
        raise ValueError(f'对比阈值与当前权重不匹配：{path}。请重新校准。')
    return calibration['thresholds']


def run(folder,output,model=MODEL,choice="auto",compare=False,diagnose=False,supplement=0,fusion=False,automatic=False,
        *,candidate_alternatives=0,layout_width=0,ce_only=False,boundary_search=True):
    from backend.c_calibration import load_calibration
    torch.set_num_threads(2)
    d=device(choice); net,ck=load(model,d)
    opts=settings(ck)
    opts.c_calibration=load_calibration(model)
    opts.boundary_search=boundary_search and compare and fusion and not supplement
    opts.automatic=automatic and not compare
    opts.diagnose=diagnose
    opts.audit=diagnose
    opts.supplement=supplement
    opts.candidate_alternatives=candidate_alternatives
    opts.policy['layout_width']=layout_width
    if compare:
        opts.methods=METHODS+(('fusion',) if fusion else ())
        opts.thresholds=comparison_thresholds(model)
        if ce_only:
            opts.methods=('soft','fusion')
        if supplement:opts.methods=('soft',)
    reconstruct(folder,output,opts,net,d,ck)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["run","evaluate"])
    p.add_argument("--folder",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="cpu")
    p.add_argument("--compare",action="store_true")
    p.add_argument("--candidate-alternatives",type=int,choices=range(5),default=0)
    p.add_argument("--layout-width",type=int,choices=(0,2,3),default=0)
    a=p.parse_args()
    if a.stage=="run":
        if a.folder is None:p.error("run requires --folder")
        run(a.folder,a.output,a.model,a.device,compare=a.compare,
            candidate_alternatives=a.candidate_alternatives,layout_width=a.layout_width)
    else:
        if a.root is None:p.error("evaluate requires --root")
        from training.dataset import packed
        torch.set_num_threads(2)
        d=device(a.device); net,ck=load(a.model,d)
        opts=settings(ck,pixel=True); opts.root=a.root; opts.output=a.output
        for folder in sorted((a.root/"inputs/test").iterdir()):
            reconstruct(folder,a.output/folder.name,opts,net,d,ck,packed(a.root,"test",folder.name))
        evaluate(opts)

if __name__=="__main__":
    main()
