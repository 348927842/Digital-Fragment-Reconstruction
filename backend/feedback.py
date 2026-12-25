"""Bounded search over competing seam poses. No access to experiment metadata."""

from time import perf_counter
import numpy as np
from backend.assembly import evidence, soft_merge
from backend.reconstruction import raster, residual
from backend.vision import features, load_model, views


def encoder():
    from backend.devices import enabled

    gpu = enabled("clip")
    try:
        session = load_model("clip", gpu)[0]
        gpu = gpu and "CUDAExecutionProvider" in session.get_providers()
    except Exception:
        if not gpu:
            raise
        gpu = False
        session = load_model("clip", False)[0]

    def encode(images):
        nonlocal session
        frames = [next(views(img)) for img in images]
        try:
            return features(session, frames)
        except Exception:
            if encode.device == "CPU":
                raise
            session = load_model("clip", False)[0]
            encode.device = "CPU"
            return features(session, frames)

    encode.device = "GPU" if gpu else "CPU"
    return encode


def refine(groups, tiles, cands, scores, threshold, policy, retry, params, encode=None):
    start = perf_counter()
    mode = params.get("mode", "D1")
    if mode == "legacy":
        params = {"budget": 3, **params}
    try:
        if mode in ("D1", "legacy"):
            encode = encode or encoder()
    except Exception:
        return groups, dict(status="fallback", seconds=perf_counter() - start)
    competitors = {}
    q, margin = evidence(cands, scores, competitors)
    valid = np.flatnonzero(scores >= threshold)
    cache = {}

    def objective(states):
        owner = {i: g for g in states for i in g}
        used = {}
        for k in valid:
            c = cands[k]
            i, j = c["i"], c["j"]
            g = owner.get(i, {})
            if j in g and residual(g[i] @ c["T"], g[j], tiles[j]) < 7:
                used.setdefault((i, j), k)
                if scores[k] > scores[used[i, j]]:
                    used[i, j] = k
        edges = list(used.values())
        images = {}
        for k in edges:
            c = cands[k]
            i, j = c["i"], c["j"]
            images[i] = tiles[i]
            images[j] = tiles[j]
            images["pair", k] = raster({i: np.eye(3), j: c["T"]}, tiles)[0]
        keys = [key for key in images if key not in cache] if encode else []
        for n in range(0, len(keys), 16):
            batch = keys[n : n + 16]
            cache.update(zip(batch, encode([images[key] for key in batch])))
        local = []
        for k in edges:
            c = cands[k]
            semantic = 0.0
            if encode:
                context = cache["pair", k]
                semantic = (2 + context @ cache[c["i"]] + context @ cache[c["j"]]) / 4
            elif mode == "D2":
                # Aligned seam strips: compare color and along-edge gradient patterns.
                patch = c["patch"].astype(float) / 255
                left, right = patch[7:4:-1], patch[8:11]
                semantic = float(
                    np.exp(
                        -3 * np.abs(left - right).mean()
                        - 5
                        * np.abs(np.diff(left, axis=1) - np.diff(right, axis=1)).mean()
                    )
                )
            local.append(
                (
                    1 / (1 + max(0, c["shape"])),
                    1 / (1 + np.exp(-np.clip(scores[k], -30, 30))),
                    1 / (1 + c["pixel"] / 32),
                    semantic,
                )
            )
        weights = np.array([1, 2, 1, 0 if mode == "D0" else params.get("semantic", 1)])
        quality = (
            float(np.average(np.mean(local, axis=0), weights=weights)) if local else 0
        )
        support = min(1, len(edges) / max(1, len(tiles) - 1))
        # A mean over remaining seams rewards shedding difficult pieces.
        # Scale structural support by membership in potentially exportable components.
        if mode != "legacy" and params.get("coverageGuard", True):
            support *= sum(len(g) for g in states if len(g) >= 3) / len(tiles)
        overlap = sum(raster(g, tiles)[1] for g in states if len(g) > 1) / sum(
            np.count_nonzero(t[:, :, 3]) for t in tiles
        )
        global_weight = params.get("global", 0.3)
        penalty = params.get("overlap", 2) * min(1, overlap)
        components = dict(
            zip(
                ["geometry", "cnn", "pixel", "semantic"],
                map(float, np.mean(local, axis=0) if local else [0] * 4),
            )
        )
        components.update(
            support=support,
            penalty=penalty,
            total=(1 - global_weight) * quality + global_weight * support - penalty,
        )
        return components, edges

    def poses(states):
        return [{str(i): M.tolist() for i, M in g.items()} for g in states]

    def signature(states):
        return tuple(
            sorted(
                tuple(
                    (
                        int(i),
                        tuple(
                            np.round((np.linalg.inv(g[min(g)]) @ g[i])[:2].flatten(), 2)
                        ),
                    )
                    for i in sorted(g)
                )
                for g in states
            )
        )

    def moves(edges, parent):
        owners = {i for k in edges for i in (cands[k]["i"], cands[k]["j"])}
        weak = sorted(edges, key=lambda k: margin[k])[: params.get("top", 3)]
        for k in weak:
            alt = [
                h
                for h in competitors[k]
                if scores[h] >= threshold and abs(q[h] - q[k]) <= 1.5
            ]
            if alt:
                yield "split", k, alt, [k]
        if mode == "legacy":
            return
        # For a genuine two-way exchange require retrieved poses for both new
        # neighbors. The solver must independently validate both bridges.
        for k in weak:
            i, j = cands[k]["i"], cands[k]["j"]
            for h in competitors[k]:
                if scores[h] < threshold or abs(q[h] - q[k]) > 2:
                    continue
                pair = {cands[h]["i"], cands[h]["j"]}
                if len(pair & {i, j}) != 1:
                    continue
                incoming = next(iter(pair - {i, j}))
                outgoing = next(iter({i, j} - pair))
                for t in edges:
                    old = {cands[t]["i"], cands[t]["j"]}
                    if incoming not in old or old & {i, j}:
                        continue
                    target = old - {incoming} | {outgoing}
                    options = [
                        b
                        for b in valid
                        if {cands[b]["i"], cands[b]["j"]} == target
                        and abs(q[b] - q[t]) <= 2
                    ]
                    if options:
                        yield "swap", k, [h, max(options, key=lambda b: q[b])], [k, t]
                        break
        # A move specifies which competing arcs are released. Never bypass soft_merge vetoes.
        for k in weak:
            i, j = cands[k]["i"], cands[k]["j"]
            for h in competitors[k]:
                if scores[h] < threshold or abs(q[h] - q[k]) > 2:
                    continue
                pair = {cands[h]["i"], cands[h]["j"]}
                kind = (
                    "pose"
                    if pair == {i, j}
                    else "insert" if pair - owners else "replace"
                )
                blocked = [
                    t
                    for t in edges
                    if t != h and pair.intersection((cands[t]["i"], cands[t]["j"]))
                ]
                yield kind, k, [h], blocked
        for k in weak:
            j = min(
                (cands[k]["i"], cands[k]["j"]),
                key=lambda i: sum(i in (cands[t]["i"], cands[t]["j"]) for t in edges),
            )
            yield "remove", k, [], [
                t for t, c in enumerate(cands) if j in (c["i"], c["j"])
            ]

    original = groups
    try:
        initial, edges = objective(groups)
        best = initial
        seen = {signature(groups)}
        logs = []
        budget = False
        beam = [(groups, initial, edges, set())]
        for iteration in range(params.get("iterations", 2)):
            proposals = []
            for parent, base, edges, prior in beam:
                for kind, k, alt, blocked in moves(edges, parent):
                    if len(logs) >= params.get("maxCandidates", 10):
                        break
                    if perf_counter() - start > params.get("budget", 6):
                        budget = True
                        break
                    tick = perf_counter()
                    trial = scores.copy()
                    bans = prior.union(blocked)
                    trial[list(bans)] = -np.inf
                    preferred = alt if kind not in ("split", "remove") else []
                    candidate = soft_merge(
                        tiles,
                        cands,
                        trial,
                        threshold,
                        policy,
                        [],
                        retry=retry,
                        preferred=preferred,
                    )
                    sig = signature(candidate)
                    duplicate = sig in seen
                    seen.add(sig)
                    if sig == signature(parent):
                        value, new_edges = base, edges
                    else:
                        value, new_edges = objective(candidate)
                    adopted = sorted(set(alt).intersection(new_edges))
                    # The solver may resolve an ambiguity using a third valid connection.
                    realized = sorted(set(new_edges) - set(edges))
                    alternate = bool(adopted) or (
                        mode != "legacy"
                        and params.get("coverageGuard", True)
                        and bool(realized)
                    )
                    reason = (
                        "duplicate"
                        if duplicate and mode != "legacy"
                        else (
                            "alternative_absent"
                            if alt and not alternate
                            else (
                                "gain_too_small"
                                if value["total"]
                                <= best["total"] + params.get("epsilon", 0.001)
                                else "lower_rank"
                            )
                        )
                    )
                    entry = dict(
                        realized=list(map(int, realized)),
                        iteration=iteration,
                        operation=kind,
                        original=int(k),
                        alternatives=list(map(int, alt)),
                        adopted=list(map(int, adopted)),
                        pairs=[
                            [int(cands[h]["i"]), int(cands[h]["j"])] for h in [k, *alt]
                        ],
                        initial=poses(parent),
                        layout=poses(candidate),
                        before=base,
                        after=value,
                        delta={name: value[name] - base[name] for name in base},
                        accepted=False,
                        reason=reason,
                        elapsed=perf_counter() - tick,
                        budget=perf_counter() - start > params.get("budget", 6),
                    )
                    logs.append(entry)
                    if reason == "lower_rank":
                        proposals.append((candidate, value, new_edges, bans, entry))
            if not proposals:
                break
            proposals.sort(key=lambda t: -t[1]["total"])
            groups, best, _, _, winner = proposals[0]
            winner.update(accepted=True, reason="accepted")
            beam = [t[:4] for t in proposals[: params.get("beam", 2)]]
        return groups, dict(
            status="ok",
            mode=mode,
            device=getattr(encode, "device", "CPU"),
            before=initial["total"],
            after=best["total"],
            initial=poses(original),
            trace=logs,
            attempts=len(logs),
            accepted=sum(t["accepted"] for t in logs),
            features=len(cache),
            budget=budget or any(t["budget"] for t in logs),
            seconds=perf_counter() - start,
        )
    except Exception as exc:
        return original, dict(
            status="fallback", error=type(exc).__name__, seconds=perf_counter() - start
        )
