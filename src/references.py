import random

import numpy as np
from scipy.spatial.distance import cdist


def _pairs(x, widths, k):
    scaled = x / np.maximum(x.std(0), 0.07)
    levels = np.unique(widths[widths >= 4])
    contrast, diversity = [], []
    for width, slots in zip(levels, np.array_split(np.arange(k), len(levels))):
        if not len(slots):
            continue
        indices = np.flatnonzero(widths == width)
        if len(indices) < len(slots):
            raise ValueError(f"Insufficient circuits at width {width}")
        indices = indices[np.argsort(x[indices, 1], kind="stable")]
        for j, group in enumerate(np.array_split(indices, (len(slots) + 1) // 2)):
            d = cdist(scaled[group], scaled[group])
            means = d.mean(1)
            centre = means.argmin()
            diversity.append(group[centre])
            if 2 * j + 1 == len(slots):
                contrast.append(group[centre])
                continue
            far = d[centre].copy()
            far[centre] = -1
            diversity.append(group[far.argmax()])
            score = (1 - x[group, 4]) * x[group, 5]
            if score.min() == score.max():
                contrast.extend(diversity[-2:])
            else:
                for extreme in (score.min(), score.max()):
                    contrast.append(group[np.where(score == extreme, means, np.inf).argmin()])
    return contrast, diversity


def _summary(y):
    ready = np.isfinite(y[:, :, 0])
    means = np.nansum(np.log1p(y), axis=0) / np.maximum(ready.sum(0)[:, None], 1)
    means[~ready.any(0)] = np.inf
    return np.column_stack((ready.mean(0), means))


def _coverage(width, rows):
    return max((round((width - 1) * x[9]) for x in rows if x[16] > 0), default=0)


def select(ids, features, outcomes, k, generate=None):
    """Use development outcomes for established mappers only, in the order of ids."""
    x = np.array([features[i] for i in ids], dtype=float)
    widths = np.rint(x[:, 0] * 10).astype(int)
    target = _summary(outcomes)
    pairs = _pairs(x, widths, k)
    chosen = min(pairs, key=lambda indices: np.abs(_summary(outcomes[indices]) - target).mean())
    refs = [ids[i] for i in chosen]
    for w in np.unique(widths[chosen]):
        cap = _coverage(w, x[widths == w])
        if cap == w - 1:
            continue
        slots = np.flatnonzero(widths[chosen] == w)
        if generate is None:
            raise ValueError(f"Provide a reference generator for width {w}")
        candidates, vectors = zip(*generate(int(w), len(slots)))
        if _coverage(w, vectors) > cap:
            for pos, cid in zip(slots, candidates, strict=True):
                refs[pos] = cid
    return refs


def _describe(circuit):
    n, ops = circuit["n"], circuit["ops"]
    end, load = [0] * n, [0] * n
    pairs, active = set(), set()
    cx = 0
    for gate, *qs in ops:
        depth = 1 + max(end[q] for q in qs)
        for q in qs:
            end[q] = depth
        if gate == "cx":
            active.add(depth)
            pairs.add(tuple(sorted(qs)))
            cx += 1
            for q in qs:
                load[q] += 1
    return max(end), [cx, len(pairs), max(load) / max(1, cx), cx / max(1, len(active)),
                      (len(ops) - cx) / max(1, cx)]


def _candidate(n, band, mode, i, depth):
    wires = list(range(n))
    random.shuffle(wires)
    fixed = [list(zip(wires[j::2], wires[j + 1::2])) for j in (0, 1)]
    p = (0.05, 0.25, 0.55, 0.85)[i % 4]
    density = (0.35, 0.60, 0.85, 1.0)[i // 4 % 4]
    end, last, ops = [0] * n, [None] * n, []

    def append(name, *qs):
        layer = 1 + max(end[q] for q in qs)
        ops.append([name, *qs])
        for q in qs:
            end[q], last[q] = layer, ops[-1]

    phase = 0
    while max(end) < depth:
        if mode == "hub":
            hub, leaf = wires[0], random.choice(wires[1:])
            rest = [q for q in wires if q not in (hub, leaf)]
            random.shuffle(rest)
            pairs = [(hub, leaf)] + [pair for pair in zip(rest[::2], rest[1::2]) if random.random() < 0.24]
        elif mode == "repeat":
            pairs = fixed[phase % 2].copy()
            random.shuffle(pairs)
        else:
            order = random.sample(wires, n)
            pairs = list(zip(order[::2], order[1::2]))
            random.shuffle(pairs)
        used = set()
        for j, (a, b) in enumerate(pairs):
            if j and random.random() > density:
                continue
            if random.random() < 0.5:
                a, b = b, a
            if last[a] is last[b] and last[a] == ["cx", a, b]:
                a, b = b, a
            append("cx", a, b)
            used.update((a, b))
        for q in wires:
            if end[q] < depth and random.random() < p * (0.45 if q in used else 1):
                gate = random.choice(("h", "x"))
                if last[q] == [gate, q]:
                    gate = "h" if gate == "x" else "x"
                append(gate, q)
        phase += 1
    for q in wires:
        if end[q] == 0:
            append(random.choice(("h", "x")), q)
    return {"id": f"ref_{mode}_{n}_d{band + 1}_{i + 1:02d}", "n": n, "ops": ops}


def generate(circuits, width, count):
    """Construct width-specific references from the development depth distribution."""
    rows = [_describe(c) for c in circuits if c["n"] == width]
    depths, values = map(np.asarray, zip(*rows))
    scale = values.std(0)
    scale[scale < 1e-9] = 1
    n = (count + 1) // 2
    cuts = np.quantile(depths, np.arange(1, n) / n, method="inverted_cdf")
    bands = np.searchsorted(cuts, depths)
    groups = [np.flatnonzero(bands == b) for b in range(n)]
    if any(len(g) == 0 for g in groups):
        groups = np.array_split(np.argsort(depths, kind="stable"), n)
    selected = []
    for b, group in enumerate(groups):
        ordered = sorted(depths[group])
        candidates = []
        for mode in ("repeat", "hub", "rotate"):
            for i in range(48):
                target = ordered[int((i * 19 % 48 + 0.5) / 48 * len(group))]
                candidates.append(_candidate(width, b, mode, i, target))
        v = np.array([_describe(c)[1] for c in candidates])
        d = np.sqrt(np.mean(((v[:, None] - values[group]) / scale) ** 2, axis=2))
        if count - 2 * b == 1:
            selected.append(candidates[d.mean(1).argmin()])
        else:
            a, b2 = np.triu_indices(len(d), 1)
            j = np.minimum(d[a], d[b2]).mean(1).argmin()
            selected.extend((candidates[a[j]], candidates[b2[j]]))
    return selected
