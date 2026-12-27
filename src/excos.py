from collections import Counter
from math import ceil, log1p

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from tabm import TabM
from torch.nn.functional import smooth_l1_loss, softplus


def logical_features(circuit):
    n = circuit["n"]
    last = [None] * n
    layers = [0] * n
    degrees, loads = np.zeros(n), np.zeros(n)
    pairs, parallel = Counter(), Counter()
    repeat = seen = cx = single = 0
    for gate, *sites in circuit["ops"]:
        layer = 1 + max(layers[q] for q in sites)
        for q in sites:
            layers[q] = layer
        if gate != "cx":
            single += 1
            continue
        cx += 1
        parallel[layer] += 1
        pairs[tuple(sorted(sites))] += 1
        a, b = sites
        for q, partner in ((a, b), (b, a)):
            seen += last[q] is not None
            repeat += last[q] == partner
            last[q] = partner
            loads[q] += 1
    for a, b in pairs:
        degrees[a] += 1
        degrees[b] += 1
    depth = max(layers)
    w, d, g = max(1, n - 1), max(1, depth), max(1, cx)
    vector = np.array([
        n / 10, log1p(depth), log1p(cx), len(pairs) / w, repeat / max(1, seen),
        max(loads) / g, 2 * cx / (n * d), log1p(single / g),
        min(degrees) / w, max(degrees) / w, np.std(degrees) / w,
        np.std(loads) / g, np.count_nonzero(degrees) / n,
        sum((v / g) ** 2 for v in pairs.values()), len(parallel) / d,
        max(parallel.values(), default=0) / max(1, n // 2),
        sum(v >= 2 for v in parallel.values()) / max(1, len(parallel)),
        np.std(layers) / d,
    ])
    return vector, depth, cx, single


def features(circuits, ids):
    return {i: logical_features(circuits[i])[0] for i in ids}


def hardware_features(device):
    n = device["n"]
    degree = np.zeros(n)
    for a, b in device["edges"]:
        degree[a] += 1
        degree[b] += 1
    errors = list(device["edge_error"].values()), device["oneq_error"], device["readout_error"]
    return np.array([
        n / 10, len(device["edges"]) / n, np.max(degree) / n, np.std(degree) / n,
        *(v for e in errors for v in (np.mean(e), np.std(e), min(e))),
    ])


def completed(run):
    return run["status"] == "ok" and run["wall_seconds"] <= 15


def loss_scale(view, width):
    _, _, cx, single = view
    return .04 + .009 * cx + .00035 * single + .015 * width


def _targets(circuits, runs, ids, mappers, views):
    y = np.full((len(ids), len(mappers), 2), np.nan)
    for row, i in enumerate(ids):
        depth = max(1, views[i][1])
        scale = loss_scale(views[i], circuits[i]["n"])
        for col, mapper in enumerate(mappers):
            run = runs[mapper, i]
            if completed(run):
                m = run["metrics"]
                y[row, col] = m["depth"] / depth, m["loss"] / scale
    return y


def outcomes(circuits, runs, ids, mappers):
    views = {i: logical_features(circuits[i]) for i in ids}
    return _targets(circuits, runs, ids, mappers, views)


def _profiles(circuits, device, runs, refs, mappers, views):
    values = np.zeros((len(mappers), len(refs), 9))
    ready = np.zeros(values.shape[:2], bool)
    seconds = np.empty(ready.shape)
    for a, mapper in enumerate(mappers):
        for j, i in enumerate(refs):
            run = runs[mapper, i]
            seconds[a, j] = min(15., run["wall_seconds"])
            if not completed(run):
                continue
            ready[a, j] = True
            _, depth, cx, single = views[i]
            width = circuits[i]["n"]
            m = run["metrics"]
            cz, loss = m["cx_equivalent"], m["native_loss"]
            if "native_coupler_counts" in m:
                counts = m["native_coupler_counts"]
                busiest, used = max(counts.values(), default=0), len(counts)
            else:
                busiest, used = m["busiest"], m["used"]
            values[a, j] = (
                m["depth"] / max(1, depth), m["loss"] / loss_scale(views[i], width),
                cz / max(1, cx), cz / max(1, m["depth"]), loss["coupler"] / max(1, cx),
                loss["single"] / max(1, 2 * cx + single), loss["readout"] / width,
                busiest / max(1, cz), used / len(device["edges"]),
            )
    if not ready.any(axis=1).all():
        raise ValueError("Every mapper needs at least one completed reference.")
    return values, ready, np.log1p(seconds)


def _inputs(circuits, device, runs, ids, refs, mappers, views, beta, batched):
    values, ready, elapsed = _profiles(circuits, device, runs, refs, mappers, views)
    x = np.array([views[i][0] for i in ids])
    ref = np.array([views[i][0] for i in refs])
    scale = np.maximum(ref.std(0), .07)
    distance = np.sqrt(np.mean(((x[:, None] - ref[None]) / scale) ** 2, axis=2))
    weights = np.exp(-beta * (distance - distance.min(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    valid = weights[:, None, :] * ready[None, :, :]
    support = valid.sum(-1)
    average = values.sum(1) / ready.sum(1)[:, None]
    estimate = np.einsum("nar,ark->nak", valid, values) / np.maximum(support[:, :, None], 1e-16)

    def moments(t):
        if batched:
            return weights @ t.T
        return np.stack([t @ row for row in weights])

    mean = moments(elapsed)
    spread = np.sqrt(np.maximum(moments(elapsed ** 2) - mean ** 2, 0))

    def expand(a):
        return np.broadcast_to(a, (*support.shape, a.shape[-1]))

    shared = np.concatenate([expand(x[:, None]), expand(hardware_features(device))], axis=2)
    quality = np.concatenate([shared, expand(average), support[..., None], estimate], axis=2)
    clock = np.concatenate([
        shared, support[..., None], expand(ready.mean(1)[:, None]),
        mean[..., None], spread[..., None], expand(elapsed.mean(1)[:, None]),
    ], axis=2)
    return clock, quality


def _standardize(x, center, scale):
    return torch.from_numpy(np.clip((x - center) / scale, -10, 10).astype(np.float32))


def _fit_quality(x, targets, column, ranking):
    available = np.isfinite(targets)
    values = np.log1p(x[:, :, column])
    label = np.log1p(np.nan_to_num(targets))
    residual = label - values
    center = x[available].mean(0)
    scale = np.maximum(x[available].std(0), .02)
    mean = residual[available].mean()
    deviation = max(.02, float(residual[available].std()))
    temperature = max(.02, float(np.median(np.abs(residual[available]))))
    tx = _standardize(x, center, scale)
    ty = torch.from_numpy(((residual - mean) / deviation).astype(np.float32))
    prior = torch.from_numpy(values.astype(np.float32))
    truth = torch.from_numpy(label.astype(np.float32))
    mask = torch.from_numpy(available)
    net = TabM.make(n_num_features=x.shape[2], d_out=1, arch_type="tabm",
                    k=8, n_blocks=2, d_block=64, dropout=.1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0004)
    for _ in range(35):
        for rows in np.array_split(np.random.permutation(len(x)), max(1, len(x) // 48)):
            valid = mask[rows]
            if not valid.any():
                continue
            pred = net(tx[rows].flatten(0, 1)).squeeze(-1).reshape(*valid.shape, -1)
            loss = smooth_l1_loss(pred[valid], ty[rows][valid].unsqueeze(-1).expand_as(pred[valid]))
            delta = truth[rows][:, :, None] - truth[rows][:, None, :]
            pairs = valid[:, :, None] & valid[:, None, :] & (delta.abs() > 1e-6)
            if pairs.any():
                scores = prior[rows] + mean + deviation * pred.mean(-1)
                diff = scores[:, :, None] - scores[:, None, :]
                rank = softplus(-diff[pairs] * torch.sign(delta[pairs]) / temperature).mean()
                loss = loss + ranking * rank
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return net.eval(), column, center, scale, float(mean), deviation


def fit(circuits, device, runs, train, refs, mappers, *, beta=2., ranking=.18, batched=True):
    if set(train).intersection(refs):
        raise ValueError("Training and reference circuits must be disjoint.")
    views = {i: logical_features(circuits[i]) for i in (*train, *refs)}
    labels = _targets(circuits, runs, train, mappers, views)
    x, q = _inputs(circuits, device, runs, train, refs, mappers, views, beta, batched)
    ok = np.isfinite(labels[:, :, 0]).ravel()
    clock = None
    if not ok.all():
        clock = HistGradientBoostingClassifier(
            max_iter=115, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=3.,
        ).fit(x.reshape(len(ok), -1), ok)
    heads = [_fit_quality(q, labels[:, :, j], q.shape[-1] - 9 + j, ranking)
             for j in range(2)]
    return clock, heads


@torch.inference_mode()
def predict(model, circuits, device, runs, test, refs, mappers, beta=2., batched=True):
    clock, heads = model
    views = {i: logical_features(circuits[i]) for i in (*test, *refs)}
    x, q = _inputs(circuits, device, runs, test, refs, mappers, views, beta, batched)
    p = np.ones(x.shape[:2])
    if clock is not None:
        p = clock.predict_proba(x.reshape(p.size, -1))[:, 1].reshape(p.shape)
    scores = []
    for net, column, center, scale, mean, deviation in heads:
        tx = _standardize(q, center, scale).flatten(0, 1)
        chunks = ceil(len(tx) / 256) if batched else len(test)
        pred = torch.cat([net(t).squeeze(-1).mean(1) for t in tx.tensor_split(chunks)])
        log_score = np.log1p(q[:, :, column]) + mean + deviation * pred.numpy().reshape(p.shape)
        scores.append(np.maximum(0, np.expm1(log_score)))
    return p, np.stack(scores, axis=2), q[:, :, -9:-7]


def choose(prediction, threshold=.8, correction=True):
    p, scores, weighted = prediction
    eligible = p >= threshold
    empty = ~eligible.any(1)
    eligible[empty] = p[empty] == p[empty].max(1, keepdims=True)
    return np.where(eligible[:, :, None], scores if correction else weighted, np.inf).argmin(1)
