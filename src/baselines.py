from collections import Counter
from copy import deepcopy

import numpy as np
import torch
from torch import nn


QSW_GATES = (
    "u3", "u2", "u1", "cx", "u", "p", "x", "h", "t", "tdg", "rx", "ry",
    "rz", "cz", "swap", "ccx", "cswap", "cry", "cu1", "cp", "cu3", "cu", "rzz", "rccx",
)


def qsw_features(case):
    width = case["n"]
    last_depth = [0] * width
    critical_two = [0] * width
    counts = Counter()
    interactions = set()
    active_positions = 0
    two_qubit_gates = 0
    for gate, *wires in case["ops"]:
        name = gate.partition(":")[0]
        if name == "barrier":
            continue
        counts[name] += 1
        is_two_qubit = len(wires) == 2
        if is_two_qubit:
            interactions.add(tuple(sorted(wires)))
            two_qubit_gates += 1
        active_positions += len(wires)
        previous = max(sorted(wires), key=last_depth.__getitem__)
        level = last_depth[previous] + 1
        path_two = critical_two[previous] + is_two_qubit
        for q in wires:
            last_depth[q] = level
            critical_two[q] = path_two

    last_qubit = max(range(width), key=last_depth.__getitem__)
    depth = last_depth[last_qubit]
    gate_count = counts.total()
    communication = 2 * len(interactions) / max(1, width * (width - 1))
    critical_depth = critical_two[last_qubit] / max(1, two_qubit_gates)
    entanglement_ratio = two_qubit_gates / max(1, gate_count)
    parallelism = max(0., gate_count / max(1, depth) - 1) / max(1, width - 1)
    liveness = active_positions / max(1, width * depth)
    return np.asarray([*(counts[name] for name in QSW_GATES), width, depth, communication,
                       critical_depth, entanglement_ratio, parallelism, liveness], dtype=float)


def champion_mask(values):
    observed = np.isfinite(values)
    best = np.min(np.where(observed, values, np.inf), axis=1, keepdims=True)
    best_safe = np.where(np.isfinite(best), best, 0.)
    differences = np.abs(values - best_safe)
    tolerance = np.maximum(1e-14, 1e-10 * np.maximum(np.abs(values), np.abs(best_safe)))
    return observed & (differences <= tolerance)


class QSWSelector:
    def __init__(self, model, candidates):
        self.model = model
        self.candidates = candidates

    def predict(self, x):
        x = np.atleast_2d(x)
        utility = np.full((len(x), self.candidates), -np.inf)
        utility[:, self.model.classes_] = self.model.predict_proba(x)
        return utility


def fit_qsw(x, values):
    from sklearn.ensemble import RandomForestClassifier

    winners = champion_mask(values)
    rows, labels = np.nonzero(winners)
    weights = 1. / winners.sum(axis=1)[rows]
    model = RandomForestClassifier(n_estimators=100, max_depth=26, min_samples_leaf=2,
                                   min_samples_split=2, n_jobs=1)
    model.fit(x[rows], labels, sample_weight=weights)
    return QSWSelector(model, values.shape[1])


def twig_features(case):
    width = case["n"]
    levels = [0] * width
    interactions = []
    for _, *qubits in case["ops"]:
        if not qubits:
            continue
        level = 1 + max(levels[q] for q in qubits)
        for q in qubits:
            levels[q] = level
        if len(qubits) == 2:
            interactions.append((level, *qubits))

    weights = {
        level: weight
        for weight, level in enumerate(sorted({row[0] for row in interactions}, reverse=True), 1)
    }
    adjacency = np.zeros((width, width))
    for level, first, second in interactions:
        adjacency[first, second] += weights[level]
        adjacency[second, first] += weights[level]

    degrees = adjacency.sum(axis=1)
    if not interactions:
        return np.zeros(5)
    maximum_degree = degrees.max()

    distances = np.where(adjacency > 0, adjacency, np.inf)
    np.fill_diagonal(distances, 0)
    for pivot in range(width):
        distances = np.minimum(distances, distances[:, [pivot]] + distances[[pivot], :])
    reachable = distances[(distances > 0) & np.isfinite(distances)]
    average_path = reachable.mean() if reachable.size else 0.0

    root_weights = np.cbrt(adjacency)
    triangle_strength = np.diag(root_weights @ root_weights @ root_weights)
    edge_degree = (adjacency > 0).sum(axis=1)
    normalizer = edge_degree * (edge_degree - 1) * maximum_degree
    clustering = np.divide(
        triangle_strength, normalizer, out=np.zeros(width), where=normalizer > 0
    )
    return np.array([average_path, maximum_degree, degrees.min(), clustering.mean(), adjacency.std()])


def features(case):
    return np.concatenate((qsw_features(case), twig_features(case)))


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class AttentionResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Sequential(*(ResidualBlock(width) for _ in range(3)))
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(3)
        )

    def forward(self, x):
        mask = torch.sigmoid(self.branches[0](x) * self.branches[1](x) * self.branches[2](x))
        return self.trunk(x) * (1 + mask)


class DranNet(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        width = 256
        layers = [nn.Linear(n_features, width), nn.ReLU(), nn.Dropout(0.01)]
        for _ in range(3):
            layers.extend((ResidualBlock(width), AttentionResidualBlock(width)))
        layers.extend((ResidualBlock(width), nn.Dropout(0.01), nn.Linear(width, n_classes)))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DranSelector:
    def __init__(self, network, center, scale, trained_classes):
        self.network = network.eval()
        self.center = center
        self.scale = scale
        self.trained_classes = trained_classes

    @torch.inference_mode()
    def predict(self, x):
        normalized = (np.asarray(x, dtype=np.float32) - self.center) / self.scale
        logits = self.network(torch.from_numpy(normalized))
        logits[:, ~self.trained_classes] = -torch.inf
        return logits.softmax(dim=1).numpy()


def fit(x, values, *, unknown=None):
    values = np.asarray(values, dtype=float)
    observed = np.isfinite(values)
    missing = np.zeros_like(observed) if unknown is None else np.asarray(unknown, dtype=bool)
    if missing.shape != values.shape or (missing & observed).any():
        raise ValueError("Unknown flags must match the candidate matrix and apply to missing scores")
    usable = observed.any(axis=1)
    x = np.asarray(x, dtype=np.float32)[usable]
    available = np.where(observed[usable], values[usable], np.inf)
    if not len(available):
        raise ValueError("DRAN-Net needs at least one training circuit with a completed compiler")
    winners = np.isclose(available, available.min(axis=1, keepdims=True), rtol=0, atol=1e-12)
    targets = torch.from_numpy((winners / winners.sum(axis=1, keepdims=True)).astype(np.float32))
    missing = torch.from_numpy(missing[usable])
    order = np.random.permutation(len(x))
    validation_count = max(1, len(x) // 8) if len(x) >= 48 else 0
    validation, training = order[:validation_count], order[validation_count:]
    for candidate_idx in np.flatnonzero(winners.any(axis=0) & ~winners[training].any(axis=0)):
        representative = np.flatnonzero(winners[validation, candidate_idx])
        if len(representative):
            training = np.append(training, validation[representative[0]])
            validation = np.delete(validation, representative[0])
    center = x[training].mean(axis=0)
    scale = x[training].std(axis=0)
    scale[scale < 1e-6] = 1.0
    inputs = torch.from_numpy((x - center) / scale)

    net = DranNet(x.shape[1], values.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    weights = [parameter for parameter in net.parameters() if parameter.ndim == 2]

    def cross_entropy(indices):
        logits = net(inputs[indices]).masked_fill(missing[indices], torch.finfo(torch.float32).min)
        return nn.functional.cross_entropy(logits, targets[indices])

    best_validation = float("inf")
    best_state = None
    patience = 8
    for _ in range(60):
        net.train()
        ordered = np.random.permutation(training)
        for start in range(0, len(ordered), 128):
            batch = ordered[start : start + 128]
            optimizer.zero_grad(set_to_none=True)
            flat_weights = torch.cat([parameter.flatten() for parameter in weights])
            regularization = 0.00005 * (flat_weights.abs().sum() + flat_weights.square().sum())
            (cross_entropy(batch) + regularization).backward()
            optimizer.step()
        if len(validation):
            net.eval()
            with torch.no_grad():
                validation_loss = cross_entropy(validation).item()
            if validation_loss < best_validation - 1e-4:
                best_validation = validation_loss
                best_state = deepcopy(net.state_dict())
                patience = 8
            else:
                patience -= 1
                if patience == 0:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return DranSelector(net, center, scale, winners[training].any(axis=0))


def predict(circuits, runs, train, test, mappers, *, limited=None):
    ids = list(train) + (list(limited) if limited is not None else [])
    unknown = np.zeros((len(ids), len(mappers)), dtype=bool)
    if limited is not None:
        unknown[:len(train), -1] = True
    values = np.full((*unknown.shape, 2), np.nan)
    for i, cid in enumerate(ids):
        for j, mapper in enumerate(mappers):
            if unknown[i, j]:
                continue
            run = runs[mapper, cid]
            if run["status"] == "ok" and run["wall_seconds"] <= 15:
                metrics = run["metrics"]
                values[i, j] = metrics["depth"], metrics["loss"]
    x = np.stack([features(circuits[i]) for i in ids])
    z = np.stack([features(circuits[i]) for i in test])
    results = {}
    for name, trainer, width, options in (
        ("Quetschlich", fit_qsw, 31, {}),
        ("He", fit, 36, {"unknown": unknown}),
    ):
        columns = []
        for y in values.transpose(2, 0, 1):
            model = trainer(x[:, :width], y, **options)
            columns.append([model.predict(row[None, :width])[0].argmax() for row in z])
        results[name] = np.column_stack(columns)
    return results
