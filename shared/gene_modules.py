"""Estimate type-balanced molecular change modules from observed frames."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

COMMON = dict(
    seed=42,
    bootstrap=100,
    min_cells=100,
    min_blocks=8,
    min_valid_features=4,
    pattern_modules=32,
    amplitude_weight=0.1,
)


def pattern_features(changes, reliability, feature_types):
    balance = np.array([1 / sum(np.array(feature_types) == c) for c in feature_types])
    weights = reliability * balance[None, :]
    pattern = changes * np.sqrt(weights)
    norm = np.linalg.norm(pattern, axis=1)
    raw_rms = np.sqrt((changes * changes * balance).sum(1) / balance.sum())
    return pattern / np.maximum(norm[:, None], 1e-12), raw_rms, norm


def cluster(genes, changes, variance, feature_types, config):
    positive = variance[variance > 0]
    if not len(positive):
        raise ValueError("No positive bootstrap variance in observed changes")
    tau = float(np.median(positive))
    reliability = tau / (tau + variance)
    embedding, rms, norm = pattern_features(changes, reliability, feature_types)
    valid = (reliability >= 0.5).sum(1) >= config["min_valid_features"]
    stable = (rms < 1e-8) | (norm < 1e-8)
    eligible = valid & ~stable
    if eligible.sum() <= config["pattern_modules"]:
        raise ValueError("Insufficient supported changing genes for 32 pattern clusters")
    amplitude = np.log1p(rms / np.maximum(np.median(rms[eligible]), 1e-12))
    features = np.column_stack([embedding, config["amplitude_weight"] * amplitude])
    assignment = np.full(len(genes), -1, dtype=np.int64)
    assignment[eligible] = KMeans(
        n_clusters=config["pattern_modules"],
        n_init=20,
        random_state=config["seed"],
        algorithm="lloyd",
    ).fit_predict(features[eligible])
    next_id = config["pattern_modules"]
    for special in [stable, ~valid & ~stable]:
        if special.any():
            assignment[special] = next_id
            next_id += 1
    if (assignment < 0).any():
        raise ValueError("A gene was left unassigned")
    return dict(
        assignment=assignment,
        changes=changes,
        variance=variance,
        reliability=reliability,
        embedding=features,
    )


def build(genes, types, frames, task):
    """Return assignment and change statistics for frames ordered by observation axis."""
    if task not in ("spatial", "temporal"):
        raise ValueError("Expected a spatial or temporal task")
    with threadpool_limits(limits=1):
        return _build(genes, types, sorted(frames, key=lambda f: f["axis"]), task)


def _build(genes, types, frames, task):
    config = dict(COMMON)
    config["axis_scale"] = 0.345 if task == "spatial" else 1.0
    rng = np.random.default_rng(config["seed"])
    means, bootstraps = {}, {}
    for frame in frames:
        section, positions, labels = frame["id"], frame["xy"], frame["labels"]
        block_size = 200 if task == "spatial" else 224
        xy = (
            np.floor(positions * 0.345 / block_size).astype(np.int64)
            if task == "spatial"
            else np.floor(positions / block_size).astype(np.int64)
        )
        keys = np.column_stack([labels, xy])
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        sums = np.zeros((len(unique), len(genes)), np.float64)
        counts = np.bincount(inverse, minlength=len(unique)).astype(float)
        for start in range(0, len(positions), 2048):
            np.add.at(
                sums,
                inverse[start : start + 2048],
                frame["expression"][start : start + 2048].toarray(),
            )
        for c in range(len(types)):
            ix = np.flatnonzero(unique[:, 0] == c)
            n = counts[ix].sum()
            valid = n >= config["min_cells"] and len(ix) >= config["min_blocks"]

            if valid:
                draws = rng.multinomial(
                    len(ix), np.full(len(ix), 1 / len(ix)), size=config["bootstrap"]
                )
                means[section, c] = sums[ix].sum(0) / n
                bootstraps[section, c] = (draws @ sums[ix]) / np.maximum(draws @ counts[ix], 1)[
                    :, None
                ]

    columns, variances, feature_types = [], [], []
    for c in range(len(types)):
        for left, right in zip(frames[:-1], frames[1:]):
            a, b = left["id"], right["id"]
            if (a, c) not in means or (b, c) not in means:
                continue
            delta = (right["axis"] - left["axis"]) * config["axis_scale"]
            if not delta > 0:
                raise ValueError("Observation axis values must be strictly increasing")
            columns.append((means[b, c] - means[a, c]) / delta)
            variances.append(((bootstraps[b, c] - bootstraps[a, c]) / delta).var(0, ddof=1))
            feature_types.append(c)
    if len(columns) < 8:
        raise ValueError("Insufficient supported type/interval change features")
    changes, variance = np.stack(columns, 1), np.stack(variances, 1)
    return cluster(genes, changes, variance, feature_types, config)
