"""Planner-free coverage audit and companion metrics.

Coverage ``rho`` compares the spread of a head's sampled futures with the
spread of the realized futures for the same past and action. It measures
breadth, not location: a head can reach ``rho`` near 1 with misplaced or
miscalibrated branches, so pair it with mode recall / TV or best-of-N, and use
it to rank heads within one latent space rather than as a threshold.
"""
import math

import torch


def sample_chunked(sample, n, chunk=None):
    """Concatenate ``sample(k)`` calls of at most ``chunk`` draws until ``n`` are drawn."""
    if not chunk or chunk >= n:
        return sample(n)
    parts, got = [], 0
    while got < n:
        k = min(chunk, n - got)
        parts.append(sample(k).detach())
        got += k
    return torch.cat(parts)


def coverage(samples, realized):
    """``rho``: std of sampled end positions over std of realized ones (1-D projections)."""
    return float(samples.std()) / float(realized.std())


def one_step_mse(samples, realized):
    """Expected squared error of one sampled prediction against one realized future.

    ``E_s E_r (s - r)^2 = Var_s + Var_r + (mean_s - mean_r)^2``; a deterministic
    conditional-mean predictor minimises it.
    """
    ms, vs = float(samples.mean()), float(samples.var())
    mr, vr = float(realized.mean()), float(realized.var())
    return vs + vr + (ms - mr) ** 2


def mode_tv_recall(end, centers):
    """TV between sampled branch proportions and the uniform law, and mode recall.

    ``end [M, d]`` are sampled end positions, ``centers [K, d]`` the true branch
    centres; each sample is assigned to its nearest centre.
    """
    K = len(centers)
    assign = ((end[:, None] - centers[None]) ** 2).sum(-1).argmin(-1)
    props = torch.bincount(assign, minlength=K).float() / len(end)
    return 0.5 * (props - 1.0 / K).abs().sum().item(), len(assign.unique()) / K


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** .5
    sy = sum((y - my) ** 2 for y in ys) ** .5
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1   # average rank for ties
        i = j + 1
    return r


def spearman(xs, ys):
    return pearson(_ranks(xs), _ranks(ys))


def wilson(k, n, z=1.96):
    """Wilson score interval of a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return max(0., c - h), min(1., c + h)
