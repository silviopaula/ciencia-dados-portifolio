"""Somente dados observáveis. Contrastes lineares entre células independentes."""

from functools import lru_cache
import numpy as np
from scipy.stats import t

OBS = {"y", "pre", "arm", "exposure", "frequency", "cost", "revenue", "gmv", "margin"}


@lru_cache(None)
def critical(alpha, df):
    return t.ppf(1 - alpha / 2, df)


def estimate(data, weights, alpha, paired=False):
    if set(data) != OBS:
        raise ValueError("Schema observado inválido")
    arm = data["arm"]
    groups = [arm == i for i in range(len(weights))]
    sizes = np.array([g.sum() for g in groups])
    methods = ["post", "did", "cuped"]
    if min(sizes) < 2 or (paired and len(set(sizes)) > 1):
        return [dict(estimator=m, status="insufficient_units") for m in methods]
    y, pre = data["y"], data["pre"]
    centered = pre - pre.mean()
    beta = (centered * y).sum() / max(1e-15, (centered**2).sum())
    w = np.array(weights)
    ref = np.maximum(-w, 0)
    # Para DiD o nível de referência é pós tratado menos o contraste.
    positive = np.maximum(w, 0)
    rows = []
    for name, b in zip(methods, [0, 1, beta]):
        adj = y - b * pre
        parts = []
        for i, g in enumerate(groups):
            effect = w[i] * adj[g]
            parts.append(np.array([effect, positive[i] * y[g] - effect]))
        if paired:
            parts = [sum(parts)]
        theta, base = sum(a.mean(1) for a in parts)
        cov = sum(np.cov(a) / a.shape[1] for a in parts)
        se = np.sqrt(cov[0, 0])
        k = critical(alpha, int(min(sizes) - 1))
        row = dict(
            estimator=name,
            effect=theta,
            se=se,
            lo=theta - k * se,
            hi=theta + k * se,
            status="ok" if se > 0 else "zero_variance",
            base=base,
            lift_status="undefined",
        )
        if ref.sum() == 1 and base > max(1e-8, k * np.sqrt(cov[1, 1])):
            grad = np.array([1, -theta / base]) * 100 / base
            half = k * np.sqrt(max(0, grad @ cov @ grad))
            lift = 100 * theta / base
            row.update(
                lift=lift, lift_lo=lift - half, lift_hi=lift + half, lift_status="ok"
            )
        rows.append(row)
    return rows
