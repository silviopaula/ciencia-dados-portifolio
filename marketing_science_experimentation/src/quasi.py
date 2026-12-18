"""Módulo exploratório. Implementações didáticas, sem dependência de pacotes R."""

import numpy as np
from scipy.optimize import minimize
from .dgp import rng
from .dynamic import result
from .oracle import response


def weights(x, y):
    k = x.shape[1]

    def objective(b):
        return np.mean((x @ b - y) ** 2) + 0.01 * (b @ b)

    fit = minimize(
        objective,
        np.ones(k) / k,
        bounds=[(0, 1)] * k,
        constraints={"type": "eq", "fun": lambda b: b.sum() - 1},
        method="SLSQP",
    )
    return fit.x if fit.success else np.full(k, np.nan)


def counterfactual(panel, h):
    # Last row is treated, after h. Discard the treated post before fitting.
    donors = panel[:-1] * 100
    pre = panel[-1, :h] * 100
    w = weights(donors[:, :h].T, pre)
    pred = w @ donors
    gap = pre - pred[:h]
    time = weights(donors[:, :h], donors[:, h:].mean(1))
    # Gaussian local level on the synthetic-control residual, fixed Q/R.
    level, var = 0.0, 1.0
    for val in gap:
        var += 0.05
        gain = var / (var + 1)
        level += gain * (val - level)
        var *= 1 - gain
    observed = np.vstack([donors, np.r_[pre, np.zeros(panel.shape[1] - h)]])
    filled = observed.copy()
    filled[-1, h:] = donors[:, h:].mean(0)
    for _ in range(40):
        u, s, v = np.linalg.svd(filled, full_matrices=False)
        new = ((u * np.maximum(0, s - 0.5)) @ v)[-1, h:]
        if np.max(abs(new - filled[-1, h:])) < 1e-5:
            break
        filled[-1, h:] = new
    return dict(
        synthetic=pred[h:].mean(),
        synthetic_did=pred[h:].mean() + gap @ time,
        local_level=pred[h:].mean() + level,
        matrix_completion=new.mean(),
        did_geo=donors[:, h:].mean() + pre.mean() - donors[:, :h].mean(),
    )


def geographic(w, sid, s, p, d, m):
    c = w["c"]
    g = c["geos"]
    h = c["pre"]
    groups = rng(c, w["r"], 91).permutation(g).reshape(-1, 5)
    geo = w["geo"]
    treated = np.isin(geo, groups[:, -1])
    shown = d & treated[:, None]
    q = response(w, s, p, shown)
    observed = np.column_stack([w["hist"], w["uniform"][:, h:] < q])
    panel = np.zeros((g, observed.shape[1]))
    np.add.at(panel, geo, observed)
    panel /= w["sizes"][:, None]
    values = {}
    for group in groups:
        predictions = counterfactual(panel[group], h)
        for name, mu in predictions.items():
            values.setdefault(name, []).append(panel[group[-1], h:].mean() - mu / 100)
    truth = (np.bincount(geo, weights=(q - p).mean(1)) / w["sizes"])[
        groups[:, -1]
    ].mean()
    return [
        result(
            w,
            sid,
            "synthetic_markets",
            "treated_geos",
            key,
            truth,
            np.array(v),
            shown,
            m,
        )
        for key, v in values.items()
    ]


def local_experiments(w, sid, s, p, d, m):
    c = w["c"]
    n, h = c["n"], c["pre"]
    # Single impression, outcome is the total over the window.
    first = d & (d.cumsum(1) == 1)
    propensity = np.where(w["activity"] > 0, 0.65, 0.35)
    z = rng(c, w["r"], 92).random(n) < propensity
    shown = first & z[:, None]
    q = response(w, s, p, shown)
    y = (w["uniform"][:, h:] < q).sum(1).astype(float)

    def ipw(v):
        return v * (z / propensity - (~z) / (1 - propensity))

    numerator, denominator = ipw(y), ipw(shown.any(1))
    stage = denominator.mean()
    tau = 0 if s.get("null") else c["tau"]
    itt = result(
        w,
        sid,
        "throttling",
        "admission",
        "ipw",
        tau * d.any(1).mean(),
        numerator,
        shown,
        m,
        first_stage=stage,
    )
    strong = stage > max(1e-8, 3.17 * denominator.std() / np.sqrt(n))
    if strong:
        ratio = numerator.mean() / stage
        scores = ratio + (numerator - ratio * denominator) / stage
    else:
        scores = np.full(n, np.nan)
    iv = result(
        w,
        sid,
        "throttling",
        "complier",
        "wald_ipw",
        tau,
        scores,
        shown,
        m,
        first_stage=stage,
    )
    if not strong:
        iv["status"] = "weak_instrument"
    for row in (itt, iv):
        row.update(
            population="eligible" if row is itt else "compliers",
            outcome="total_conversions",
        )
    # Independent continuous priority score; sharp assignment to campaign eligibility.
    x = rng(c, w["r"], 93).uniform(-1, 1, n)
    shown = first & (x[:, None] >= 0)
    q = response(w, s, p, shown)
    keep = abs(x) < 0.25
    y = (w["uniform"][:, h:] < q).sum(1)[keep]
    score = x[keep]
    z = score >= 0
    design = np.column_stack([np.ones(len(y)), z, score, z * score])
    inverse = np.linalg.pinv(design)
    beta = inverse @ y
    values = beta[1] + len(y) * inverse[1] * (y - design @ beta)
    rd = result(
        w,
        sid,
        "rd",
        "cutoff",
        "local_linear",
        tau * d.any(1).mean(),
        values,
        shown,
        m,
        density_gap=2 * z.mean() - 1,
        pre_balance=w["x"][keep][z].mean() - w["x"][keep][~z].mean(),
    )
    rd.update(population="cutoff", outcome="total_conversions", method="design_based")
    return [itt, iv, rd]
