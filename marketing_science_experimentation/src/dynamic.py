"""Experimentos em dois estágios e políticas temporais."""

import numpy as np
from .dgp import rng
from .oracle import response
from .estimators import critical


def result(w, sid, name, target, method, truth, values, d, m, **kw):
    n = len(values)
    valid = n >= 2 and np.isfinite(values).all()
    effect = np.mean(values) if valid else np.nan
    se = np.std(values, ddof=1) / np.sqrt(n) if valid else np.nan
    half = critical(w["c"]["alpha"], max(1, n - 1)) * se
    return dict(
        scenario_id=sid,
        replication_id=w["r"],
        design_id=name,
        estimand_id=target,
        population="equal_geo",
        outcome="daily_conversion",
        true_effect=truth,
        estimator=method,
        method="design_based",
        effect=effect,
        se=se,
        lo=effect - half,
        hi=effect + half,
        n=n,
        status="ok" if se > 0 else "insufficient_variation",
        cost=(d * m["price"]).sum(),
        impressions=d.sum(),
        **kw,
    )


def saturation(w, sid, s, p, d, m):
    c = w["c"]
    geo = w["geo"]
    a = rng(c, w["r"], 80)
    g = len(w["sizes"])
    rates = np.array([0, 0.2, 0.5, 0.8, 1])
    level = a.permutation(np.arange(g) % 5)
    # Fixed-size complete randomization within geo. Marginal probabilities k/n.
    z = np.zeros(len(geo), bool)
    counts = np.clip(np.rint(rates[:, None] * w["sizes"]), 1, w["sizes"] - 1)
    counts[0], counts[-1] = 0, w["sizes"]
    for j in range(g):
        ids = np.flatnonzero(geo == j)
        z[a.choice(ids, int(counts[level[j], j]), replace=False)] = True
    shown = d & z[:, None]
    q = response(w, s, p, shown)
    change = (w["uniform"][:, c["pre"] :] < q).mean(1) - w["hist"].mean(1)

    def cell(i, arm):
        idx = z == arm
        selected = level == i
        return (
            np.bincount(geo[idx], weights=change[idx], minlength=g)[selected]
            / np.bincount(geo[idx], minlength=g)[selected]
        )

    reach = np.bincount(geo, weights=d.sum(1)) / w["sizes"] / p.shape[1]
    tau = 0 if s.get("null") else c["tau"]
    spill = s.get("spill", 0)
    rows = []
    for i in range(1, 5):
        if i < 4:
            direct = ((tau - spill / (w["sizes"] - 1)) * reach).mean()
            indirect = (spill * counts[i] / (w["sizes"] - 1) * reach).mean()
            rows.append(
                result(
                    w,
                    sid,
                    "saturation",
                    f"direct_{rates[i]}",
                    "within_geo",
                    direct,
                    cell(i, 1) - cell(i, 0),
                    shown,
                    m,
                )
            )
            reference = cell(i, 0)
        else:
            indirect = ((tau + spill) * reach).mean()
            reference = cell(i, 1)
        # Disjoint pairs of regions across balanced saturation cells.
        base = cell(0, 0)
        if len(base) != len(reference):
            raise ValueError("Saturação exige geos em múltiplos de cinco")
        rows.append(
            result(
                w,
                sid,
                "saturation",
                f"indirect_{rates[i]}" if i < 4 else "total",
                "between_geo",
                indirect,
                reference - base,
                shown,
                m,
            )
        )
    return rows


def switchback_schedule(w):
    c = w["c"]
    t = c["days"]
    a = rng(c, w["r"], 81)
    g = len(w["sizes"])
    if t % 14:
        # Full pairs of weeks only.
        t -= t % 14
    if not t:
        raise ValueError("Switchback exige ao menos duas semanas")
    z = a.integers(2, size=(g, t // 14, 7))
    return np.concatenate([z, 1 - z], axis=2).reshape(g, t)


def switchback(w, sid, s, p, d, m):
    c = w["c"]
    z = switchback_schedule(w)
    g, t = z.shape
    shown = np.zeros_like(d)
    shown[:, :t] = d[:, :t] & z[w["geo"]].astype(bool)
    q = response(w, s, p, shown)
    y = (w["uniform"][:, c["pre"] : c["pre"] + t] < q[:, :t]).astype(float)
    panel = np.zeros((g, t))
    np.add.at(panel, w["geo"], y)
    panel /= w["sizes"][:, None]
    truth = (np.bincount(w["geo"], weights=d[:, :t].mean(1)) / w["sizes"]).mean() * (
        0 if s.get("null") else c["tau"]
    )

    def demean(x):
        return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()

    rows = []
    for method in ["contemporary", "lag_adjusted"]:
        x = demean(z)
        if method == "lag_adjusted":
            lag = np.zeros_like(x)
            for j in range(1, t):
                lag[:, j] = z[:, j - 1] + s.get("decay", 0) * lag[:, j - 1]
            lag = demean(lag)
            x -= lag * (lag * x).sum() / max(1e-12, (lag**2).sum())
        denom = (x * x).sum()
        if denom < 1e-10:
            values = np.full(g, np.nan)
        else:
            residual = demean(panel)
            beta = (x * residual).sum() / denom
            residual -= beta * demean(z)
            if method == "lag_adjusted":
                residual -= lag * (lag * residual).sum() / max(1e-12, (lag**2).sum())
            values = beta + g * (x * residual).sum(1) / denom
        rows.append(
            result(w, sid, "switchback", "current_day", method, truth, values, shown, m)
        )
    return rows
