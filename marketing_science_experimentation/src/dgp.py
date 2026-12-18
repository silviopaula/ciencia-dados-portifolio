"""Um universo por repetição. Cada mecanismo tem seu próprio gerador."""

import numpy as np
from scipy.special import expit, logit


def rng(c, r, stream):
    return np.random.default_rng([c["seed"], r, stream])


def generate_world(c, r):
    n, g, h, t = (c[k] for k in ("n", "geos", "pre", "days"))
    a = rng(c, r, 1)
    weights = a.lognormal(0, 0.45, g)
    geo = a.choice(g, n, p=weights / weights.sum())
    sizes = np.bincount(geo, minlength=g)
    if sizes.min() < 2:
        raise ValueError("Aumente n ou reduza geos")
    x, u, activity, affinity, price = a.normal(size=(5, n))
    region = a.normal(0, 0.24, g)
    trend = a.normal(size=g)
    day = np.arange(-h, t + c["follow"])
    season = 0.18 * np.cos(2 * np.pi * day / 7) + a.normal(0, 0.08, len(day))
    shock = a.normal(0, 0.12, (g, len(day)))
    eta = (
        (
            0.35 * x
            + 0.48 * u
            + 0.22 * activity
            + 0.15 * affinity
            - 0.12 * price
            + region[geo]
        )[:, None]
        + season
        + shock[geo]
    )
    offset = logit(c["baseline"])
    for _ in range(5):
        offset += np.log(c["baseline"] / expit(eta[:, :h] + offset).mean())
    p = expit(eta + offset)
    uniform = rng(c, r, 2).random(p.shape)
    ticket = np.exp(
        4.7
        + 0.28 * x[:, None]
        + 0.12 * affinity[:, None]
        + rng(c, r, 3).normal(0, 0.4, p.shape)
    )
    hist = uniform[:, :h] < p[:, :h]
    features = np.column_stack(
        [
            x,
            activity,
            affinity,
            price,
            np.where(hist, h - np.arange(h), h + 1).min(1),
            hist.sum(1),
            (hist * ticket[:, :h]).sum(1),
        ]
    )
    return dict(
        c=c,
        r=r,
        geo=geo,
        sizes=sizes,
        x=x,
        u=u,
        activity=activity,
        region=region,
        trend=trend,
        day=day,
        season=season,
        p=p,
        offset=offset,
        uniform=uniform,
        ticket=ticket,
        features=features,
        hist=hist,
        segment=np.digitize(x, [-1, -0.5, 0.5]),
    )


def baseline(w, s):
    h = w["c"]["pre"]
    p = w["p"][:, h:]
    if "trend" in s:
        return expit(
            logit(p) + s["trend"] * w["trend"][w["geo"], None] * np.arange(p.shape[1])
        )
    return p
