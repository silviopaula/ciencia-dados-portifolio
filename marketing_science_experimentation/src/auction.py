"""Leilão potencial estático, antes de aplicar a política de cada braço."""

import numpy as np
from scipy.special import expit
from .dgp import rng


def market(w, selection=0, history=False, channel=0):
    c = w["c"]
    a = rng(c, w["r"], 10 + int(history) + 2 * channel)
    shape = c["n"], c["pre"] if history else c["days"]
    score = 0.35 * w["x"] + 0.4 * w["activity"] + selection * 0.6 * w["u"]
    online = a.random(shape) < expit(
        -1 + 0.6 * w["activity"][:, None] + 0.35 * score[:, None]
    )
    eligible = online & (a.random(shape) < 0.82)
    bid = np.exp(0.45 * score[:, None] + a.normal(0, 0.22, shape))
    price = np.maximum(0.35, a.lognormal(0.25, 0.55, shape))
    inventory = a.random(shape) < 0.9
    render = a.random(shape) < 0.92
    ratio = np.where(eligible & inventory, price / bid, np.inf)
    frontier = np.where(render, ratio, np.inf).min(1)
    return dict(
        online=online,
        eligible=eligible,
        bid=bid,
        price=price,
        ratio=ratio,
        render=render,
        frontier=frontier,
        priority=a.random(shape),
    )


def calibrate(m, reach):
    b = np.quantile(m["frontier"], reach, method="higher")
    if not np.isfinite(b):
        raise ValueError("Alcance inviável para o inventário disponível")
    return b


def deliver(m, b, c, allowed=True, budget=None):
    candidate = (m["ratio"] < b) & m["render"] & allowed
    if budget is None:
        return candidate & (candidate.cumsum(1) <= c["cap"])
    # Pacing diário com prioridade aleatória e frequência realizada.
    out = np.zeros_like(candidate)
    count = np.zeros(len(out), int)
    for j in range(out.shape[1]):
        ids = np.flatnonzero(candidate[:, j] & (count < c["cap"]))
        ids = ids[np.argsort(m["priority"][ids, j])]
        ids = ids[m["price"][ids, j].cumsum() <= budget]
        out[ids, j] = True
        count[ids] += 1
    return out
