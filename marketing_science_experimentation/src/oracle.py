"""Só o simulador e o avaliador importam este módulo."""

import numpy as np
from scipy.special import expit, logit
from scipy.signal import lfilter


def response(w, s, p, d, strength=1.0, coupon=False):
    c = w["c"]
    if s.get("null"):
        return p
    f = np.zeros_like(p)
    f[:, : d.shape[1]] = d
    offer = np.zeros_like(p)
    offer[:, : d.shape[1]] = coupon
    dose = f
    if "decay" in s:
        dose = lfilter([1], [1, -s["decay"]], f, axis=1)
    tau = c["tau"] * strength
    if s.get("hetero"):
        tau = tau * np.array([-0.3, 0, 1, 2])[w["segment"], None]
    delta = tau * dose + c["coupon"] * offer + c["interaction"] * f * offer
    if "spill" in s:
        totals = np.zeros((len(w["sizes"]), p.shape[1]))
        np.add.at(totals, w["geo"], f)
        delta += s["spill"] * (totals[w["geo"]] - f) / (w["sizes"][w["geo"], None] - 1)
    if s.get("logit") or s.get("hetero"):
        # Resposta marginal decrescente conforme o histórico de frequência.
        prior = f.cumsum(1) - f
        return expit(logit(p) + delta / c["baseline"] / (1 + prior * 0.4))
    q = p + delta
    if q.min() < 0 or q.max() > 1:
        raise ValueError("Probabilidade inválida")
    return q


def summarize(w, q, d, cost, coupon=False, pre=False):
    c = w["c"]
    sl = slice(0, c["pre"]) if pre else slice(c["pre"], None)
    y = w["uniform"][:, sl] < q
    ticket = w["ticket"][:, sl]
    net = ticket.copy() if coupon else ticket
    if coupon:
        net[:, : c["days"]] *= 1 - c["discount"]
    return dict(
        truth=q.mean(1),
        y=y.mean(1),
        exposure=d.any(1).astype(float),
        frequency=d.sum(1),
        cost=cost.sum(1),
        revenue=(net * y).sum(1),
        expected_revenue=(net * q).sum(1),
        gmv=(ticket * y).sum(1),
        margin=((net - ticket * (1 - c["margin"])) * y).sum(1) - cost.sum(1),
    )
