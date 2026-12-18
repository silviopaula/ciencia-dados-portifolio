import numpy as np
from .dgp import generate_world, baseline, rng
from .auction import market, calibrate, deliver
from .oracle import response, summarize
from .designs import contrast, predict
from .quasi import geographic, local_experiments
from .dynamic import saturation, switchback
from .markets import bilateral, budget_test


def simulate(w, sid, s, m, example=None):
    c = w["c"]
    p = baseline(w, s)
    b = calibrate(m, s.get("reach", 0.5))
    d = deliver(m, b, c)
    zero = np.zeros_like(d)
    rows = []

    def policy(delivery, strength=1.0, coupon=False, cost=None):
        q = response(w, s, p, delivery, strength, coupon)
        return summarize(
            w, q, delivery, m["price"] * delivery if cost is None else cost, coupon
        )

    control_d = zero
    if "leak" in s:
        control_d = d & (rng(c, w["r"], 41).random((len(d), 1)) < s["leak"])
    off, on = policy(control_d), policy(d)

    def add(name, policies=(off, on), weights=(-1, 1), stream=50, **kwargs):
        rows.extend(contrast(w, sid, name, policies, weights, stream, **kwargs))

    if example is not None:
        example(w, m, b, d, p, s)
    if sid in ("S00", "S01", "S05"):
        rows.extend(geographic(w, sid, s, p, d, m))
    if sid in ("S00", "S01"):
        rows.extend(local_experiments(w, sid, s, p, d, m))
    if "stock" in s:
        return bilateral(w, sid, s, p, d, m)
    if sid in ("S00", "S01", "S08"):
        rows.extend(saturation(w, sid, s, p, d, m))
    if sid in ("S00", "S01", "S09"):
        rows.extend(switchback(w, sid, s, p, d, m))
    if "spill" in s:
        add("geo_rct", geo=True, stream=60)
        return rows
    if "budget" in s:
        # Orçamento isolado por mercado regional, sem interferência entre geos.
        rows.extend(budget_test(w, sid, s, m, b, p))
        limited = np.zeros_like(d)
        for g, size in enumerate(w["sizes"]):
            ids = w["geo"] == g
            sub = {
                k: v[ids]
                for k, v in m.items()
                if k in ("ratio", "render", "price", "priority")
            }
            limited[ids] = deliver(sub, b, c, budget=s["budget"] * size)
        add(
            "geo_budget",
            (off, policy(limited)),
            geo=True,
            stream=60,
            target="limited-0",
        )
        return rows
    add("holdout")
    add("ghost_bids", mask=m["eligible"].any(1), population="opportunity")
    add("ghost_ads", mask=d.any(1), population="potential_render")
    sel, diag = predict(w, d.any(1), s)
    add("predicted_proxy", mask=sel, population="predicted", diagnostics=diag)
    if sid.startswith("S03") or sid in ("S02", "S06", "S07", "S04", "S09", "S10"):
        return rows
    psa = policy(zero, cost=m["price"] * d)
    if s.get("placebo"):
        psa = policy(d, s["placebo"] / c["tau"])
        psa["exposure"] *= 0
    psa["frequency"] = d.sum(1)
    add("psa", (psa, on), target="A-PSA")
    add("double_blind", stream=51)
    alt = policy(d, c["b_multiplier"])
    add("head_to_head", (on, alt), target="B-A", stream=52)
    for target, weights in [
        ("A-0", [-1, 1, 0]),
        ("B-0", [-1, 0, 1]),
        ("B-A", [0, -1, 1]),
    ]:
        add("multi_cell", (off, on, alt), weights, 53, target=target)
    promo, both = policy(zero, coupon=True), policy(d, coupon=True)
    for target, weights in [
        ("media", [-0.5, 0.5, -0.5, 0.5]),
        ("coupon", [-0.5, -0.5, 0.5, 0.5]),
        ("interaction", [1, -1, -1, 1]),
        ("media_no_coupon", [-1, 1, 0, 0]),
        ("media_coupon", [0, 0, -1, 1]),
    ]:
        for geo in (False, True):
            add(
                "geo_factorial" if geo else "factorial",
                (off, on, promo, both),
                weights,
                56 if geo else 55,
                target=target,
                geo=geo,
            )
    freq, cost = d.astype(int), m["price"] * d
    for i in range(1, c["campaigns"]):
        other = market(w, channel=i)
        extra = deliver(other, calibrate(other, 0.5), c)
        freq += extra
        cost += other["price"] * extra
    add("global_holdout", (off, policy(freq, cost=cost)), stream=57, target="all-0")
    add("geo_rct", geo=True, stream=60)
    add("matched_markets", geo=True, match=True, stream=61)
    past = market(w, history=True)
    prior = deliver(past, b, c)
    pre = w["c"]["pre"]
    hist = summarize(
        w,
        response(w, s, w["p"][:, :pre], prior),
        prior,
        past["price"] * prior,
        pre=True,
    )["y"]
    low, high = (policy(deliver(m, b * k, c)) for k in (0.7, 1.3))
    for name, pol in [("go_dark", off), ("heavy_up", high), ("heavy_down", low)]:
        add(
            name,
            (on, pol),
            geo=True,
            history=hist,
            stream=62,
            target=name + "-maintain",
        )
    add("randomized_bid", (low, high), stream=63, target="high-low")
    return rows


def replication(c, r, example=None):
    w = generate_world(c, r)
    m = market(w)
    for sid, s in c["scenarios"].items():
        source = market(w, s["selection"]) if s.get("selection") else m
        yield from simulate(
            w, sid, s, source, example if sid == "S01" and r == 0 else None
        )
