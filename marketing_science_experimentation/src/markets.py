import numpy as np
from .dgp import rng
from .auction import market, deliver, calibrate
from .oracle import response, summarize
from .designs import contrast
from .dynamic import result


def budget_test(w, sid, s, m, b, p):
    c = w["c"]
    second = market(w, s.get("selection", 0), channel=1)
    b2 = calibrate(second, s.get("reach", 0.5))
    # One slot per customer-day. Competing campaigns target different audiences.
    bid1 = m["bid"] * b * m["eligible"]
    bid2 = second["bid"] * b2 * second["eligible"]
    winner = bid2 > bid1
    eligible = (np.maximum(bid1, bid2) > m["price"]) & np.isfinite(
        np.where(winner, second["ratio"], m["ratio"])
    )
    joint = dict(
        price=m["price"],
        ratio=np.where(eligible, 0.0, np.inf),
        priority=m["priority"],
        render=m["render"],
    )
    policies = []
    for split in [False, True]:
        shown = np.zeros_like(winner)
        for g, size in enumerate(w["sizes"]):
            ids = w["geo"] == g
            sub = {k: v[ids] for k, v in joint.items()}
            budget = size * s["budget"]
            if split:
                for campaign in [False, True]:
                    shown[ids] |= deliver(
                        sub, 1, c, winner[ids] == campaign, budget / 2
                    )
            else:
                shown[ids] = deliver(sub, 1, c, budget=budget)
        strength = np.where(winner, c["b_multiplier"], 1.0)
        q = response(
            w,
            s,
            p,
            shown,
            np.pad(strength, ((0, 0), (0, c["follow"])), constant_values=1),
        )
        policies.append(summarize(w, q, shown, shown * m["price"]))
    return contrast(
        w, sid, "budget_split", policies, [-1, 1], 85, geo=True, target="split-shared"
    )


def bilateral(w, sid, s, p, d, m):
    c = w["c"]
    a = rng(c, w["r"], 82)
    geo = w["geo"]
    h, t = c["pre"], c["days"]
    # Independent local catalogs. First choice is fixed before assignment.
    sellers = c["sellers"]
    sku = a.integers(c["skus"], size=len(geo))
    seller = sku % sellers
    treated = a.integers(2, size=len(geo))
    listed = a.integers(2, size=(c["geos"], sellers))
    joint = treated * listed[geo, seller]
    order = a.permutation(len(geo))
    price = a.lognormal(0, 0.1, size=c["skus"])
    alternative = (sku + 1) % c["skus"]
    u = w["uniform"][:, h : h + t]

    def sales(both):
        # Promotion shifts demand toward first choice. Overflow goes to next SKU.
        demand = u < p[:, :t] / price[sku, None] + c["tau"] * d * both[:, None]
        sold = np.zeros(len(geo))
        displaced = 0
        for j in range(t):
            stock = np.full((c["geos"], c["skus"]), s["stock"])
            for i in order[demand[order, j]]:
                k = sku[i]
                if stock[geo[i], k] == 0:
                    k = alternative[i]
                    if stock[geo[i], k] == 0 or price[k] > price[sku[i]] * 1.15:
                        continue
                    displaced += 1
                stock[geo[i], k] -= 1
                sold[i] += 1
        return sold / t, displaced

    observed, displaced = sales(joint)
    delta = sales(np.ones_like(joint))[0] - sales(np.zeros_like(joint))[0]
    truth = (np.bincount(geo, weights=delta) / w["sizes"]).mean()
    # HT weighting P(11)=P(00)=1/4. Cluster both sides by independent local market.
    weights = 4 * (joint - (1 - treated) * (1 - listed[geo, seller]))
    values = np.bincount(geo, weights=weights * observed) / w["sizes"]
    row = result(
        w,
        sid,
        "two_sided",
        "rollout",
        "cell_11_vs_00",
        truth,
        values,
        d * joint[:, None],
        m,
        displaced=displaced,
    )
    row["method"] = "not_identified"
    row["outcome"] = "fulfilled_per_day"
    return [row]
