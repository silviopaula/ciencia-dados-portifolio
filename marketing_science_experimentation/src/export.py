import pandas as pd
import numpy as np
from .designs import assign
from .oracle import response


def export(out, w, m, b, d, p, s):
    c = w["c"]
    z, _ = assign(w, 2, 50)
    n = min(500, len(z))
    ids = np.arange(n)
    h, t = c["pre"], c["days"]

    def save(name, **values):
        df = pd.DataFrame(values)
        df = df.assign(replication_id=0, scenario_id="S01", design_id="holdout")
        df.to_parquet(out / (name + ".parquet"), index=False)

    x = w["features"][:n].T
    save(
        "customers",
        customer_id=ids,
        geo_id=w["geo"][:n],
        segment=w["segment"][:n],
        income=x[0],
        activity=x[1],
        affinity=x[2],
        price_sensitivity=x[3],
        recency=x[4],
        frequency=x[5],
        monetary=x[6],
    )
    save(
        "geos",
        geo_id=np.arange(c["geos"]),
        population=w["sizes"],
        effect=w["region"],
        trend=0,
    )
    days = w["day"]
    dates = pd.Timestamp("2026-01-05") + pd.to_timedelta(days, unit="D")
    save(
        "calendar",
        date=dates,
        period=np.where(days < 0, "pre", np.where(days < t, "campaign", "follow")),
        day_of_week=dates.dayofweek,
        seasonality=w["season"],
    )
    save(
        "assignments",
        customer_id=ids,
        assignment_unit="customer",
        arm=z[:n],
        assignment_probability=0.5,
        block_id=0,
        policy_id=np.where(z[:n], "A", "0"),
    )
    q = response(w, s, p, d)
    i, j = np.indices((n, len(days))).reshape(2, -1)
    actual = d[:n] & (z[:n, None] == 1)
    exposure = np.pad(actual, ((0, 0), (h, c["follow"])))
    prob = np.column_stack([w["p"][:n, :h], np.where(z[:n, None], q[:n], p[:n])])
    y = w["uniform"][i, j] < prob[i, j]
    save(
        "observed_panel",
        customer_id=i,
        geo_id=w["geo"][i],
        date=dates[j],
        arm=z[i],
        post=days[j] >= 0,
        exposed=exposure[i, j],
        frequency=exposure[i, j].astype(int),
        coupon_offered=False,
        conversion=y,
        revenue=y * w["ticket"][i, j],
        cost=np.pad(actual * m["price"][:n], ((0, 0), (h, c["follow"])))[i, j],
    )
    i, j = np.nonzero(m["online"][:n] & (z[:n, None] == 1))
    save(
        "opportunities",
        customer_id=i,
        date=dates[h + j],
        campaign_id="A",
        opportunity_id=i * t + j,
        eligible=m["eligible"][i, j],
        bid=np.where(m["eligible"][i, j], b * m["bid"][i, j], 0),
        auction_win=m["ratio"][i, j] < b,
        rendered=actual[i, j],
        cost=m["price"][i, j] * actual[i, j],
    )
    i, j = np.indices((n, p.shape[1])).reshape(2, -1)
    save(
        "oracle",
        customer_id=i,
        date=dates[h + j],
        p0=p[i, j],
        p1=q[i, j],
        y0=w["uniform"][i, h + j] < p[i, j],
        y1=w["uniform"][i, h + j] < q[i, j],
        would_render=np.pad(d[:n], ((0, 0), (0, c["follow"])))[i, j],
        latent=w["u"][i],
        intercept=w["offset"],
        bid_multiplier=b,
    )
