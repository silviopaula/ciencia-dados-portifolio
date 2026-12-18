"""Diagnósticos de seleção com os mesmos mundos da execução principal."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.dgp import generate_world, baseline
from src.auction import market, deliver, calibrate
from src.oracle import response
from src.designs import aggregate, assign
from src.estimators import estimate, OBS
from src.metrics import evaluate, summary


def diagnostics(w):
    c = w["c"]
    m = market(w)
    b = calibrate(m, 0.5)
    d = deliver(m, b, c)
    h = c["pre"]
    pre = w["hist"].mean(1)

    def run(sid, name, z, keep, truth, post, before, geo=False, valid=False):
        data = {key: np.zeros(keep.sum()) for key in OBS}
        data.update(arm=z[keep], pre=before[keep], y=post[keep])
        for row in estimate(data, [-1, 1], c["alpha"]):
            yield dict(
                row,
                scenario_id=sid,
                design_id=name,
                replication_id=w["r"],
                estimand_id="A-0",
                population="equal_geo" if geo else "static_repeat",
                outcome="daily_conversion",
                method="design_based" if valid else "not_identified",
                true_effect=truth,
                true_lift=np.nan,
                n=keep.sum(),
            )

    s = c["scenarios"]["S05"]
    p = baseline(w, s)
    q = response(w, s, p, d)
    for name, z in [
        ("random_geo", assign(w, 2, 60, geo=True)[0]),
        ("selected_geo", (w["trend"] > np.median(w["trend"])).astype(int)),
    ]:
        observed = w["uniform"][:, h:] < np.where(z[w["geo"], None], q, p)
        yield from run(
            "S05",
            name,
            z,
            np.ones(len(z), bool),
            aggregate(w, (q - p).mean(1)).mean(),
            aggregate(w, observed.mean(1)),
            aggregate(w, pre),
            True,
            name == "random_geo",
        )
    # Prior impressions raise future bids. Repeat render classification becomes endogenous.
    z = assign(w, 2, 50)[0]
    p = baseline(w, {})
    history = d.cumsum(1) - d
    dynamic = deliver(m, b * np.where(history > 0, 1.6, 1), c)
    q = response(w, {}, p, dynamic)
    post = (w["uniform"][:, h:] < np.where(z[:, None], q, p)).mean(1)
    static = d.sum(1) >= 2
    changed = np.where(z == 1, dynamic.sum(1) >= 2, static)
    truth = (q - p)[static].mean()
    for name, mask in [("static_repeat", static), ("dynamic_repeat", changed)]:
        yield from run(
            "S02_feedback",
            name,
            z,
            mask,
            truth,
            post,
            pre,
            valid=name == "static_repeat",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/quick.json"))
    args = parser.parse_args()
    c = json.loads(args.config.read_text(encoding="utf-8-sig"))
    out = Path("outputs") / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(
        row for r in range(c["reps"]) for row in diagnostics(generate_world(c, r))
    )
    d.to_parquet(out / "sensitivity.parquet", index=False)
    summary(evaluate(d)).to_csv(out / "sensitivity.csv", index=False)
