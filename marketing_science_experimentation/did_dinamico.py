"""Estudo complementar no mesmo universo e calendário do switchback."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.dgp import generate_world, baseline, rng
from src.auction import market, calibrate, deliver
from src.dynamic import switchback_schedule
from src.event_did import cohorts, event_did
from src.oracle import response
from src.metrics import evaluate, summary


def regional(w, x):
    panel = np.zeros((len(w["sizes"]), x.shape[1]))
    np.add.at(panel, w["geo"], x)
    return panel / w["sizes"][:, None]


def run_rep(c, r, settings):
    w = generate_world(c, r)
    market0 = market(w)
    d = deliver(market0, calibrate(market0, 0.5), c)
    z0 = switchback_schedule(w)
    g, t = z0.shape
    holdout = rng(c, r, 185).permutation(g)[: round(settings["holdout_share"] * g)]
    h = c["pre"]
    if h < 2 or len(holdout) < settings["min_controls"] or len(holdout) > g - 2:
        raise ValueError("Verifique pré-período, geos e reserva para controle")
    for variant in ["original", "reserva"]:
        z = z0.copy()
        if variant == "reserva":
            z[holdout] = 0
        policy = np.pad(z, ((0, 0), (h, 0)))
        delivery = np.zeros_like(d)
        delivery[:, :t] = d[:, :t] & z[w["geo"]].astype(bool)
        for sid, s in settings["scenarios"].items():
            p = baseline(w, s)
            q = response(w, s, p, delivery)
            observed = np.column_stack(
                [w["hist"], w["uniform"][:, h : h + t] < q[:, :t]]
            )
            y = regional(w, observed)
            # Contrafactual de cada trajetória: manter a política desligada desde o início.
            oracle = regional(w, (q - p)[:, :t])
            for lag in settings["horizons"]:
                groups = list(cohorts(policy, lag, settings["min_controls"]))
                targets = [
                    (i, f - h + lag) for f, treated, _ in groups for i in treated
                ]
                truth = (
                    np.mean([oracle[i, j] for i, j in targets]) if targets else np.nan
                )
                for placebo in [False, True] if lag == 0 else [False]:
                    fit = event_did(
                        y, policy, lag, c["alpha"], settings["min_controls"], placebo
                    )
                    yield dict(
                        scenario_id=sid,
                        replication_id=r,
                        design_id=variant,
                        estimand_id="pre" if placebo else f"h{lag}",
                        estimator="did_dynamic",
                        method="did_adapted",
                        population="supported_switchers",
                        outcome="daily_conversion",
                        true_effect=(0.0 if placebo and targets else truth),
                        share_on=np.mean([z[i, j] for i, j in targets])
                        if targets and not placebo
                        else np.nan,
                        **fit,
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/quick.json"))
    args = parser.parse_args()
    c = json.loads(args.config.read_text(encoding="utf-8-sig"))
    settings = json.loads(
        Path("configs/did_dinamico.json").read_text(encoding="utf-8-sig")
    )
    out = Path("outputs") / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(
        row for r in range(c["reps"]) for row in run_rep(c, r, settings)
    )
    data.to_parquet(out / "did_dinamico.parquet", index=False)
    tab = summary(evaluate(data))
    tab.to_csv(out / "did_dinamico.csv", index=False)
    print(tab.groupby(["design_id", "estimand_id"]).valid.sum())


if __name__ == "__main__":
    main()
