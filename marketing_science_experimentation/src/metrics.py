import numpy as np
from scipy.stats import t

KEY = [
    "scenario_id",
    "design_id",
    "estimator",
    "estimand_id",
    "population",
    "outcome",
    "method",
]


def evaluate(d):
    d = d.copy()
    for col in ["effect", "se", "lo", "hi", "lift", "lift_lo", "lift_hi", "true_lift"]:
        if col not in d:
            d[col] = np.nan
    ok = d.status.eq("ok")
    d["failure_rate"] = (~ok).astype(float)
    d.loc[~ok, ["effect", "se", "lo", "hi", "lift", "lift_lo", "lift_hi"]] = np.nan
    error = d.effect - d.true_effect
    d["bias"], d["sq"], d["mae"] = error, error**2, error.abs()
    d["lift_sq"] = (d.lift - d.true_lift) ** 2
    d["lift_coverage"] = (
        (d.lift_lo <= d.true_lift) & (d.true_lift <= d.lift_hi)
    ).where(d.lift.notna())
    null = d.true_effect.abs() < 1e-12
    reject = ((d.lo > 0) | (d.hi < 0)).where(ok).astype(float)
    d["power"], d["type_I_error"] = reject.where(~null), reject.where(null)
    d["coverage"] = (
        ((d.lo <= d.true_effect) & (d.hi >= d.true_effect)).where(ok).astype(float)
    )
    d["mean_ci_width"] = d.hi - d.lo
    d["recovery_pct"] = (
        100 * d.effect / d.true_effect.where(d.true_effect.abs() >= 0.0001)
    )
    return d


def summary(d):
    groups = d.groupby(KEY, dropna=False)
    tab = groups.mean(numeric_only=True).drop(
        columns=["replication_id", "lo", "hi", "lift_lo", "lift_hi"]
    )
    tab["n_replications"] = groups.size()
    tab["valid"] = groups.effect.count()
    tab["valid_lifts"] = groups.lift.count()
    tab["empirical_sd"] = groups.effect.std()
    tab["error_sd"] = groups.bias.std()
    tab["mcse_bias"] = tab.error_sd / np.sqrt(tab.valid)
    for col in ["coverage", "power", "type_I_error", "failure_rate"]:
        tab["mcse_" + col] = np.sqrt(tab[col] * (1 - tab[col]) / groups[col].count())
    tab["rmse"] = np.sqrt(tab.pop("sq"))
    tab["rmse_lift"] = np.sqrt(tab.pop("lift_sq"))
    tab["mcse_rmse_delta"] = groups.sq.std() / (
        2 * np.sqrt(tab.valid) * tab.rmse.where(tab.rmse > 0)
    )

    def bootstrap(values):
        values = values.dropna().to_numpy()
        if len(values) < 2:
            return np.nan, np.nan
        draws = np.random.default_rng(175).choice(values, (500, len(values)))
        return tuple(np.quantile(np.sqrt(draws.mean(1)), [0.025, 0.975]))

    intervals = groups.sq.apply(bootstrap)
    tab["rmse_low"] = intervals.str[0]
    tab["rmse_high"] = intervals.str[1]
    return tab.rename(
        columns=dict(
            effect="mean_estimated_effect",
            lift="mean_estimated_lift",
            n="mean_n",
            cost="mean_cost",
            se="mean_se",
        )
    ).reset_index()


def report(raw, out):
    from .plots import plots
    import json

    d = evaluate(raw)
    tab = summary(d)
    tab.to_csv(out / "summary.csv", index=False)
    config = json.loads((out / "config.json").read_text())
    alpha = config["alpha"]
    multi = d[d.design_id == "multi_cell"].copy()
    if len(multi):
        k = t.ppf(1 - alpha / 6, multi.n // 3 - 1)
        multi["family_lo"] = multi.effect - k * multi.se
        multi["family_hi"] = multi.effect + k * multi.se
        multi[
            [
                "scenario_id",
                "replication_id",
                "estimator",
                "estimand_id",
                "effect",
                "family_lo",
                "family_hi",
            ]
        ].to_csv(out / "multi_cell_bonferroni.csv", index=False)
        multi.pivot(
            index=["scenario_id", "estimator", "replication_id"],
            columns="estimand_id",
            values="bias",
        ).groupby(level=[0, 1]).cov().to_csv(out / "multi_cell_error_covariance.csv")
    keys = [k for k in KEY if k not in ["estimator", "method"]]
    if "S01" not in set(d.scenario_id):
        (out / "report.md").write_text(
            f"# Cenários selecionados\n\n{len(d)} estimativas, {(d.status != 'ok').sum()} falhas. "
            "Consulte [as métricas](summary.csv). Inclua S01 para gerar as figuras de referência.",
            encoding="utf8",
        )
        return
    paired = d.pivot(index=keys + ["replication_id"], columns="estimator", values="sq")
    paired = paired["did"] - paired["post"]
    paired.groupby(level=keys).agg(["mean", "sem", "count"]).dropna(
        subset=["mean"]
    ).to_csv(out / "paired_mse.csv")
    # Static ghost strata: outside their support no effect is possible.
    h = d[
        d.design_id.isin(["holdout", "ghost_ads", "ghost_bids", "double_blind"])
    ].copy()
    group = ["scenario_id", "replication_id", "estimator"]
    h = h.merge(
        h[h.design_id == "holdout"][group + ["n", "true_effect"]],
        on=group,
        suffixes=("", "_all"),
    )
    scale = h.n / h.n_all
    for key in ["effect", "se", "lo", "hi"]:
        h[key] *= scale
    h["true_effect"] = h.true_effect_all
    h["population"] = "eligible"
    h[["lift", "lift_lo", "lift_hi", "true_lift"]] = np.nan
    h["n"] = h.n_all
    h["incremental_conversions_per_unit"] *= scale
    h = h.drop(
        columns=[
            "n_all",
            "true_effect_all",
            "base",
            "exposure_control",
            "exposure_treatment",
            "first_stage",
            "revenue_delta",
            "margin_delta",
            "gmv_delta",
            "true_iroas",
            "pre_balance",
        ]
    )
    harmonized = summary(evaluate(h))
    harmonized.to_csv(out / "harmonized.csv", index=False)
    plots(d, tab, harmonized, out, alpha)
    lines = [
        "# Incrementalidade em dados sintéticos",
        "",
        f"{len(raw):,} estimativas em {raw.replication_id.nunique()} repetições por configuração. "
        f"{(raw.status != 'ok').sum()} falhas. Intervalos nominais de {1 - alpha:.0%}.",
        "",
        "## Cenário ideal por estimando",
        "",
        "Conversão diária em pontos percentuais. Cada linha usa sua própria população de referência. "
        "A cobertura tem incerteza Monte Carlo.",
        "",
        "| Desenho | Contraste | Método | Verdade | Média | RMSE | Cobertura ± EP MC |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in tab[
        (tab.scenario_id == "S01")
        & (~tab.estimator.isin(["post", "cuped"]))
        & (tab.outcome == "daily_conversion")
    ].itertuples():
        lines.append(
            f"| {r.design_id} | {r.estimand_id} | {r.estimator} | {100 * r.true_effect:.4f} | "
            f"{100 * r.mean_estimated_effect:.4f} | {100 * r.rmse:.4f} | "
            f"{r.coverage:.1%} ± {r.mcse_coverage:.1%} |"
        )
    lines += [
        "",
        "## Comparação na população elegível",
        "",
        "O efeito fora do estrato ghost é zero por construção. A ponderação pelo tamanho do estrato "
        "permite comparar os erros na mesma escala.",
        "",
    ]
    for r in harmonized[harmonized.scenario_id == "S01"].itertuples():
        lines.append(
            f"- {r.design_id} ({r.estimator}) teve viés de {100 * r.bias:.4f} p.p. "
            f"e RMSE de {100 * r.rmse:.4f} p.p."
        )
    lines += ["", "## Precisão e poder no holdout", ""]
    for r in tab[
        (tab.scenario_id == "S01") & (tab.design_id == "holdout")
    ].itertuples():
        lines.append(
            f"- {r.estimator} teve RMSE de {100 * r.rmse:.4f} p.p. "
            f"(intervalo bootstrap de 95% de {100 * r.rmse_low:.4f} a {100 * r.rmse_high:.4f}), "
            f"poder de {r.power:.1%} e erro Monte Carlo do poder de {r.mcse_power:.1%}."
        )
    if (raw.status != "ok").any():
        lines += ["", "## Diagnóstico de falhas", ""]
    for (sid, name, status), count in (
        raw[raw.status != "ok"]
        .groupby(["scenario_id", "design_id", "status"])
        .size()
        .items()
    ):
        lines.append(f"- {sid} · {name} · {status} em {count} estimativas.")
    lines += [
        "",
        "Consulte o README para hipóteses, unidades, limitações e interpretação.",
    ]
    for f in sorted((out / "figures").glob("*.png")):
        lines += ["", f"![{f.stem}](figures/{f.name})"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf8")
