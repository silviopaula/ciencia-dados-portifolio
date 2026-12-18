import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plots(d, tab, h, out, alpha):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.prop_cycle": plt.cycler(
                color=["#126782", "#e57035", "#649548", "#804d88"]
            ),
        }
    )

    def finish(fig, key):
        fig.tight_layout(pad=1.6)
        fig.savefig(folder / (key + ".png"), dpi=125, bbox_inches="tight")
        plt.close(fig)

    names = ["holdout", "ghost_bids", "ghost_ads", "predicted_proxy"]
    base = tab[(tab.estimator == "did") & tab.design_id.isin(names)]
    ideal = base[base.scenario_id == "S01"].set_index("design_id").reindex(names)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ideal[["true_lift", "mean_estimated_lift"]].rename(
        columns={"true_lift": "Verdade", "mean_estimated_lift": "Estimativa"}
    ).plot.barh(ax=axes[0], ylabel="", title="Lift por população nativa (%)")
    axes[1].boxplot(
        [
            100
            * d.bias[
                (d.scenario_id == "S01") & (d.design_id == k) & (d.estimator == "did")
            ].dropna()
            for k in names
        ],
        vert=False,
        tick_labels=names,
    )
    axes[1].axvline(0, ls=":", color="gray")
    axes[1].set_title("Erros do DiD no cenário ideal (p.p.)")
    finish(fig, "01_lift")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    reach = {"S03_05": 5, "S03_10": 10, "S03_20": 20, "S01": 50, "S03_80": 80}
    for ax, col, title in zip(
        axes.flat,
        ["bias", "rmse", "coverage", "power"],
        ["Viés (p.p.)", "RMSE (p.p.)", "Cobertura (%)", "Poder (%)"],
    ):
        for name in names:
            sub = base[base.design_id == name].set_index("scenario_id").reindex(reach)
            ax.plot(list(reach.values()), 100 * sub[col], "o-", label=name)
        ax.set(title=title, xlabel="Alcance potencial na campanha (%)")
        if col == "coverage":
            ax.axhline(100 * (1 - alpha), color="gray", ls="--")
        if col in ["coverage", "power"]:
            ax.set_ylim(-3, 104)
    axes[0, 1].legend(fontsize=8)
    finish(fig, "02_alcance")
    fig, axes = plt.subplots(2, 1, figsize=(12, 5))
    for ax, key, title in zip(
        axes, ["rmse", "coverage"], ["RMSE (p.p.)", "Cobertura (%)"]
    ):
        data = (
            h[h.estimator == "did"].pivot(
                index="design_id", columns="scenario_id", values=key
            )
            * 100
        )
        im = ax.imshow(data, aspect="auto", cmap="GnBu")
        ax.set_xticks(range(data.shape[1]), data.columns, rotation=30)
        ax.set_yticks(range(len(data)), data.index)
        ax.set_title("ITT harmonizado · " + title)
        fig.colorbar(im, ax=ax)
    finish(fig, "03_harmonizado")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, k, sid, title in zip(
        axes.flat,
        ["type_I_error", "first_stage", "pre_balance", "auc"],
        ["S00", "S01", "S01", "S01"],
        [
            "Erro tipo I (%)",
            "Primeiro estágio (p.p.)",
            "Diferença prévia (p.p.)",
            "AUC da proxy",
        ],
    ):
        sub = base[base.scenario_id == sid].set_index("design_id")
        if k == "auc":
            sub = (
                base[base.design_id == "predicted_proxy"]
                .set_index("scenario_id")
                .reindex(["S01", "S07"])
            )
        ax.barh(sub.index, sub[k] * (1 if k == "auc" else 100))
        ax.set_title(title)
        if k == "type_I_error":
            ax.axvline(100 * alpha, color="gray", ls="--")
    finish(fig, "04_diagnostico")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, name, sid in zip(axes, ["factorial", "saturation"], ["S01", "S08"]):
        sub = tab[
            (tab.scenario_id == sid)
            & (tab.design_id == name)
            & (~tab.estimator.isin(["post", "cuped"]))
        ]
        ax.scatter(100 * sub.true_effect, sub.estimand_id, label="Verdade")
        ax.scatter(
            100 * sub.mean_estimated_effect, sub.estimand_id, marker="x", label="Média"
        )
        ax.set_title(name + " · efeito em p.p.")
        ax.legend()
    finish(fig, "05_interferencia")
    panel = pd.read_parquet(out / "observed_panel.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    series = panel.groupby(["date", "arm"]).conversion.mean().unstack() * 100
    series.rolling(5, min_periods=1).mean().plot(
        ax=axes[0], title="Amostra · média móvel de 5 dias (%)"
    )
    axes[0].axvline(panel.date[panel.post].min(), color="gray", ls="--")
    sub = base[base.design_id == "holdout"].set_index("scenario_id").reindex(reach)
    axes[1].plot(sub.mean_cost, 100 * sub.true_effect, "o-")
    axes[1].set(
        title="Alcance variável · efeito verdadeiro",
        xlabel="Gasto médio (R$)",
        ylabel="Conversão incremental (p.p.)",
    )
    finish(fig, "06_campanha")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in zip(
        axes,
        ["true_effect", "true_iroas"],
        ["Conversão incremental (p.p.)", "iROAS verdadeiro"],
    ):
        ax.plot(
            sub.impressions / sub.mean_n,
            sub[key] * (100 if key == "true_effect" else 1),
            "o-",
        )
        ax.set(title=label, xlabel="Impressões por cliente elegível, ambos os braços")
    finish(fig, "07_retorno")
