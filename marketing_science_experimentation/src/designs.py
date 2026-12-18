import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .dgp import rng
from .estimators import OBS, estimate


def assign(w, k, stream, geo=False, match=False, history=None):
    a = rng(w["c"], w["r"], stream)
    n = len(w["sizes"]) if geo else len(w["geo"])
    if match:
        if n % 2:
            raise ValueError("Pareamento exige número par de regiões")
        means = aggregate(w, history)
        order = np.argsort(means)
        flip = a.integers(2, size=n // 2)
        return np.column_stack([flip, 1 - flip]).ravel(), order
    return a.permutation(np.arange(n) % k), np.arange(n)


def aggregate(w, v):
    return np.bincount(w["geo"], weights=v) / w["sizes"]


def predict(w, labels, s):
    # Cross-fitting com covariáveis anteriores à campanha, sem braço.
    x = w["features"].copy()
    x = (x - x.mean(0)) / (x.std(0) + 1e-10)
    a = rng(w["c"], w["r"], 30)
    x += a.normal(size=x.shape) * s.get("noise", 0)
    scores = np.empty(len(x))
    fold = a.permutation(np.arange(len(x)) % 3)
    for j in range(3):
        train = fold != j
        if labels[train].std() == 0:
            scores[~train] = labels[train].mean()
        else:
            model = LogisticRegression(solver="liblinear").fit(x[train], labels[train])
            scores[~train] = model.predict_proba(x[~train])[:, 1]
    sel = scores >= w["c"]["threshold"]
    metrics = dict(
        auc=roc_auc_score(labels, scores) if labels.std() else np.nan,
        brier=np.mean((scores - labels) ** 2),
        calibration=scores.mean() - labels.mean(),
        precision=labels[sel].mean() if sel.any() else np.nan,
        recall=sel[labels].mean() if labels.any() else np.nan,
        selection=sel.mean(),
    )
    return sel, metrics


def contrast(
    w,
    sid,
    name,
    policies,
    weights,
    stream,
    mask=None,
    geo=False,
    match=False,
    history=None,
    target="A-0",
    population="eligible",
    diagnostics=None,
):
    c = w["c"]
    pre = w["hist"].mean(1) if history is None else history
    z, order = assign(w, len(policies), stream, geo, match, pre)
    keep = np.ones(len(z), bool) if mask is None else mask

    def unit(v):
        return aggregate(w, v)[order] if geo else v

    def cells(key):
        return np.array([unit(v[key]) for v in policies])

    data = {k: np.choose(z, cells(k)) for k in OBS - {"pre", "arm"}}
    data.update(pre=unit(pre), arm=z)
    # Gasto de todo o teste, inclusive pessoas fora do estrato analisado.
    arms = z[np.argsort(order)][w["geo"]] if geo else z
    cost = np.choose(arms, [p["cost"] for p in policies]).sum()
    imp = np.choose(arms, [p["frequency"] for p in policies]).sum()
    obs = {k: v[keep] for k, v in data.items()}
    wt = np.array(weights)
    plus, minus = np.maximum(wt, 0), np.maximum(-wt, 0)

    def potential(key):
        return cells(key)[:, keep].mean(1) if keep.any() else np.full(len(wt), np.nan)

    def means(key):
        return np.array(
            [
                obs[key][obs["arm"] == i].mean() if (obs["arm"] == i).any() else np.nan
                for i in range(len(wt))
            ]
        )

    mu = potential("truth")
    truth = wt @ mu
    base = minus @ mu
    exp = means("exposure")
    dc = wt @ potential("cost")
    dr = wt @ potential("expected_revenue")
    meta = dict(
        scenario_id=sid,
        replication_id=w["r"],
        design_id=name,
        estimand_id=target,
        population="equal_geo" if geo else population,
        outcome="daily_conversion",
        true_effect=truth,
        true_lift=100 * truth / base if base > 0 and minus.sum() == 1 else np.nan,
        n=keep.sum(),
        cost=cost,
        impressions=imp,
        exposure_treatment=plus @ exp,
        exposure_control=minus @ exp,
        first_stage=wt @ exp,
        pre_balance=wt @ means("pre"),
        revenue_delta=wt @ means("revenue"),
        margin_delta=wt @ means("margin"),
        gmv_delta=wt @ means("gmv"),
        true_iroas=dr / dc if abs(dc) > 1e-8 else np.nan,
        incremental_conversions_per_unit=truth * (c["days"] + c["follow"]),
        **(diagnostics or {}),
    )
    results = []
    for row in estimate(obs, weights, c["alpha"], match):
        method = (
            "design_based"
            if row["estimator"] != "did"
            else ("did_adapted" if geo or len(wt) > 2 else "did_standard")
        )
        results.append(dict(**meta, **row, method=method))
    return results
