"""DiD intertemporal não normalizado, painel balanceado com política binária inicial zero."""

import numpy as np
from .estimators import critical


def cohorts(policy, horizon, min_controls=2):
    """Índices de quem liga pela primeira vez e de controles ainda sem ativação."""
    z = np.asarray(policy)
    if z.ndim != 2 or not np.isin(z, [0, 1]).all() or z[:, 0].any():
        raise ValueError("Esperado painel geo × dia binário, inicialmente desligado")
    if horizon < 0 or min_controls < 2:
        raise ValueError("Horizonte inválido ou controles insuficientes para jackknife")
    t = z.shape[1]
    first = np.where(z.any(axis=1), z.argmax(axis=1), t)
    for f in np.unique(first):
        end = f + horizon
        controls = np.flatnonzero(first > end)
        if end < t and len(controls) >= min_controls:
            yield int(f), np.flatnonzero(first == f), controls


def event_did(y, policy, horizon, alpha=0.05, min_controls=2, placebo=False):
    """Usa só séries observadas. Placebo compara F-2 com F-1 para as mesmas coortes."""
    y = np.asarray(y, float)
    if y.shape != np.shape(policy) or not np.isfinite(y).all():
        raise ValueError("Painel incompleto ou dimensões incompatíveis")
    groups = list(cohorts(policy, horizon, min_controls))
    n = sum(len(treated) for _, treated, _ in groups)
    support = dict(
        n_switchers=n,
        n_cohorts=len(groups),
        min_controls=min((len(ctrl) for _, _, ctrl in groups), default=0),
    )
    if n < 2:
        return dict(
            **support,
            status="insufficient_support",
            effect=np.nan,
            se=np.nan,
            lo=np.nan,
            hi=np.nan,
        )
    # A mesma região pode servir como controle e depois entrar em outra coorte.
    # Remova toda a sua trajetória de uma vez, mantendo o suporte original.
    removed = np.zeros(len(y))
    switched = np.zeros(len(y), bool)
    used = np.zeros(len(y), bool)
    total = 0.0
    for f, treated, controls in groups:
        if placebo and f < 2:
            raise ValueError("Placebo requer dois períodos antes da primeira ativação")
        a, b = (f - 2, f - 1) if placebo else (f - 1, f + horizon)
        change = y[:, b] - y[:, a]
        diff = change - change[controls].mean()
        total += diff[treated].sum()
        switched[treated] = True
        used[treated] = used[controls] = True
        removed[treated] -= diff[treated]
        removed[controls] += len(treated) * diff[controls] / (len(controls) - 1)
    leave_out = (total + removed[used]) / (n - switched[used])
    g = len(leave_out)
    se = np.sqrt((g - 1) / g * ((leave_out - leave_out.mean()) ** 2).sum())
    half = critical(alpha, g - 1) * se
    theta = total / n
    return dict(
        **support,
        effect=theta,
        se=se,
        lo=theta - half,
        hi=theta + half,
        status="ok" if se > 0 else "zero_variance",
    )
