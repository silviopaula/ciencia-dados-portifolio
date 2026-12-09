# App_Chronos.py
# --------------------------------------------------------------------------------------
# Autor: Dr. Silvio da Rosa Paula
# Requisitos:
#   pip install -r requirements.txt
# Execução:
#   streamlit run app/App_Chronos.py
# --------------------------------------------------------------------------------------

from __future__ import annotations

import io
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")

# Garante importação do motor modular tanto rodando da raiz quanto de dentro de app/
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chronos3_engine import (  # noqa: E402
    build_local_forecast_texts,
    build_quantiles_for_model,
    compute_forecast_metrics,
    load_chronos_pipeline,
    predict_chronos3_aggregation,
    predict_chronos3_df,
    predict_univariate_quantiles,
)

# =========================================
# AJUDA / AUTORIA
# =========================================
HELP_MD = r"""
### Objetivo
Aplicação interativa unificada para previsão probabilística de séries temporais com todas as **4 gerações do Amazon Chronos** (`chronos-forecasting >= 3.0.0`):
- **4ª Geração — `Chronos-3` (Dez/2026)**: Contexto de até `32.768` pontos, **103 quantis calibrados (`[0.001..0.999]`)**, suporte nativo a **Covariáveis / Séries Multivariadas**, **Agregação Direta de Janela (`sum` / `max` / `min`)** e **Text-Steered Forecasting** (cenários qualitativos guiados por `Qwen3-Embedding-0.6B` localmente, sem necessidade de AWS Bedrock).
- **3ª Geração — `Chronos-2` (2025)**: Previsão multivariada e com covariáveis (`predict_df`), quantis `[0.01..0.99]`.
- **2ª Geração — `Chronos-Bolt` (2024)**: *Patching* multi-step ultrarrápido em CPU, quantis em `[0.10..0.90]`.
- **1ª Geração — `Chronos-T5` (2024)**: Arquitetura T5 tokenizada original.

### Como usar
1. **Dados (`df`)**: Envie seu arquivo CSV/Excel ou utilize a base oficial pré-carregada da **EPE — Consumo Mensal de Energia Elétrica do Brasil (`2004–2025`, 259 meses × 63 séries)**.
2. **Modelos**: Selecione quantos modelos desejar comparar simultaneamente (ex.: `amazon/chronos-3-small` vs. `amazon/chronos-bolt-small`) e ative o **Ensemble** opcional.
3. **Recursos Exclusivos Chronos-3**:
   - **Covariáveis**: Escolha variáveis auxiliares do dataset (ex.: `nc_total_BR` + harmônicos sazonais) para enriquecer modelos `Chronos-3` e `Chronos-2`.
   - **Text-Steered Forecasting**: Simule choques estruturais, ondas de calor temporárias ou tetos operacionais em linguagem natural estruturada.
   - **Agregação Direta (`SUM` & `MAX`)**: Estime diretamente a distribuição conjunta do consumo acumulado e do pico máximo do horizonte.

---

**Autoria**  
**Dr. Silvio da Rosa Paula** — Doutor em Economia Aplicada (UFPel) | Especialista em IA e Ciência de Dados  
GitHub: https://github.com/silviopaula | Portfólio: https://silviopaula.github.io/
"""


# =========================================
# FUNÇÃO PRINCIPAL DE FORECAST (4 GERAÇÕES)
# =========================================
def function_chronos_forecast(
    df: pd.DataFrame,
    models: list[str],
    target_col: str = "ec_total_BR",
    test_periods: int = 12,
    n_periods: Optional[int] = None,
    device: str = "cpu",
    force_offline: bool = False,
    date_col: str = "Data",
    interval_alpha: float = 0.80,
    quantile_levels: Optional[list[float]] = None,
    local_base_dir: Optional[str] = None,
    color_map: Optional[dict] = None,
    random_seed: Optional[int] = 123,
    allow_long_horizon: bool = True,
    ensemble: Optional[dict] = None,
    covariate_cols: Optional[list[str]] = None,
    text_steering: Optional[dict[str, Any]] = None,
):
    """
    Executa backtest e projeção futura para múltiplos modelos das famílias
    Chronos-3, Chronos-2, Chronos-Bolt e Chronos-T5.

    Retorna:
      fig (Plotly), metrics_df, forecasts (dict[label] -> DF com Data+pL/p50/pU),
      df_treino, df_teste, df_forecast.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
        random.seed(random_seed)
        torch.manual_seed(random_seed)

    default_palette = [
        "#ea580c", "#2563eb", "#16a34a", "#9333ea",
        "#dc2626", "#0284c7", "#ca8a04", "#475569",
        "#db2777", "#0d9488",
    ]
    if color_map is None:
        color_map = {
            "chronos-3-tiny": "#fb923c",
            "chronos-3-mini": "#f97316",
            "chronos-3-small": "#ea580c",
            "chronos-3-base": "#c2410c",
            "chronos-3-large": "#9a3412",
            "chronos-2": "#9333ea",
            "chronos-bolt-tiny": "#38bdf8",
            "chronos-bolt-mini": "#0284c7",
            "chronos-bolt-small": "#2563eb",
            "chronos-bolt-base": "#1d4ed8",
            "chronos-t5-tiny": "#22c55e",
            "chronos-t5-small": "#15803d",
        }
    used_colors: dict[str, str] = {}

    def get_color_for_label(label: str) -> str:
        clean_lbl = label.replace("amazon_", "")
        if label in color_map:
            return color_map[label]
        if clean_lbl in color_map:
            return color_map[clean_lbl]
        for c in default_palette:
            if c not in used_colors.values():
                return c
        return "#64748b"

    # Preparação do DataFrame e conversão de datas
    df = df.copy()
    if date_col not in df.columns:
        raise ValueError(f"Coluna de data '{date_col}' não encontrada.")
    if target_col not in df.columns:
        raise ValueError(f"Coluna alvo '{target_col}' não encontrada.")

    if not np.issubdtype(df[date_col].dtype, np.datetime64):
        parsed_ymd = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d", errors="coerce")
        if parsed_ymd.notna().mean() > 0.8:
            df[date_col] = parsed_ymd
        else:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    non_missing_idx = df[df[target_col].notna()].index
    if len(non_missing_idx) <= max(1, test_periods):
        raise ValueError(f"Série '{target_col}' não possui observações suficientes para test_periods={test_periods}.")

    test_idx = non_missing_idx[-test_periods:]
    train_idx = non_missing_idx[:-test_periods]
    keep_cols = [date_col, target_col]
    valid_covs = [c for c in (covariate_cols or []) if c in df.columns and c not in keep_cols]

    df_treino = df.loc[train_idx, keep_cols + valid_covs].reset_index(drop=True)
    df_teste = df.loc[test_idx, keep_cols + valid_covs].reset_index(drop=True)

    if n_periods is None:
        n_periods = test_periods
    n_periods = int(n_periods)

    start_date = (
        df_teste[date_col].iloc[0]
        if len(df_teste) > 0
        else (df_treino[date_col].max() + pd.offsets.MonthBegin(1))
    )
    future_index_full = pd.date_range(start=start_date, periods=n_periods, freq="MS")

    overlap_len = min(n_periods, len(df_teste))
    df_teste_used = df_teste.iloc[:overlap_len].copy()
    shade_start = df_teste_used[date_col].iloc[0] if overlap_len > 0 else None
    shade_end = df_teste_used[date_col].iloc[-1] if overlap_len > 0 else None

    use_device = "cuda" if (device.lower() == "cuda" and torch.cuda.is_available()) else "cpu"

    # Figura interativa base
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_treino[date_col],
        y=df_treino[target_col],
        mode="lines",
        name="Treino (real)",
        line=dict(color="#0f172a", width=2),
    ))
    if len(df_teste) > 0:
        fig.add_trace(go.Scatter(
            x=df_teste[date_col],
            y=df_teste[target_col],
            mode="lines+markers",
            name="Teste (real)",
            line=dict(color="#1d4ed8", width=2.4),
            marker=dict(size=5),
        ))
    if overlap_len > 0:
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=shade_start,
            x1=shade_end,
            y0=0,
            y1=1,
            fillcolor="rgba(37, 99, 235, 0.07)",
            line=dict(width=0),
            layer="below",
        )

    metrics_cols = [
        "Label", "Fonte", "Modo", "Variável", "Previsto", "Avaliado_sobre",
        "MAE", "RMSE", "MAPE (%)", "sMAPE (%)", "MedAE", "R2",
        "Coverage (%)", "Tempo (s)", "Lower_q", "Upper_q",
    ]
    metrics_rows: list[list[Any]] = []
    forecasts: dict[str, pd.DataFrame] = {}

    y_hist = df_treino[target_col].dropna().values.astype("float32")

    # Prepara DataFrames de contexto e futuro caso Covariáveis ou Text Steering sejam usados
    def _build_panel_dfs() -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        ctx = pd.DataFrame({
            "item_id": "SERIE_1",
            "timestamp": pd.date_range(end=df_treino[date_col].iloc[-1], periods=len(df_treino), freq="MS"),
            target_col: df_treino[target_col].astype(float).values,
        })
        if not valid_covs:
            return ctx, None

        fut = pd.DataFrame({
            "item_id": "SERIE_1",
            "timestamp": future_index_full,
        })
        # Harmônicos sazonais automáticos + extrapolação linear sem data leakage das covariáveis
        ctx["sin_mes"] = np.sin(2 * np.pi * ctx["timestamp"].dt.month / 12.0)
        ctx["cos_mes"] = np.cos(2 * np.pi * ctx["timestamp"].dt.month / 12.0)
        fut["sin_mes"] = np.sin(2 * np.pi * fut["timestamp"].dt.month / 12.0)
        fut["cos_mes"] = np.cos(2 * np.pi * fut["timestamp"].dt.month / 12.0)

        for cov in valid_covs:
            s_cov = pd.to_numeric(df_treino[cov], errors="coerce").ffill().bfill().values
            ctx[cov] = s_cov
            win = s_cov[-min(24, len(s_cov)):]
            slope, intercept = np.polyfit(np.arange(len(win)), win, deg=1)
            fut[cov] = intercept + slope * np.arange(len(win), len(win) + n_periods)
        return ctx, fut

    ctx_panel_df, fut_panel_df = _build_panel_dfs()

    # DataFrame consolidado de saída
    df_forecast = df.copy()
    last_hist_date = df_forecast[date_col].max()
    extra_dates = [d for d in future_index_full if d > last_hist_date]
    if extra_dates:
        df_extra = pd.DataFrame({date_col: extra_dates})
        for c in df_forecast.columns:
            if c != date_col:
                df_extra[c] = np.nan
        df_forecast = pd.concat([df_forecast, df_extra], ignore_index=True, sort=False)
    if f"{target_col}_real" not in df_forecast.columns:
        df_forecast[f"{target_col}_real"] = df_forecast[target_col]

    # Loop pelos modelos selecionados
    for model_str in models:
        is_online = "/" in model_str
        base_label = model_str.split("/")[-1] if is_online else model_str

        try:
            pipe, fonte = load_chronos_pipeline(
                model_str,
                device=use_device,
                local_base_dir=local_base_dir,
                force_offline=force_offline,
            )
        except Exception as e:
            print(f"[ERRO] Falha ao carregar modelo '{model_str}': {e}")
            metrics_rows.append([
                base_label, ("huggingface" if is_online else "local"), "erro_load",
                target_col, n_periods, overlap_len,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            ])
            continue

        q_levels, lower_q, upper_q = build_quantiles_for_model(
            model_str,
            interval_alpha=interval_alpha,
            quantile_levels=quantile_levels,
        )

        is_c3 = "chronos3" in pipe.__class__.__name__.lower()
        is_c2_or_c3 = is_c3 or ("chronos2" in pipe.__class__.__name__.lower())
        use_text = bool(text_steering and text_steering.get("enabled") and is_c3)
        use_cov = bool(valid_covs and is_c2_or_c3)

        modo_desc = "Zero-Shot Univariado"
        if use_cov and use_text:
            modo_desc = "Covariáveis + Text-Steered"
        elif use_cov:
            modo_desc = f"Covariáveis ({len(valid_covs)})"
        elif use_text:
            modo_desc = "Text-Steered (Chronos-3)"

        try:
            t0 = time.perf_counter()
            if use_cov or use_text:
                ft_obj = None
                if use_text and text_steering is not None:
                    ft_obj = build_local_forecast_texts(
                        cutoff=ctx_panel_df["timestamp"].max(),
                        prediction_length=n_periods,
                        target_variate=target_col,
                        scenario_type=str(text_steering.get("scenario_type", "lasting_shift")),
                        pct_change=float(text_steering.get("pct_change", 8.0)),
                        start_step=int(text_steering.get("start_step", 0)),
                        end_step=text_steering.get("end_step"),
                        ceiling_value=text_steering.get("ceiling_value"),
                        item_id="SERIE_1",
                        freq="MS",
                    )
                pred_df = predict_chronos3_df(
                    pipe,
                    ctx_panel_df,
                    prediction_length=n_periods,
                    target=target_col,
                    future_df=fut_panel_df if use_cov else None,
                    quantile_levels=[lower_q, 0.5, upper_q],
                    text=ft_obj,
                ).sort_values("timestamp")
                p_lo = pred_df[str(lower_q)].values
                p_50 = pred_df["predictions"].values
                p_hi = pred_df[str(upper_q)].values
            else:
                pvals = predict_univariate_quantiles(
                    pipe,
                    y_hist,
                    prediction_length=n_periods,
                    quantile_levels=q_levels,
                    allow_long_horizon=allow_long_horizon,
                )
                p_lo = pvals[:, 0]
                p_50 = pvals[:, q_levels.index(0.5)]
                p_hi = pvals[:, -1]
            infer_time = time.perf_counter() - t0
        except Exception as e:
            print(f"[ERRO] Falha ao prever com '{base_label}': {e}")
            metrics_rows.append([
                base_label, fonte, modo_desc, target_col, n_periods, overlap_len,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, lower_q, upper_q,
            ])
            continue

        df_fc_model = pd.DataFrame({
            date_col: future_index_full,
            f"{target_col}__{base_label}__pL": p_lo,
            f"{target_col}__{base_label}__p50": p_50,
            f"{target_col}__{base_label}__pU": p_hi,
        })
        forecasts[base_label] = df_fc_model

        if overlap_len > 0 and df_teste_used[target_col].notna().any():
            y_true = df_teste_used[target_col].astype("float64").values
            met = compute_forecast_metrics(
                y_true,
                p_50[:overlap_len],
                p_lo[:overlap_len],
                p_hi[:overlap_len],
            )
            mae = met["MAE"]
            rmse = met["RMSE"]
            mape = met["MAPE (%)"]
            smape = met["sMAPE (%)"]
            medae = met["MedAE"]
            r2 = met["R2"]
            cov_pct = met["Coverage (%)"]
        else:
            mae = rmse = mape = smape = medae = r2 = cov_pct = np.nan

        metrics_rows.append([
            base_label, fonte, modo_desc, target_col, n_periods, overlap_len,
            mae, rmse, mape, smape, medae, r2, cov_pct, infer_time, lower_q, upper_q,
        ])

        base_color = get_color_for_label(base_label)
        used_colors[base_label] = base_color

        fig.add_trace(go.Scatter(
            x=df_fc_model[date_col],
            y=df_fc_model[f"{target_col}__{base_label}__p50"],
            mode="lines",
            name=f"P50 — {base_label} ({modo_desc})",
            line=dict(width=2.3, color=base_color),
        ))
        fig.add_trace(go.Scatter(
            x=np.concatenate([df_fc_model[date_col], df_fc_model[date_col][::-1]]),
            y=np.concatenate([
                df_fc_model[f"{target_col}__{base_label}__pU"],
                df_fc_model[f"{target_col}__{base_label}__pL"][::-1],
            ]),
            fill="toself",
            name=f"Intervalo [{lower_q:g}–{upper_q:g}] — {base_label}",
            line=dict(width=0),
            fillcolor=base_color,
            opacity=0.18,
        ))

        df_forecast = df_forecast.merge(df_fc_model, on=date_col, how="left")

    metrics_df = pd.DataFrame(metrics_rows, columns=metrics_cols)

    # Ensemble opcional
    if ensemble is not None and len(forecasts) > 0:
        method = ensemble.get("method", "mean")
        weights = ensemble.get("weights", {})
        models_for_ens = ensemble.get("models", list(forecasts.keys()))

        cols_pL = [f"{target_col}__{m}__pL" for m in models_for_ens if f"{target_col}__{m}__pL" in df_forecast.columns]
        cols_p50 = [f"{target_col}__{m}__p50" for m in models_for_ens if f"{target_col}__{m}__p50" in df_forecast.columns]
        cols_pU = [f"{target_col}__{m}__pU" for m in models_for_ens if f"{target_col}__{m}__pU" in df_forecast.columns]

        def combine(cols: list[str], qname: str) -> None:
            if not cols:
                return
            if method == "median":
                df_forecast[f"{target_col}__ensemble__{qname}"] = df_forecast[cols].median(axis=1)
            elif method == "weighted":
                ws = np.array([weights.get(c.split("__")[1], 0.0) for c in cols], dtype="float64")
                if ws.sum() <= 0:
                    df_forecast[f"{target_col}__ensemble__{qname}"] = df_forecast[cols].mean(axis=1)
                else:
                    ws = ws / ws.sum()
                    df_forecast[f"{target_col}__ensemble__{qname}"] = (df_forecast[cols].values * ws).sum(axis=1)
            else:
                df_forecast[f"{target_col}__ensemble__{qname}"] = df_forecast[cols].mean(axis=1)

        combine(cols_pL, "pL")
        combine(cols_p50, "p50")
        combine(cols_pU, "pU")

        ens_col = f"{target_col}__ensemble__p50"
        if ens_col in df_forecast.columns:
            ens_sub = df_forecast[df_forecast[ens_col].notna()].copy()
            fig.add_trace(go.Scatter(
                x=ens_sub[date_col],
                y=ens_sub[ens_col],
                mode="lines",
                name=f"P50 — Ensemble ({method})",
                line=dict(width=3, color="#111827", dash="dash"),
            ))

            if overlap_len > 0 and df_teste_used[target_col].notna().any():
                y_true = df_teste_used[target_col].astype("float64").values
                ens_eval = ens_sub.iloc[:overlap_len]
                met_ens = compute_forecast_metrics(
                    y_true,
                    ens_eval[ens_col].values,
                    ens_eval[f"{target_col}__ensemble__pL"].values,
                    ens_eval[f"{target_col}__ensemble__pU"].values,
                )
                ens_row = pd.DataFrame([[
                    f"ensemble ({method})", "combinado", "Ensemble Multi-Modelo",
                    target_col, n_periods, overlap_len,
                    met_ens["MAE"], met_ens["RMSE"], met_ens["MAPE (%)"], met_ens["sMAPE (%)"],
                    met_ens["MedAE"], met_ens["R2"], met_ens["Coverage (%)"],
                    float(metrics_df["Tempo (s)"].dropna().sum()),
                    metrics_df["Lower_q"].dropna().min() if not metrics_df.empty else np.nan,
                    metrics_df["Upper_q"].dropna().max() if not metrics_df.empty else np.nan,
                ]], columns=metrics_cols)
                metrics_df = pd.concat([metrics_df, ens_row], ignore_index=True)

    title_extra = f" | Backtest sombreado: {shade_start.date()} → {shade_end.date()}" if overlap_len > 0 else ""
    fig.update_layout(
        title=f"Amazon Chronos Forecast ({target_col}) — {len(models)} modelo(s) | Horizonte: {n_periods} meses{title_extra}",
        template="plotly_white",
        xaxis_title="Data",
        yaxis_title=target_col,
        height=680,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=40, t=95, b=60),
    )

    return fig, metrics_df, forecasts, df_treino, df_teste, df_forecast


def compute_chronos3_window_summary(
    df_treino: pd.DataFrame,
    df_teste: pd.DataFrame,
    models: list[str],
    date_col: str,
    target_col: str,
    n_periods: int,
    device: str = "cpu",
    local_base_dir: Optional[str] = None,
    force_offline: bool = False,
) -> pd.DataFrame:
    """
    Calcula a Agregação Direta de Janela exclusiva do Chronos-3 (`SUM` e `MAX`)
    para todos os modelos `chronos-3-*` selecionados.
    """
    c3_models = [m for m in models if "chronos-3" in m.lower() or "chronos_3" in m.lower()]
    if not c3_models:
        return pd.DataFrame()

    ctx_df = pd.DataFrame({
        "item_id": "SERIE_1",
        "timestamp": pd.date_range(end=df_treino[date_col].iloc[-1], periods=len(df_treino), freq="MS"),
        target_col: df_treino[target_col].astype(float).values,
    })

    has_full_test = len(df_teste) >= n_periods and df_teste[target_col].iloc[:n_periods].notna().all()
    real_sum = float(df_teste[target_col].iloc[:n_periods].sum()) if has_full_test else np.nan
    real_max = float(df_teste[target_col].iloc[:n_periods].max()) if has_full_test else np.nan

    rows = []
    for m_str in c3_models:
        lbl = m_str.split("/")[-1] if "/" in m_str else m_str
        pipe, _ = load_chronos_pipeline(m_str, device=device, local_base_dir=local_base_dir, force_offline=force_offline)
        sum_df = predict_chronos3_aggregation(pipe, ctx_df, n_periods, target_col, aggregation="sum")
        max_df = predict_chronos3_aggregation(pipe, ctx_df, n_periods, target_col, aggregation="max")

        s_p10, s_p50, s_p90 = float(sum_df["0.1"].iloc[0]), float(sum_df["predictions"].iloc[0]), float(sum_df["0.9"].iloc[0])
        m_p10, m_p50, m_p90 = float(max_df["0.1"].iloc[0]), float(max_df["predictions"].iloc[0]), float(max_df["0.9"].iloc[0])

        rows.append({
            "Modelo Chronos-3": lbl,
            "Horizonte (meses)": n_periods,
            "SUM P10": s_p10,
            "SUM P50 (Acumulado)": s_p50,
            "SUM P90": s_p90,
            "SUM Real": real_sum,
            "Erro SUM (%)": (abs(s_p50 - real_sum) / abs(real_sum) * 100.0) if pd.notna(real_sum) and real_sum != 0 else np.nan,
            "MAX P10": m_p10,
            "MAX P50 (Pico)": m_p50,
            "MAX P90": m_p90,
            "MAX Real": real_max,
            "Erro MAX (%)": (abs(m_p50 - real_max) / abs(real_max) * 100.0) if pd.notna(real_max) and real_max != 0 else np.nan,
        })
    return pd.DataFrame(rows)


# =========================================
# STREAMLIT UI
# =========================================
def render_streamlit_app() -> None:
    st.set_page_config(page_title="Amazon Chronos-3 Forecast Studio", layout="wide")

    st.markdown(
        """
<div align="center">
  <img src="https://raw.githubusercontent.com/amazon-science/chronos-forecasting/main/figures/chronos-logo.png" width="24%">
</div>
""",
        unsafe_allow_html=True,
    )
    st.title("⚡ Amazon Chronos Forecast Studio — Chronos-3, Chronos-2, Bolt & T5")
    st.caption(
        "Suporte completo ao **Amazon Chronos-3 (Dezembro/2026)**: 103 quantis calibrados, "
        "Covariáveis (`predict_df`), Agregação Direta de Janela (`SUM`/`MAX`) e *Text-Steered Forecasting*."
    )

    tab_app, tab_help = st.tabs(["🚀 Laboratório de Previsão", "❓ Guia Técnico & Autoria"])
    with tab_help:
        st.markdown(HELP_MD, unsafe_allow_html=True)

    with tab_app:
        with st.sidebar:
            st.markdown("**Autor:** Dr. Silvio da Rosa Paula  \n**GitHub:** https://silviopaula.github.io/")
            st.markdown("---")
            st.header("1. Dados & Horizonte")

            up = st.file_uploader(
                "Envie um CSV/Excel (opcional — vazio usa base oficial EPE)",
                type=["csv", "xlsx", "xls"],
            )

            test_periods = st.number_input("Período de backtest/teste (meses)", min_value=1, max_value=60, value=12, step=1)
            n_periods = st.number_input("Horizonte de previsão (meses)", min_value=1, max_value=240, value=36, step=1)

            dev_choice = st.selectbox("Dispositivo", options=["auto", "cpu", "cuda"], index=0)
            device = (
                "cuda"
                if (dev_choice == "auto" and torch.cuda.is_available())
                else (dev_choice if dev_choice != "auto" else "cpu")
            )
            st.caption(f"CUDA disponível: **{torch.cuda.is_available()}** · Em uso: **{device}**")

            force_offline = st.checkbox("Modo estritamente OFFLINE", value=False)
            local_base_dir = str(PROJECT_ROOT / "Models_cronos_amazon" / "cronos")
            if force_offline:
                local_base_dir = st.text_input(
                    "Diretório raiz de modelos locais (opcional)",
                    value=local_base_dir if Path(local_base_dir).exists() else "",
                )

            st.subheader("2. Modelos (4 Gerações)")
            online_models = [
                # 4ª Geração — Chronos-3 (04/12/2026)
                "amazon/chronos-3-tiny",
                "amazon/chronos-3-mini",
                "amazon/chronos-3-small",
                "amazon/chronos-3-base",
                "amazon/chronos-3-large",
                # 3ª Geração — Chronos-2
                "amazon/chronos-2",
                # 2ª Geração — Chronos-Bolt
                "amazon/chronos-bolt-tiny",
                "amazon/chronos-bolt-mini",
                "amazon/chronos-bolt-small",
                "amazon/chronos-bolt-base",
                # 1ª Geração — Chronos-T5
                "amazon/chronos-t5-tiny",
                "amazon/chronos-t5-mini",
                "amazon/chronos-t5-small",
                "amazon/chronos-t5-base",
                "amazon/chronos-t5-large",
            ]
            default_sel = ["amazon/chronos-3-small", "amazon/chronos-bolt-small"]
            selected_models = st.multiselect("Modelos para comparar", options=online_models, default=default_sel)

            st.subheader("3. Quantis / Incerteza")
            q_mode = st.radio(
                "Modo de intervalo",
                options=["Usar interval_alpha (ex.: 80%, 95%, 99%)", "Listar quantile_levels"],
                index=0,
            )
            quantile_levels = None
            interval_alpha = 0.80
            if q_mode.startswith("Usar"):
                interval_alpha = st.slider(
                    "Nível de cobertura (Chronos-3 suporta até 0.998!)",
                    min_value=0.50,
                    max_value=0.99,
                    value=0.80,
                    step=0.01,
                )
            else:
                q_text = st.text_input("quantile_levels (ex.: 0.05,0.5,0.95)", value="0.1,0.5,0.9")
                try:
                    quantile_levels = sorted(set(float(x.strip()) for x in q_text.split(",") if x.strip()))
                except Exception:
                    st.warning("Formato inválido de quantis. Usando interval_alpha=0.80.")
                    quantile_levels = None

            st.subheader("4. ✨ Recursos Chronos-3")
            enable_agg = st.checkbox("Calcular Agregação Direta de Janela (SUM e MAX)", value=True)
            enable_text = st.checkbox("Ativar Text-Steered Forecasting (Chronos-3)", value=False)
            text_cfg: Optional[dict[str, Any]] = None
            if enable_text:
                sc_label = st.selectbox(
                    "Tipo de cenário qualitativo",
                    options=[
                        "temporary_shift — Choque Sazonal Temporário (ex.: Onda de Calor)",
                        "lasting_shift — Mudança Permanente de Patamar",
                        "mean_trend — Aceleração / Desaceleração de Tendência",
                        "ceiling — Teto Físico de Capacidade",
                    ],
                )
                sc_code = sc_label.split(" — ")[0]
                pct_val = 0.0
                ceil_val = None
                s_step = int(st.number_input("Passo inicial (0 = 1º mês previsto)", min_value=0, max_value=max(0, int(n_periods) - 1), value=0))
                e_step = None
                if sc_code == "ceiling":
                    ceil_val = float(st.number_input("Valor do teto máximo (na escala da variável)", value=52000.0))
                else:
                    pct_val = float(st.slider("Intensidade do choque (%)", min_value=-30.0, max_value=30.0, value=8.0, step=1.0))
                    if sc_code in ("temporary_shift", "mean_trend"):
                        e_step = int(st.number_input("Passo final (inclusive)", min_value=s_step, max_value=max(s_step, int(n_periods) - 1), value=min(int(n_periods) - 1, s_step + 3)))
                text_cfg = {
                    "enabled": True,
                    "scenario_type": sc_code,
                    "pct_change": pct_val,
                    "start_step": s_step,
                    "end_step": e_step,
                    "ceiling_value": ceil_val,
                }

            st.subheader("5. Ensemble & Opções")
            use_ens = st.checkbox("Ativar Ensemble", value=True)
            ensemble_dict = None
            if use_ens and len(selected_models) >= 1:
                method = st.selectbox("Método do Ensemble", options=["mean", "median", "weighted"], index=0)
                ens_models = st.multiselect("Modelos no Ensemble", options=selected_models, default=selected_models)
                weights_map = {}
                if method == "weighted":
                    for m in ens_models:
                        short_m = m.split("/")[-1]
                        weights_map[short_m] = float(
                            st.number_input(f"Peso — {short_m}", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
                        )
                ensemble_dict = {
                    "method": method,
                    "models": [m.split("/")[-1] for m in ens_models],
                    "weights": weights_map,
                }

            random_seed = st.number_input("Random seed", min_value=0, max_value=999999, value=123, step=1)
            allow_long_horizon = st.checkbox("Permitir horizonte longo (>64) em blocos p/ Bolt/T5", value=True)

        # Carregamento do dataset (prioriza arquivo local instantâneo antes da URL remota)
        local_demo_path = PROJECT_ROOT / "dados" / "consumo_energia_pronto.xlsx"
        demo_url = "https://github.com/silviopaula/ciencia-dados-portifolio/raw/refs/heads/main/previsao-energia-ia-chronos-amazon/dados/consumo_energia_pronto.xlsx"

        if up is None:
            try:
                if local_demo_path.is_file():
                    df = pd.read_excel(local_demo_path)
                else:
                    df = pd.read_excel(demo_url)
                st.info(
                    f"Dataset oficial pré-carregado: **Consumo Mensal de Energia Elétrica do Brasil (EPE)** — "
                    f"`{df.shape[0]}` meses × `{df.shape[1]}` colunas."
                )
            except Exception as e:
                st.error(f"Falha ao carregar dataset demo: {e}")
                st.stop()
        else:
            try:
                df = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
                st.success(f"Arquivo carregado: `{up.name}` ({df.shape[0]} linhas × {df.shape[1]} colunas)")
            except Exception as e:
                st.error(f"Erro ao ler arquivo enviado: {e}")
                st.stop()

        with st.expander("🔍 Prévia da base de dados", expanded=False):
            st.dataframe(df.head(15), use_container_width=True)

        all_cols = list(df.columns)
        default_date = "Data" if "Data" in all_cols else next(
            (c for c in all_cols if c.lower() in ["data", "date", "timestamp", "time"]),
            all_cols[0],
        )
        default_target = "ec_total_BR" if "ec_total_BR" in all_cols else next(
            (c for c in all_cols if c.lower() in ["target", "valor", "y", "consumo"]),
            all_cols[-1],
        )

        col1, col2, col3 = st.columns([1, 1, 1.4])
        with col1:
            date_col = st.selectbox("Coluna de data (`date_col`)", options=all_cols, index=all_cols.index(default_date))
        with col2:
            target_col = st.selectbox("Série alvo (`target_col`)", options=all_cols, index=all_cols.index(default_target))
        with col3:
            cov_candidates = [c for c in all_cols if c not in (date_col, target_col)]
            covariate_cols = st.multiselect(
                "Covariáveis opcionais p/ Chronos-3 & Chronos-2 (`predict_df`)",
                options=cov_candidates,
                default=[],
            )

        run = st.button("▶️ Executar Previsão com Amazon Chronos", type="primary", use_container_width=True)

        if run:
            if not selected_models:
                st.warning("Selecione pelo menos um modelo na barra lateral.")
                st.stop()

            with st.spinner("Executando pipelines fundacionais Amazon Chronos..."):
                fig, met_df, _, df_treino, df_teste, df_forecast = function_chronos_forecast(
                    df=df,
                    models=selected_models,
                    target_col=target_col,
                    test_periods=int(test_periods),
                    n_periods=int(n_periods),
                    device=device,
                    force_offline=force_offline,
                    date_col=date_col,
                    interval_alpha=float(interval_alpha),
                    quantile_levels=quantile_levels,
                    local_base_dir=local_base_dir if local_base_dir else None,
                    random_seed=int(random_seed),
                    allow_long_horizon=allow_long_horizon,
                    ensemble=ensemble_dict,
                    covariate_cols=covariate_cols,
                    text_steering=text_cfg,
                )

                agg_summary_df = pd.DataFrame()
                if enable_agg:
                    try:
                        agg_summary_df = compute_chronos3_window_summary(
                            df_treino=df_treino,
                            df_teste=df_teste,
                            models=selected_models,
                            date_col=date_col,
                            target_col=target_col,
                            n_periods=min(int(n_periods), int(test_periods)) if int(n_periods) >= int(test_periods) else int(n_periods),
                            device=device,
                            local_base_dir=local_base_dir if local_base_dir else None,
                            force_offline=force_offline,
                        )
                    except Exception as agg_err:
                        st.warning(f"Agregação de janela ignorada: {agg_err}")

            st.subheader("📈 Curvas Históricas e Projeções Probabilísticas")
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")

            st.subheader("🏆 Métricas Out-of-Sample (Período de Backtest)")
            st.dataframe(met_df, use_container_width=True)

            if not agg_summary_df.empty:
                st.subheader("⚡ Agregação Direta de Janela Chronos-3 (`SUM` Acumulado & `MAX` Pico)")
                st.dataframe(agg_summary_df, use_container_width=True)

            st.subheader("📋 Tabela Consolidada de Projeções (Últimos 24 registros)")
            st.dataframe(df_forecast.tail(24), use_container_width=True)

            buffer = io.BytesIO()
            engine_name = "xlsxwriter"
            try:
                import xlsxwriter  # noqa: F401
            except ModuleNotFoundError:
                engine_name = "openpyxl"

            with pd.ExcelWriter(buffer, engine=engine_name) as xw:
                df_treino.to_excel(xw, "treino", index=False)
                df_teste.to_excel(xw, "teste", index=False)
                met_df.to_excel(xw, "metricas", index=False)
                if not agg_summary_df.empty:
                    agg_summary_df.to_excel(xw, "agregacao_chronos3", index=False)
                df_forecast.to_excel(xw, "forecast", index=False)

            st.download_button(
                label="📥 Baixar Relatório Excel Completo (Treino / Teste / Métricas / Agregação / Forecast)",
                data=buffer.getvalue(),
                file_name="chronos3_forecast_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )


def _is_running_in_streamlit() -> bool:
    try:
        return bool(st.runtime.exists())
    except Exception:
        return False


if _is_running_in_streamlit():
    render_streamlit_app()
