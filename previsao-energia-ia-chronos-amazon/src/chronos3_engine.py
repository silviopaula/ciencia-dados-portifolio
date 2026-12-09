"""
chronos3_engine.py
--------------------------------------------------------------------------------------
Motor modular unificado para previsão de séries temporais com as 4 gerações do
Amazon Chronos (chronos-forecasting >= 3.0.0):
  1. Chronos-T5   (1ª geração, 2024) — Autoregressivo tokenizado (tensores 2-D)
  2. Chronos-Bolt (2ª geração, 2024) — Patching multi-step direto (tensores 2-D, quantis [0.1..0.9])
  3. Chronos-2    (3ª geração, 2025) — Multivariado & Covariáveis (tensores 3-D, predict_df)
  4. Chronos-3    (4ª geração, Dez/2026) — Contexto 32K, 103 quantis [0.001..0.999],
                                           Multivariado/Covariáveis, Agregação Direta de Janela
                                           (sum/max/min) e Text-Steered Forecasting (ForecastTexts).

Autor: Dr. Silvio da Rosa Paula
--------------------------------------------------------------------------------------
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    from chronos import Chronos2Pipeline, Chronos3Pipeline
except ImportError:  # Compatibilidade retroativa caso chronos < 3.0
    Chronos2Pipeline = ()  # type: ignore[assignment]
    Chronos3Pipeline = ()  # type: ignore[assignment]

try:
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    HAS_CHRONOS3_TEXT = True
except ImportError:
    HAS_CHRONOS3_TEXT = False


# Catálogo oficial das 4 gerações do Amazon Chronos
CHRONOS_MODEL_CATALOG: list[dict[str, Any]] = [
    # 4ª Geração — Chronos-3 (Dezembro/2026)
    {"hf_id": "amazon/chronos-3-tiny", "family": "Chronos-3 (4ª Ger.)", "params_m": 24.7, "generation": 4},
    {"hf_id": "amazon/chronos-3-mini", "family": "Chronos-3 (4ª Ger.)", "params_m": 46.4, "generation": 4},
    {"hf_id": "amazon/chronos-3-small", "family": "Chronos-3 (4ª Ger.)", "params_m": 155.6, "generation": 4},
    {"hf_id": "amazon/chronos-3-base", "family": "Chronos-3 (4ª Ger.)", "params_m": 473.4, "generation": 4},
    {"hf_id": "amazon/chronos-3-large", "family": "Chronos-3 (4ª Ger.)", "params_m": 1180.0, "generation": 4},
    # 3ª Geração — Chronos-2 (2025)
    {"hf_id": "amazon/chronos-2", "family": "Chronos-2 (3ª Ger.)", "params_m": 119.5, "generation": 3},
    # 2ª Geração — Chronos-Bolt (2024)
    {"hf_id": "amazon/chronos-bolt-tiny", "family": "Chronos-Bolt (2ª Ger.)", "params_m": 9.0, "generation": 2},
    {"hf_id": "amazon/chronos-bolt-mini", "family": "Chronos-Bolt (2ª Ger.)", "params_m": 21.0, "generation": 2},
    {"hf_id": "amazon/chronos-bolt-small", "family": "Chronos-Bolt (2ª Ger.)", "params_m": 48.0, "generation": 2},
    {"hf_id": "amazon/chronos-bolt-base", "family": "Chronos-Bolt (2ª Ger.)", "params_m": 205.0, "generation": 2},
    # 1ª Geração — Chronos-T5 (2024)
    {"hf_id": "amazon/chronos-t5-tiny", "family": "Chronos-T5 (1ª Ger.)", "params_m": 8.0, "generation": 1},
    {"hf_id": "amazon/chronos-t5-mini", "family": "Chronos-T5 (1ª Ger.)", "params_m": 20.0, "generation": 1},
    {"hf_id": "amazon/chronos-t5-small", "family": "Chronos-T5 (1ª Ger.)", "params_m": 46.0, "generation": 1},
    {"hf_id": "amazon/chronos-t5-base", "family": "Chronos-T5 (1ª Ger.)", "params_m": 200.0, "generation": 1},
    {"hf_id": "amazon/chronos-t5-large", "family": "Chronos-T5 (1ª Ger.)", "params_m": 710.0, "generation": 1},
]


def has_complete_local_weights(model_dir: str | Path) -> bool:
    """
    Verifica se um diretório local possui tanto config.json quanto os pesos binários
    completos (model.safetensors ou pytorch_model.bin). Evita falhas quando pastas
    locais contêm apenas metadados sem o arquivo safetensors.
    """
    p = Path(model_dir)
    if not (p.is_dir() and (p / "config.json").is_file()):
        return False
    weight_candidates = [
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]
    return any((p / w).is_file() for w in weight_candidates)


def load_chronos_pipeline(
    model_str: str,
    device: str = "cpu",
    local_base_dir: Optional[str | Path] = None,
    force_offline: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[BaseChronosPipeline, str]:
    """
    Carrega qualquer variante das 4 gerações do Chronos (T5, Bolt, Chronos-2 ou Chronos-3),
    priorizando pesos locais completos se disponíveis e recorrendo ao Hugging Face Hub
    automaticamente quando `force_offline=False`.

    Retorna:
        (pipeline, fonte) onde fonte é 'local' ou 'huggingface'.
    """
    use_device = "cuda" if (device.lower() == "cuda" and torch.cuda.is_available()) else "cpu"
    is_online_name = "/" in model_str
    local_folder_name = model_str.replace("/", "_") if is_online_name else model_str

    # 1) Tenta carregar de pasta local caso exista com pesos completos (model.safetensors)
    if local_base_dir:
        candidate_dir = Path(local_base_dir) / local_folder_name
        if has_complete_local_weights(candidate_dir):
            pipe = BaseChronosPipeline.from_pretrained(
                str(candidate_dir),
                local_files_only=True,
                device_map=use_device,
                dtype=dtype,
            )
            return pipe, "local"
        if force_offline and not is_online_name:
            raise FileNotFoundError(
                f"Pesos completos ('model.safetensors') não encontrados na pasta local: {candidate_dir}"
            )

    if not is_online_name and force_offline:
        raise ValueError(
            f"Modelo offline '{model_str}' solicitado sem 'local_base_dir' válido com model.safetensors."
        )

    # 2) Fallback / Carregamento via Hugging Face Hub (ou cache local do HF Hub)
    hf_id = model_str if is_online_name else model_str.replace("amazon_", "amazon/", 1)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    pipe = BaseChronosPipeline.from_pretrained(
        hf_id,
        local_files_only=force_offline,
        device_map=use_device,
        dtype=dtype,
    )
    return pipe, "huggingface"


def is_3d_tensor_pipeline(pipe: Any) -> bool:
    """
    Chronos-2 e Chronos-3 operam sobre tensores 3-D `(n_series, n_variates, history_length)`
    e retornam listas de tensores `(n_variates, prediction_length, n_quantiles)`.
    Chronos-T5 e Chronos-Bolt operam sobre tensores 2-D `(n_series, history_length)`.
    """
    if Chronos2Pipeline and isinstance(pipe, Chronos2Pipeline):
        return True
    if Chronos3Pipeline and isinstance(pipe, Chronos3Pipeline):
        return True
    cls_name = pipe.__class__.__name__.lower()
    return ("chronos2" in cls_name) or ("chronos3" in cls_name)


def build_quantiles_for_model(
    model_id: str,
    interval_alpha: float = 0.80,
    quantile_levels: Optional[list[float]] = None,
) -> tuple[list[float], float, float]:
    """
    Constrói e valida os quantis solicitados conforme a geração do modelo:
      - Chronos-Bolt suporta nativamente quantis em [0.1, 0.9].
      - Chronos-3 suporta 103 quantis calibrados de [0.001 a 0.999] (caudas extremas!).
      - Chronos-2 suporta [0.01 a 0.99].
    Garante sempre que a mediana (0.5) esteja presente.
    """
    if quantile_levels:
        q_sorted = sorted(set(round(float(q), 4) for q in quantile_levels))
    else:
        lo = round((1.0 - float(interval_alpha)) / 2.0, 4)
        hi = round(1.0 - lo, 4)
        q_sorted = [lo, 0.5, hi]

    if 0.5 not in q_sorted:
        q_sorted = sorted(set(q_sorted + [0.5]))

    mid_lower = model_id.lower()
    if "bolt" in mid_lower:
        clipped = sorted(set(max(0.1, min(0.9, q)) for q in q_sorted))
        if 0.5 not in clipped:
            clipped = sorted(set(clipped + [0.5]))
        if clipped[0] >= 0.5:
            clipped = [0.1] + clipped
        if clipped[-1] <= 0.5:
            clipped = clipped + [0.9]
        q_sorted = clipped
    elif "chronos-2" in mid_lower or "chronos_2" in mid_lower:
        q_sorted = sorted(set(max(0.01, min(0.99, q)) for q in q_sorted))
        if 0.5 not in q_sorted:
            q_sorted = sorted(set(q_sorted + [0.5]))
    else:
        q_sorted = sorted(set(max(0.001, min(0.999, q)) for q in q_sorted))
        if 0.5 not in q_sorted:
            q_sorted = sorted(set(q_sorted + [0.5]))

    return q_sorted, q_sorted[0], q_sorted[-1]


def _call_single_step_quantiles(
    pipe: Any,
    y_1d: np.ndarray | torch.Tensor,
    prediction_length: int,
    quantile_levels: list[float],
) -> np.ndarray:
    """
    Executa `pipe.predict_quantiles` tratando automaticamente a diferença de dimensionalidade
    entre Chronos-T5/Bolt (2-D) e Chronos-2/Chronos-3 (3-D), devolvendo sempre um array NumPy
    com formato `(prediction_length, len(quantile_levels))`.
    """
    if isinstance(y_1d, np.ndarray):
        t_1d = torch.from_numpy(y_1d.astype(np.float32))
    else:
        t_1d = y_1d.detach().cpu().to(torch.float32).reshape(-1)

    use_3d = is_3d_tensor_pipeline(pipe)
    ctx_tensor = t_1d.view(1, 1, -1) if use_3d else t_1d.view(1, -1)

    sig = inspect.signature(pipe.predict_quantiles)
    if "inputs" in sig.parameters:
        qs, _ = pipe.predict_quantiles(
            inputs=ctx_tensor,
            prediction_length=int(prediction_length),
            quantile_levels=quantile_levels,
        )
    else:
        qs, _ = pipe.predict_quantiles(
            context=ctx_tensor,
            prediction_length=int(prediction_length),
            quantile_levels=quantile_levels,
        )

    first = qs[0].detach().cpu().numpy()
    # Chronos-2 / Chronos-3 retornam (n_variates=1, pred_len, n_quantiles)
    if first.ndim == 3:
        return first[0]
    return first


def predict_univariate_quantiles(
    pipe: Any,
    y_hist: np.ndarray,
    prediction_length: int,
    quantile_levels: list[float],
    allow_long_horizon: bool = True,
) -> np.ndarray:
    """
    Projeta `prediction_length` passos univariados para qualquer geração do Chronos:
      - Chronos-2 e Chronos-3 suportam horizontes longos nativamente (até 1.024 passos)
        sem precisar concatenar blocos de 64 passos.
      - Chronos-Bolt e Chronos-T5 possuem janela nativa de 64 passos, utilizando blocos
        autoregressivos na mediana (P50) quando `prediction_length > 64`.

    Retorna:
        np.ndarray de shape `(prediction_length, len(quantile_levels))`.
    """
    max_native_horizon = getattr(pipe, "model_prediction_length", 64)
    if is_3d_tensor_pipeline(pipe):
        max_native_horizon = max(int(max_native_horizon), 1024)

    if (not allow_long_horizon) or (prediction_length <= max_native_horizon):
        return _call_single_step_quantiles(pipe, y_hist, prediction_length, quantile_levels)

    remaining = int(prediction_length)
    y_ctx = np.asarray(y_hist, dtype=np.float32).reshape(-1).copy()
    p50_idx = quantile_levels.index(0.5)
    blocks: list[np.ndarray] = []

    while remaining > 0:
        step = min(int(max_native_horizon), remaining)
        block = _call_single_step_quantiles(pipe, y_ctx, step, quantile_levels)
        blocks.append(block)
        y_ctx = np.concatenate([y_ctx, block[:, p50_idx].astype(np.float32)])
        remaining -= step

    return np.concatenate(blocks, axis=0)


def predict_chronos3_df(
    pipe: Any,
    context_df: pd.DataFrame,
    prediction_length: int,
    target: str | list[str],
    future_df: Optional[pd.DataFrame] = None,
    quantile_levels: Optional[list[float]] = None,
    id_column: str = "item_id",
    timestamp_column: str = "timestamp",
    trend_differencing: Optional[bool] = None,
    text: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Interface de alto nível para Chronos-2 e Chronos-3 (`predict_df`) com suporte a:
      - Previsão Multivariada Conjunta (`target=[col1, col2, ...]`)
      - Covariáveis Conhecidas no Futuro (`future_df`)
      - Text-Steered Forecasting (`text=ForecastTexts`, exclusivo do Chronos-3)
      - Trend Differencing (`trend_differencing=True`, exclusivo do Chronos-3)
    """
    if not hasattr(pipe, "predict_df"):
        raise TypeError(f"O pipeline '{pipe.__class__.__name__}' não suporta predict_df (requer Chronos-2 ou Chronos-3).")

    q_levels = quantile_levels or [0.1, 0.5, 0.9]
    kwargs: dict[str, Any] = {
        "prediction_length": int(prediction_length),
        "quantile_levels": q_levels,
        "id_column": id_column,
        "timestamp_column": timestamp_column,
        "target": target,
    }
    if future_df is not None:
        kwargs["future_df"] = future_df

    sig = inspect.signature(pipe.predict_df)
    if trend_differencing is not None and "trend_differencing" in sig.parameters:
        kwargs["trend_differencing"] = trend_differencing
    if text is not None and "text" in sig.parameters:
        kwargs["text"] = text

    return pipe.predict_df(context_df, **kwargs)


def predict_chronos3_aggregation(
    pipe: Any,
    context_df: pd.DataFrame,
    prediction_length: int,
    target: str,
    aggregation: str = "sum",
    future_df: Optional[pd.DataFrame] = None,
    quantile_levels: Optional[list[float]] = None,
    id_column: str = "item_id",
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """
    Executa a Agregação Direta de Janela nativa do Chronos-3 (`aggregation='sum'|'max'|'min'`),
    estimando a distribuição probabilística conjunta do acumulado ou pico do horizonte
    (sem somar quantis marginais mês a mês, o que superestimaria a variância).
    """
    sig = inspect.signature(pipe.predict_df)
    if "aggregation" not in sig.parameters:
        raise TypeError(f"O modelo '{pipe.__class__.__name__}' não suporta agregação nativa de janela (exclusivo Chronos-3).")

    q_levels = quantile_levels or [0.1, 0.5, 0.9]
    return pipe.predict_df(
        context_df,
        future_df=future_df,
        prediction_length=int(prediction_length),
        quantile_levels=q_levels,
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        aggregation=aggregation,
    )


def build_local_forecast_texts(
    cutoff: pd.Timestamp,
    prediction_length: int,
    target_variate: str,
    scenario_type: str = "lasting_shift",
    pct_change: float = 8.0,
    start_step: int = 0,
    end_step: Optional[int] = None,
    ceiling_value: Optional[float] = None,
    item_id: str = "BR",
    freq: str = "MS",
) -> Any:
    """
    Constrói localmente um objeto `ForecastTexts` compatível com o vocabulário canônico `v1`
    do Chronos-3 (`Qwen/Qwen3-Embedding-0.6B`), permitindo Text-Steered Forecasting 100% local
    em Python (sem necessidade de chave paga do AWS Bedrock!).

    Tipos de cenário suportados (`scenario_type`):
      - 'lasting_shift'   : Mudança permanente de patamar (+P% ou -P%) a partir do passo `start_step`.
      - 'temporary_shift' : Choque temporário (ex.: Onda de Calor El Niño ou racionamento sazonal)
                            entre `start_step` e `end_step` (inclusive), retornando à base depois.
      - 'mean_trend'      : Aceleração ou desaceleração gradual da tendência secular ao longo da janela.
      - 'ceiling'         : Teto físico / restrição de capacidade máxima (`ceiling_value`).
    """
    if not HAS_CHRONOS3_TEXT:
        raise RuntimeError("Módulo 'chronos.chronos3.text' indisponível. Verifique chronos-forecasting>=3.0.0.")

    h = int(prediction_length)
    s0 = max(0, min(h - 1, int(start_step)))
    s1 = h - 1 if end_step is None else max(s0, min(h - 1, int(end_step)))
    abs_pct = abs(float(pct_change))
    direction_shift = "positive" if pct_change >= 0 else "negative"

    if scenario_type == "lasting_shift":
        sentence = (
            f"a lasting {direction_shift} level shift, occurring at {s0} steps into the forecast window, "
            f"settling at a new baseline going forward, with a height about {abs_pct:g}% of its recent level."
        )
        stmt = Statement(
            sentence=sentence,
            type="level_shift",
            variate=target_variate,
            episodes=((s0, h - 1),),
        )
    elif scenario_type == "temporary_shift":
        return_step = min(h, s1 + 1)
        sentence = (
            f"a temporary {direction_shift} level shift, occurring at {s0} steps into the forecast window, "
            f"returning to the previous baseline {return_step} steps into the forecast window, "
            f"with a height about {abs_pct:g}% of its recent level."
        )
        stmt = Statement(
            sentence=sentence,
            type="level_shift",
            variate=target_variate,
            episodes=((s0, s1),),
        )
    elif scenario_type == "mean_trend":
        drift_dir = "rising" if pct_change >= 0 else "falling"
        rel_dir = "above" if pct_change >= 0 else "below"
        duration = max(1, s1 - s0 + 1)
        sentence = (
            f"a {drift_dir} drift in the mean, starting {s0} steps into the forecast window, "
            f"at a steady rate, ending about {abs_pct:g}% of its recent level {rel_dir} its start after {duration} steps."
        )
        stmt = Statement(
            sentence=sentence,
            type="mean_trend",
            variate=target_variate,
            episodes=((s0, s1),),
        )
    elif scenario_type == "ceiling":
        if ceiling_value is None:
            raise ValueError("Informe 'ceiling_value' para scenario_type='ceiling'.")
        sentence = (
            f"a ceiling caps the values, starting {s0} steps into the forecast window, "
            f"holding through the end of the forecast window, at a level about {float(ceiling_value):g}."
        )
        stmt = Statement(
            sentence=sentence,
            type="censor",
            variate=target_variate,
            episodes=((s0, h - 1),),
            ceiling=float(ceiling_value),
        )
    else:
        raise ValueError(f"scenario_type inválido: '{scenario_type}'.")

    return ForecastTexts(
        freq=freq,
        prediction_length=h,
        text_version=1,
        items={
            str(item_id): ItemTranslation(
                cutoff=pd.Timestamp(cutoff),
                statements=(stmt,),
            )
        },
    )


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_p50: np.ndarray,
    y_lo: Optional[np.ndarray] = None,
    y_hi: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Calcula métricas determinísticas e cobertura empírica probabilística."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_p50, dtype=np.float64)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(mean_absolute_percentage_error(yt, yp) * 100.0)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    smape = float(np.mean(np.where(denom > 0, np.abs(yt - yp) / denom, 0.0)) * 100.0)
    medae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))

    cov = np.nan
    width = np.nan
    if y_lo is not None and y_hi is not None:
        ylo = np.asarray(y_lo, dtype=np.float64)
        yhi = np.asarray(y_hi, dtype=np.float64)
        cov = float(np.mean((yt >= ylo) & (yt <= yhi)) * 100.0)
        width = float(np.mean(yhi - ylo))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "MedAE": medae,
        "R2": r2,
        "Coverage (%)": cov,
        "Mean_Width": width,
    }
