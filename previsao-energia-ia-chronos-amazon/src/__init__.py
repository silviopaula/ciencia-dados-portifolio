"""Motor modular unificado para Amazon Chronos-3, Chronos-2, Chronos-Bolt e Chronos-T5."""

from .chronos3_engine import (
    CHRONOS_MODEL_CATALOG,
    build_local_forecast_texts,
    build_quantiles_for_model,
    compute_forecast_metrics,
    is_3d_tensor_pipeline,
    load_chronos_pipeline,
    predict_chronos3_aggregation,
    predict_chronos3_df,
    predict_univariate_quantiles,
)

__all__ = [
    "CHRONOS_MODEL_CATALOG",
    "build_local_forecast_texts",
    "build_quantiles_for_model",
    "compute_forecast_metrics",
    "is_3d_tensor_pipeline",
    "load_chronos_pipeline",
    "predict_chronos3_aggregation",
    "predict_chronos3_df",
    "predict_univariate_quantiles",
]
