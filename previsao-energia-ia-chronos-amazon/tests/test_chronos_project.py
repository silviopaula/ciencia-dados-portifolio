"""
Suíte automatizada de testes unitários e de integração para o projeto
previsao-energia-ia-chronos-amazon (Amazon Chronos-3 / chronos-forecasting >= 3.0.0).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dados" / "consumo_energia_pronto.xlsx"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "projecao_energia_brasil_36m.csv"

from app.App_Chronos import compute_chronos3_window_summary, function_chronos_forecast  # noqa: E402
from src.chronos3_engine import (  # noqa: E402
    CHRONOS_MODEL_CATALOG,
    build_local_forecast_texts,
    build_quantiles_for_model,
    has_complete_local_weights,
    is_3d_tensor_pipeline,
    load_chronos_pipeline,
    predict_chronos3_aggregation,
    predict_chronos3_df,
    predict_univariate_quantiles,
)


class TestChronos3EngineAndApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert DATA_PATH.is_file(), f"Dataset oficial não encontrado em {DATA_PATH}"
        cls.df_raw = pd.read_excel(DATA_PATH)
        cls.df_gwh = cls.df_raw[["Data", "ec_total_BR", "nc_total_BR"]].copy()
        cls.df_gwh["consumo_BR_GWh"] = cls.df_gwh["ec_total_BR"] / 1000.0

    def test_01_catalog_and_quantile_rules(self) -> None:
        hf_ids = {item["hf_id"] for item in CHRONOS_MODEL_CATALOG}
        self.assertIn("amazon/chronos-3-small", hf_ids)
        self.assertIn("amazon/chronos-2", hf_ids)
        self.assertIn("amazon/chronos-bolt-small", hf_ids)

        # Chronos-3 aceita caudas extremas [0.005, 0.995]
        q_c3, lo_c3, hi_c3 = build_quantiles_for_model("amazon/chronos-3-small", quantile_levels=[0.005, 0.5, 0.995])
        self.assertAlmostEqual(lo_c3, 0.005)
        self.assertAlmostEqual(hi_c3, 0.995)
        self.assertIn(0.5, q_c3)

        # Chronos-Bolt faz clip seguro para [0.1, 0.9]
        _, lo_bolt, hi_bolt = build_quantiles_for_model("amazon/chronos-bolt-small", quantile_levels=[0.01, 0.5, 0.99])
        self.assertAlmostEqual(lo_bolt, 0.1)
        self.assertAlmostEqual(hi_bolt, 0.9)

    def test_02_incomplete_local_folder_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            (p / "config.json").write_text("{}", encoding="utf-8")
            # Sem model.safetensors deve retornar False
            self.assertFalse(has_complete_local_weights(p))
            (p / "model.safetensors").write_bytes(b"dummy")
            self.assertTrue(has_complete_local_weights(p))

    def test_03_chronos3_univariate_and_aggregation(self) -> None:
        pipe, _ = load_chronos_pipeline("amazon/chronos-3-tiny", device="cpu")
        self.assertTrue(is_3d_tensor_pipeline(pipe))

        y_hist = self.df_gwh["consumo_BR_GWh"].iloc[:-12].values
        preds = predict_univariate_quantiles(pipe, y_hist, prediction_length=12, quantile_levels=[0.01, 0.1, 0.5, 0.9, 0.99])
        self.assertEqual(preds.shape, (12, 5))
        # Monotonicidade esperada dos quantis P01 <= P50 <= P99
        self.assertTrue(np.all(preds[:, 0] <= preds[:, 2] + 1e-3))
        self.assertTrue(np.all(preds[:, 2] <= preds[:, 4] + 1e-3))

        # Agregação direta SUM e MAX
        ctx_df = pd.DataFrame({
            "item_id": "BR",
            "timestamp": pd.to_datetime(self.df_gwh["Data"].iloc[:-12].astype(str), format="%Y%m%d"),
            "consumo_BR_GWh": y_hist,
        })
        agg_sum = predict_chronos3_aggregation(pipe, ctx_df, 12, "consumo_BR_GWh", aggregation="sum")
        agg_max = predict_chronos3_aggregation(pipe, ctx_df, 12, "consumo_BR_GWh", aggregation="max")
        self.assertGreater(float(agg_sum["predictions"].iloc[0]), 400_000.0)
        self.assertGreater(float(agg_max["predictions"].iloc[0]), 40_000.0)

    def test_04_chronos3_text_steering_localization(self) -> None:
        pipe, _ = load_chronos_pipeline("amazon/chronos-3-tiny", device="cpu")
        ctx_df = pd.DataFrame({
            "item_id": "BR",
            "timestamp": pd.to_datetime(self.df_gwh["Data"].iloc[:-12].astype(str), format="%Y%m%d"),
            "consumo_BR_GWh": self.df_gwh["consumo_BR_GWh"].iloc[:-12].values,
        })
        base_df = predict_chronos3_df(pipe, ctx_df, 12, target="consumo_BR_GWh")
        ft_up = build_local_forecast_texts(
            cutoff=ctx_df["timestamp"].max(),
            prediction_length=12,
            target_variate="consumo_BR_GWh",
            scenario_type="lasting_shift",
            pct_change=10.0,
            start_step=0,
        )
        steered_df = predict_chronos3_df(pipe, ctx_df, 12, target="consumo_BR_GWh", text=ft_up)
        self.assertGreater(steered_df["predictions"].mean(), base_df["predictions"].mean() * 1.03)

    def test_05_streamlit_helper_multi_generation_and_outputs(self) -> None:
        fig, met_df, fc_dict, df_tr, df_te, df_fc = function_chronos_forecast(
            df=self.df_gwh,
            models=["amazon/chronos-3-tiny", "amazon/chronos-bolt-tiny"],
            target_col="consumo_BR_GWh",
            test_periods=12,
            n_periods=18,
            date_col="Data",
            interval_alpha=0.80,
            ensemble={"method": "mean", "models": ["chronos-3-tiny", "chronos-bolt-tiny"]},
            covariate_cols=["nc_total_BR"],
        )
        self.assertEqual(len(fc_dict), 2)
        self.assertEqual(len(met_df), 3)  # 2 modelos + 1 linha ensemble
        self.assertTrue(met_df["MAPE (%)"].notna().all())
        self.assertTrue((met_df["MAPE (%)"] < 5.0).all())
        self.assertEqual(len(df_te), 12)
        self.assertIn("consumo_BR_GWh__ensemble__p50", df_fc.columns)
        self.assertGreater(len(fig.data), 4)

        win_df = compute_chronos3_window_summary(
            df_treino=df_tr,
            df_teste=df_te,
            models=["amazon/chronos-3-tiny", "amazon/chronos-bolt-tiny"],
            date_col="Data",
            target_col="consumo_BR_GWh",
            n_periods=12,
        )
        self.assertEqual(len(win_df), 1)
        self.assertLess(float(win_df["Erro MAX (%)"].iloc[0]), 5.0)

        if OUTPUT_CSV.is_file():
            proj = pd.read_csv(OUTPUT_CSV)
            self.assertEqual(len(proj), 36)
            self.assertIn("Chronos3_Small_P50_GWh", proj.columns)


if __name__ == "__main__":
    unittest.main()
