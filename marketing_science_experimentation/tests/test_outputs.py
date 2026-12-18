"""Validação adicional quando a execução rápida está disponível."""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("outputs/quick")


@unittest.skipUnless(
    (OUT / "summary.csv").exists(), "Execute o modo quick para auditar os resultados"
)
class Audit(unittest.TestCase):
    def test_ideal_bias(self):
        tab = pd.read_csv(OUT / "summary.csv")
        core = tab.query(
            "scenario_id=='S01' and design_id in ['holdout','ghost_bids','ghost_ads']"
        )
        self.assertEqual(len(core), 9)
        self.assertTrue((core.bias.abs() < 4 * core.mcse_bias).all())

    def test_microdata(self):
        panel = pd.read_parquet(OUT / "observed_panel.parquet")
        truth = pd.read_parquet(OUT / "oracle.parquet")
        self.assertFalse(set(["latent", "would_render", "p0", "p1"]) & set(panel))
        self.assertFalse(panel[panel.arm == 0].exposed.any())
        data = panel[panel.post].merge(
            truth, on=["customer_id", "date"], validate="one_to_one"
        )
        np.testing.assert_equal(
            data.conversion.to_numpy(), np.where(data.arm, data.y1, data.y0)
        )
        np.testing.assert_equal(
            data.exposed.to_numpy(),
            data.would_render.to_numpy() & data.arm.eq(1).to_numpy(),
        )

    def test_paired(self):
        d = pd.read_parquet(OUT / "replication_results.parquet")
        self.assertFalse(
            d.duplicated(
                [
                    "replication_id",
                    "scenario_id",
                    "design_id",
                    "estimand_id",
                    "estimator",
                ]
            ).any()
        )
        self.assertTrue(np.isfinite(d.loc[d.status == "ok", "effect"]).all())
        self.assertTrue(
            (
                d.groupby(
                    ["scenario_id", "design_id", "estimand_id", "estimator"]
                ).size()
                == 50
            ).all()
        )
        self.assertTrue((d.query("scenario_id=='S00'").true_effect.abs() < 1e-12).all())
