import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src.dgp import generate_world, baseline
from src.auction import market, calibrate, deliver
from src.estimators import OBS, estimate
from src.oracle import response
from src.simulation import replication
from src.quasi import counterfactual, local_experiments
from src.designs import assign, predict
from src.metrics import evaluate, summary


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = json.loads(Path("configs/smoke.json").read_text())
        cls.w = generate_world(cls.c, 0)
        cls.m = market(cls.w)
        cls.b = calibrate(cls.m, 0.5)
        cls.d = deliver(cls.m, cls.b, cls.c)
        cls.frame = pd.DataFrame(replication(cls.c, 0))

    def test_seed(self):
        np.testing.assert_equal(self.w["hist"], generate_world(self.c, 0)["hist"])
        self.assertFalse(
            np.array_equal(self.w["hist"], generate_world(self.c, 1)["hist"])
        )
        pd.testing.assert_frame_equal(self.frame, pd.DataFrame(replication(self.c, 0)))

    def test_calibration(self):
        self.assertAlmostEqual(
            self.w["p"][:, : self.c["pre"]].mean(), self.c["baseline"], places=7
        )
        self.assertEqual(self.d.any(1).mean(), 0.5)
        self.assertTrue((self.d.sum(1) <= self.c["cap"]).all())
        self.assertFalse((self.d & ~self.m["eligible"]).any())

    def test_budget(self):
        d = deliver(self.m, self.b, self.c, budget=3)
        self.assertTrue(((d * self.m["price"]).sum(0) <= 3).all())
        self.assertFalse(deliver(self.m, self.b, self.c, False).any())

    def test_schema(self):
        data = {key: np.zeros(10) for key in OBS}
        for key in ["truth", "would_render", "latent", "potential_y"]:
            with self.assertRaises(ValueError):
                estimate(dict(data, **{key: data["y"]}), [-1, 1], 0.05)
        self.assertEqual(
            estimate(data, [-1, 1], 0.05)[0]["status"], "insufficient_units"
        )
        data["arm"][5:] = 1
        self.assertEqual(estimate(data, [-1, 1], 0.05)[0]["lift_status"], "undefined")

    def test_did(self):
        data = {key: np.zeros(6) for key in OBS}
        data.update(
            arm=np.array([0, 0, 0, 1, 1, 1]),
            pre=np.array([1, 2, 3, 2, 3, 4]),
            y=np.array([2, 3, 4, 5, 6, 7]),
        )
        post, did, _ = estimate(data, [-1, 1], 0.05)
        self.assertEqual(post["effect"], 3)
        self.assertEqual(did["effect"], 2)
        self.assertEqual(did["base"], 4)

    def test_null(self):
        self.assertEqual(
            self.frame.query("scenario_id=='S00'").true_effect.abs().max(), 0
        )

    def test_ghost(self):
        sub = self.frame.query("scenario_id=='S01' and estimator=='did'").set_index(
            "design_id"
        )
        self.assertEqual(sub.loc["holdout", "exposure_control"], 0)
        self.assertEqual(sub.loc["ghost_ads", "exposure_treatment"], 1)
        self.assertAlmostEqual(
            sub.loc["holdout", "true_effect"], 0.5 * sub.loc["ghost_ads", "true_effect"]
        )
        self.assertAlmostEqual(
            sub.loc["holdout", "true_effect"],
            self.d.sum()
            * self.c["tau"]
            / (self.c["n"] * (self.c["days"] + self.c["follow"])),
        )
        z, _ = assign(self.w, 2, 50)
        pre = self.w["hist"].mean(1)
        keep = self.m["eligible"].any(1)
        self.assertAlmostEqual(
            sub.loc["ghost_bids", "pre_balance"],
            pre[keep & (z == 1)].mean() - pre[keep & (z == 0)].mean(),
        )

    def test_proxy(self):
        sel, diag = predict(self.w, self.d.any(1), {})
        changed = dict(self.w, uniform=np.zeros_like(self.w["uniform"]), u=-self.w["u"])
        np.testing.assert_equal(sel, predict(changed, self.d.any(1), {})[0])
        self.assertTrue(0 <= diag["auc"] <= 1)

    def test_arms_and_pre(self):
        z, order = assign(self.w, 2, 61, True, True, self.w["hist"].mean(1))
        self.assertTrue((z.reshape(-1, 2).sum(1) == 1).all())
        np.testing.assert_equal(np.sort(order), np.arange(self.c["geos"]))
        np.testing.assert_equal(
            self.w["hist"], (self.w["uniform"] < self.w["p"])[:, : self.c["pre"]]
        )

    def test_contrasts(self):
        sub = self.frame.query("scenario_id=='S01' and estimator=='did'")
        multi = sub[sub.design_id == "multi_cell"].set_index("estimand_id")
        for col in ["effect", "true_effect"]:
            self.assertAlmostEqual(
                multi.loc["B-A", col], multi.loc["B-0", col] - multi.loc["A-0", col]
            )
        for name, sign in [("go_dark", -1), ("heavy_up", 1), ("heavy_down", -1)]:
            self.assertEqual(
                np.sign(sub[sub.design_id == name].true_effect.iloc[0]), sign
            )
        fac = sub[sub.design_id == "factorial"].set_index("estimand_id")
        self.assertAlmostEqual(
            fac.loc["interaction", "effect"],
            fac.loc["media_coupon", "effect"] - fac.loc["media_no_coupon", "effect"],
        )

    def test_spill(self):
        indirect = self.frame[self.frame.estimand_id.str.startswith("indirect")]
        self.assertTrue(
            (indirect[indirect.scenario_id == "S01"].true_effect == 0).all()
        )
        self.assertTrue((indirect[indirect.scenario_id == "S08"].true_effect > 0).all())

    def test_lag(self):
        p = baseline(self.w, {})
        d = np.zeros_like(self.d)
        d[:, 0] = True
        q = response(self.w, {"decay": 0.5}, p, d)
        np.testing.assert_allclose(
            (q - p)[0, :3], self.c["tau"] * np.array([1, 0.5, 0.25])
        )
        sw = self.frame.query("scenario_id=='S01' and design_id=='switchback'")
        self.assertEqual(sw.true_effect.nunique(), 1)

    def test_weak(self):
        iv = local_experiments(
            self.w, "S01", {}, baseline(self.w, {}), np.zeros_like(self.d), self.m
        )[1]
        self.assertEqual(iv["status"], "weak_instrument")
        self.assertTrue(np.isnan(iv["effect"]))

    def test_donors(self):
        panel = np.random.default_rng(42).random((5, 25))
        before = counterfactual(panel, 10)
        panel[-1, 10:] = 100
        self.assertEqual(before, counterfactual(panel, 10))

    def test_metrics(self):
        d = summary(evaluate(self.frame))
        self.assertTrue((d.valid + d.failure_rate == 1).all())
        self.assertTrue(d[d.scenario_id == "S00"].power.isna().all())
        self.assertTrue((d.rmse.dropna() >= 0).all())


if __name__ == "__main__":
    unittest.main()
