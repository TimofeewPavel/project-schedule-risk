import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from schedule_risk.predictors import build_distributions, eligible_history


class PredictorsTest(unittest.TestCase):
    def setUp(self):
        self.snapshot = {
            "as_of": "2025-03-01", "project_id": "new",
            "tasks": [{"id": "task", "group": "design", "planned_remaining": 3, "elapsed_days": 1},
                      {"id": "closed", "status": "done"}],
            "packages": [{"id": "input", "group": "survey", "planned_remaining": 1, "elapsed_days": 2}],
        }

        def example(kind, group, n, project="old", observed="2025-01-04", resolved="2025-02-01"):
            return dict(kind=kind, group=group, remaining_days=n, observed_at=observed,
                        resolved_at=resolved, project_id=project, planned_remaining=3, elapsed_days=1)

        self.history = pd.DataFrame([
            example("task", "design", 2), example("task", "design", 6, resolved="2025-03-01"),
            example("package", "survey", 0), example("package", "survey", 2),
            example("task", "design", 100, resolved="2025-03-02"),
            example("task", "design", 110, project="new"), example("task", "design", 120, project=""),
            example("task", "design", None, resolved=None), example("task", "unused", 130),
        ])

    def test_baseline_uses_only_relevant_known_outcomes_at_end_of_as_of(self):
        self.assertEqual(len(eligible_history(self.snapshot, self.history)), 4)
        tasks, packages = build_distributions(self.snapshot, self.history)
        self.assertEqual(set(tasks), {"task"})
        np.testing.assert_array_equal(tasks["task"].sample([0, .1, .65, 1]), [2, 2, 6, 6])
        np.testing.assert_array_equal(packages["input"].sample([0, .9]), [0, 2])

    def test_sparse_cohort_reports_error(self):
        with self.assertRaisesRegex(ValueError, "survey"):
            build_distributions(self.snapshot, self.history.drop(index=2))

    def test_invalid_resolved_observation_fails(self):
        for col, value in [("observed_at", "2025-02-10"), ("remaining_days", -1), ("remaining_days", float("inf"))]:
            data = self.history.copy()
            data.loc[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                build_distributions(self.snapshot, data)

    def test_missing_checkpoint_cannot_start_download(self):
        with self.assertRaises(FileNotFoundError):
            build_distributions(self.snapshot, self.history, "tabicl", "/missing/regressor.ckpt")

    def test_expert_distributions_without_history_or_cohorts(self):
        snapshot = {
            "tasks": [{"id": "a", "expert_days": [1, 2, 5]},
                      {"id": "b", "expert_days": [4, 4, 4]},
                      {"id": "c", "expert_days": [1, 1, 5]},
                      {"id": "d", "expert_days": [1, 5, 5]},
                      {"id": "done", "status": "done"}],
            "packages": [{"id": "x", "expert_delay": {"probability": .25, "days": 3}},
                         {"id": "y", "expert_delay": {"probability": 0, "days": 3}},
                         {"id": "z", "expert_delay": {"probability": 1, "days": 3}}],
        }
        tasks, packages = build_distributions(snapshot, pd.DataFrame(), "expert")
        self.assertNotIn("done", tasks)
        np.testing.assert_array_equal(tasks["a"].sample([0, .25, 1]), [1, 2, 5])
        np.testing.assert_array_equal(tasks["b"].sample([0, .5, 1]), [4, 4, 4])
        np.testing.assert_array_equal(tasks["c"].sample([0, .75, 1]), [1, 3, 5])
        np.testing.assert_array_equal(tasks["d"].sample([0, .25, 1]), [1, 3, 5])
        for key, expected in [("x", [0, 0, 3, 3]), ("y", [0, 0, 0, 0]), ("z", [3, 3, 3, 3])]:
            np.testing.assert_array_equal(packages[key].sample([0, .74, .99, 1]), expected)
        with self.assertRaises(ValueError):
            tasks["a"].sample([float("nan")])
        with self.assertRaises(ValueError):
            packages["x"].sample([1.1])

    def test_expert_input_is_mandatory_and_checked(self):
        for values in ([0, 1, 2], [1, 4, 2], [1, 2], [True, 2, 3], [1.1, 2, 4], None):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "expert_days"):
                build_distributions({"tasks": [{"id": "a", "expert_days": values}]}, self.history, "expert")
        for p, d in [(-.1, 2), (1.1, 3), (float("nan"), 1), (True, 1), (.5, -1), (.5, 1.5)]:
            spec = {"id": "x", "expert_delay": {"probability": p, "days": d}}
            with self.subTest(p=p, d=d), self.assertRaisesRegex(ValueError, "expert_delay"):
                build_distributions({"packages": [spec]}, self.history, "expert")
        with self.assertRaisesRegex(ValueError, "expert_delay"):
            build_distributions({"packages": [{"id": "x"}]}, self.history, "expert")

    def test_quantile_predictor_batches_once_by_kind_and_bounds_durations(self):
        calls = []

        class FakeRegressor:
            def __init__(self, *, model_path, allow_auto_download, device, **kwargs):
                assert allow_auto_download is False
                assert device == "cpu"

            def fit(self, x, y):
                calls.append(("fit", len(y)))
                assert {"work_volume", "effort_hours", "team_size", "contractor_group"} <= set(x.columns)
                assert "actual_finish" not in x.columns
                return self

            def predict(self, x, *, output_type, alphas):
                assert output_type == "quantiles"
                assert x["contractor_group"].isna().all()
                calls.append(("predict", len(x)))
                # Negative and crossing quantiles exercise lower bounds and monotonic rearrangement.
                return np.tile(np.linspace(6, -3, len(alphas)), (len(x), 1))

        module = types.ModuleType("tabicl")
        module.TabICLRegressor = FakeRegressor
        self.history = self.history.assign(work_volume=20, effort_hours=8, team_size=2,
                                           contractor_group="internal", actual_finish="future")
        self.snapshot["tasks"].append(dict(self.snapshot["tasks"][0], id="second"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tabicl": module}):
            ckpt = Path(tmp, "local.ckpt")
            ckpt.touch()
            tasks, packages = build_distributions(self.snapshot, self.history, "tabicl", ckpt)
            self.assertEqual(sorted(calls), [("fit", 2), ("fit", 2), ("predict", 1), ("predict", 2)])
            for distribution, minimum in [(tasks["task"], 1), (packages["input"], 0)]:
                samples = distribution.sample(np.linspace(0, 1, 100))
                self.assertTrue((np.diff(samples) >= 0).all())
                self.assertEqual(samples.min(), minimum)
                self.assertEqual(samples.max(), 6)
            self.assertEqual(len(calls), 4)

    @unittest.skipUnless(os.environ.get("TABICL_TEST_CHECKPOINT"), "provide local TABICL_TEST_CHECKPOINT")
    def test_real_local_regression(self):
        self.history = self.history.assign(work_volume=10, team_size=2, effort_hours=4,
                                           contractor_group="internal")
        self.history.loc[0, "contractor_group"] = None
        self.snapshot["tasks"][0]["contractor_group"] = "new-contractor"
        tasks, packages = build_distributions(self.snapshot, self.history, "tabicl", os.environ["TABICL_TEST_CHECKPOINT"])
        self.assertGreaterEqual(tasks["task"].sample([.5])[0], 1)
        self.assertGreaterEqual(packages["input"].sample([.5])[0], 0)


if __name__ == "__main__":
    unittest.main()
