import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from schedule_risk.predictors import HurdleDelay, build_distributions, eligible_history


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
        tasks, packages = build_distributions(self.snapshot, self.history, "empirical")
        self.assertEqual(set(tasks), {"task"})
        np.testing.assert_array_equal(tasks["task"].sample([0, .1, .65, 1]), [2, 2, 6, 6])
        np.testing.assert_array_equal(packages["input"].sample([0, .9]), [0, 2])

    def test_sparse_cohort_reports_error(self):
        with self.assertRaisesRegex(ValueError, "survey"):
            build_distributions(self.snapshot, self.history.drop(index=2), "empirical")

    def test_invalid_resolved_observation_fails(self):
        for col, value in [("observed_at", "2025-02-10"), ("remaining_days", -1), ("remaining_days", float("inf"))]:
            data = self.history.copy()
            data.loc[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                build_distributions(self.snapshot, data, "empirical")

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

    def test_real_valued_work_and_binary_wait_are_separate_models(self):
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

        class FakeClassifier:
            # Supplied reversed to guard against hard-coding a column index.
            classes_ = np.array([1, 0])

            def __init__(self, *, model_path, allow_auto_download, device, **kwargs):
                assert not allow_auto_download and device == "cpu"
                assert Path(model_path).name == "classifier.ckpt"

            def fit(self, x, y):
                calls.append(("fit_classifier", len(y)))
                np.testing.assert_array_equal(y, [0, 1])
                assert "actual_finish" not in x.columns

            def predict_proba(self, x):
                calls.append(("predict_proba", len(x)))
                return np.tile([.25, .75], (len(x), 1))

        module = types.ModuleType("tabicl")
        module.TabICLClassifier = FakeClassifier
        module.TabICLRegressor = FakeRegressor
        self.history = self.history.assign(work_volume=20, effort_hours=8, team_size=2,
                                           contractor_group="internal", actual_finish="future")
        self.snapshot["tasks"].append(dict(self.snapshot["tasks"][0], id="second"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tabicl": module}):
            ckpt = Path(tmp, "local.ckpt")
            ckpt.touch()
            cls_ckpt = Path(tmp, "classifier.ckpt")
            cls_ckpt.touch()
            tasks, packages = build_distributions(self.snapshot, self.history, model_path=ckpt,
                                                 classifier_model_path=cls_ckpt)
            self.assertEqual(calls, [("fit", 2), ("predict", 2), ("fit_classifier", 2), ("predict_proba", 1)])
            samples = tasks["task"].sample(np.linspace(0, 1, 100))
            self.assertTrue((np.diff(samples) >= 0).all())
            self.assertEqual((samples.min(), samples.max()), (1, 6))
            package = packages["input"]
            self.assertEqual((package.p_wait, package.source), (.25, "tabicl_classifier"))
            np.testing.assert_array_equal(package.positive_days, [2])
            np.testing.assert_array_equal(package.sample([0, .7499, .75, 1]), [0, 0, 2, 2])

    def test_hurdle_rescales_one_draw_and_keeps_duplicate_positive_durations(self):
        wait = HurdleDelay(.5, np.array([2, 2, 7, 9]), "tabicl_classifier")
        np.testing.assert_array_equal(wait.sample([0, .499, .5, .7, .75, .875, 1]),
                                      [0, 0, 2, 2, 7, 9, 9])
        with self.assertRaises(ValueError):
            wait.sample([float("nan")])

    def test_one_class_package_groups_have_deterministic_events_and_own_durations(self):
        snapshot = {"as_of": self.snapshot["as_of"], "packages": [
            {"id": "dry", "group": "fast"}, {"id": "slow", "group": "slow"}]}
        template = self.history.iloc[[2, 3]]
        history = pd.concat([template.assign(group="fast", remaining_days=[0, 0]),
                             template.assign(group="slow", remaining_days=[2, 6])], ignore_index=True)
        # Neither a real checkpoint nor the ML package is needed in this case.
        with patch.dict(sys.modules, {"tabicl": None}):
            _, waits = build_distributions(snapshot, history, classifier_model_path="/missing.ckpt")
        dry, slow = waits["dry"], waits["slow"]
        self.assertEqual((dry.source, dry.p_wait), ("constant_group", 0.0))
        self.assertEqual((slow.source, slow.p_wait), ("constant_group", 1.0))
        self.assertEqual(dry.positive_days.size, 0)
        np.testing.assert_array_equal(dry.sample([0, .4, 1]), [0, 0, 0])
        np.testing.assert_array_equal(slow.sample([0, .4, .5, 1]), [2, 2, 6, 6])

    def test_mixed_package_requires_classifier_and_rejects_invalid_probabilities(self):
        snapshot = {**self.snapshot, "tasks": []}
        with self.assertRaisesRegex(FileNotFoundError, "classifier"):
            build_distributions(snapshot, self.history, classifier_model_path="/missing/classifier.ckpt")

        class InvalidClassifier:
            classes_ = np.array([0, 1])

            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                pass

            def predict_proba(self, x):
                return [[.1, float("nan")]]

        module = types.ModuleType("tabicl")
        module.TabICLClassifier = InvalidClassifier
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tabicl": module}):
            checkpoint = Path(tmp, "classifier.ckpt")
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "invalid binary wait probabilities"):
                build_distributions(snapshot, self.history, classifier_model_path=checkpoint)

    def test_conditional_wait_uses_only_eligible_positive_values_from_its_own_group(self):
        packages = [{"id": "p1", "group": "g1"}, {"id": "p2", "group": "g2"}]
        snapshot = {**self.snapshot, "tasks": [], "packages": packages}
        template = self.history.iloc[[2, 3]]
        history = pd.concat([
            template.assign(group="g1", remaining_days=[0, 3]),
            template.assign(group="g2", remaining_days=[0, 9]),
            template.assign(group="g1", remaining_days=[25, 50], resolved_at="2025-04-01"),
        ])

        class Classifier:
            classes_ = np.array([0, 1])

            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                np.testing.assert_array_equal(y, [0, 1, 0, 1])

            def predict_proba(self, x):
                return [[.2, .8], [.9, .1]]

        module = types.ModuleType("tabicl")
        module.TabICLClassifier = Classifier
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tabicl": module}):
            checkpoint = Path(tmp, "classifier.ckpt")
            checkpoint.touch()
            _, waits = build_distributions(snapshot, history, classifier_model_path=checkpoint)
        for key, p_wait, duration in [("p1", .8, 3), ("p2", .1, 9)]:
            self.assertEqual(waits[key].p_wait, p_wait)
            np.testing.assert_array_equal(waits[key].sample([0, 1]), [0, duration])

    @unittest.skipUnless(os.environ.get("TABICL_TEST_CHECKPOINT") and
                         os.environ.get("TABICL_TEST_CLASSIFIER_CHECKPOINT"),
                         "provide both local TabICL checkpoints")
    def test_real_local_regressor_and_classifier(self):
        self.history = self.history.assign(work_volume=10, team_size=2, effort_hours=4,
                                           contractor_group="internal")
        self.history.loc[0, "contractor_group"] = None
        self.snapshot["tasks"][0]["contractor_group"] = "new-contractor"
        tasks, packages = build_distributions(self.snapshot, self.history, "tabicl",
                                             os.environ["TABICL_TEST_CHECKPOINT"],
                                             os.environ["TABICL_TEST_CLASSIFIER_CHECKPOINT"])
        self.assertGreaterEqual(tasks["task"].sample([.5])[0], 1)
        wait = packages["input"]
        self.assertEqual(wait.source, "tabicl_classifier")
        self.assertGreater(wait.p_wait, 0.)
        self.assertLess(wait.p_wait, 1.)
        np.testing.assert_array_equal(wait.sample([0, 1]), [0, 2])


if __name__ == "__main__":
    unittest.main()
