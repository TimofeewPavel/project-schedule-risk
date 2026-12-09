import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from schedule_risk.backtest import evaluate, load_cases


def snapshot(project="P1", as_of="2025-01-03"):
    return {
        "project_id": project, "as_of": as_of, "holidays": ["2025-01-06"],
        "tasks": [{"id": "a", "group": "drawing", "status": "open",
                   "planned_remaining": 1, "packages": ["p"]}],
        "packages": [{"id": "p", "group": "input", "planned_remaining": 1}],
        "milestones": {"release": "a"}, "deadlines": {"release": "2025-01-08"},
    }


def history():
    rows = []
    for project, resolved, length in [
        ("train-A", "2024-12-25", 2), ("train-B", "2024-12-26", 2),
        ("P1", "2024-12-25", 90), ("P2", "2024-12-26", 90),
        ("train-C", "2025-01-10", 90),
    ]:
        for kind, group in (("task", "drawing"), ("package", "input")):
            rows.append(dict(project_id=project, kind=kind, group=group,
                             observed_at="2024-12-20", resolved_at=resolved,
                             remaining_days=length if kind == "task" else 1))
    return pd.DataFrame(rows)


class BacktestTests(unittest.TestCase):
    def test_holdout_and_future_labels_are_excluded(self):
        actual = {"release": "2025-01-09"}
        cases = [(snapshot("P1"), actual), (snapshot("P2"), actual)]
        result = evaluate(cases, history(), methods=("empirical",), runs=8, seed=4)
        self.assertEqual(result["counts"], {"projects": 2, "snapshots": 2, "forecasts": 2})
        plan, model = (result["metrics"][name] for name in ("plan", "empirical"))
        # Two days of work + one day waiting for input; the plan allowed one day of work.
        self.assertEqual((plan["mae_workdays"], plan["brier"], plan["p80_coverage"]), (1, 1, 0))
        self.assertEqual((model["mae_workdays"], model["brier"], model["p80_coverage"]), (0, 0, 1))
        obs = result["observations"][0]
        self.assertEqual(obs["predictions"]["plan"]["p50_finish"], "2025-01-08")
        self.assertEqual(obs["predictions"]["empirical"]["p80_finish"], actual["release"])

    def test_default_backtest_includes_tabicl(self):
        cases = [(snapshot(), {"release": "2025-01-09"})]
        data = history()
        data["remaining_days"] = 1
        result = evaluate(cases, data, runs=4)
        self.assertEqual(set(result["metrics"]), {"plan", "tabicl"})

    def test_distinct_forecast_dates_and_workday_calendar(self):
        actual = {"release": "2025-01-07"}
        early, late = snapshot(as_of="2025-01-01"), snapshot(as_of="2025-01-02")
        result = evaluate([(early, actual), (late, actual)], history(), methods=("plan",))
        self.assertEqual(result["counts"], {"projects": 1, "snapshots": 2, "forecasts": 2})
        self.assertAlmostEqual(result["metrics"]["plan"]["mae_workdays"], 0.5)
        self.assertEqual(result["metrics"]["plan"]["reliability"][-1]["count"], 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate([(early, actual), (early, actual)], history(), methods=("plan",))

    def test_invalid_ground_truth_or_project_ids(self):
        with self.assertRaisesRegex(ValueError, "after as_of"):
            evaluate([(snapshot(), {"release": "2025-01-03"})], history())
        with self.assertRaisesRegex(ValueError, "project_id"):
            evaluate([(snapshot(), {"release": "2025-01-04"})], history().drop(columns="project_id"))
        invalid = history()
        invalid.loc[0, "project_id"] = " "
        with self.assertRaisesRegex(ValueError, "project_id"):
            evaluate([(snapshot(), {"release": "2025-01-04"})], invalid)

    def test_manifest_paths_relative_to_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cut.json").write_text(json.dumps(snapshot()))
            actual = {"release": "2025-01-09"}
            manifest = root / "cases.json"
            manifest.write_text(json.dumps([{"snapshot": "cut.json", "actual_finishes": actual}]))
            self.assertEqual(load_cases(manifest), [(snapshot(), actual)])
