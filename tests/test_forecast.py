import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from schedule_risk.forecast import forecast


DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


@pytest.fixture
def inputs():
    return json.loads((DEMO / "snapshot.json").read_text()), pd.read_csv(DEMO / "history.csv")


@pytest.fixture(scope="module")
def report():
    snapshot = json.loads((DEMO / "snapshot.json").read_text())
    history = pd.read_csv(DEMO / "history.csv")
    return forecast(snapshot, history, runs=5000, seed=42)[0]


def test_demo_matches_enumerated_outcomes(report):
    baseline = report["baseline"]["stage-1"]
    # Four combinations with probabilities .42, .28, .18, .12 in finish-date order.
    # Exactly the first two meet Dec 1; acceleration admits the third as well.
    assert baseline["p_on_time"] == pytest.approx(.70, abs=.025)
    assert baseline["p_late"] == pytest.approx(1 - baseline["p_on_time"])
    assert (baseline["p50_finish"], baseline["p80_finish"]) == ("2026-12-01", "2026-12-02")
    expert = report["scenarios"]["expert"]
    assert expert["extra_cost_rub"] == 60000
    accelerated = expert["milestones"]["stage-1"]
    assert accelerated["p_on_time"] == pytest.approx(.88, abs=.025)
    assert accelerated["gain_pp_at_original_deadline"] == pytest.approx(18, abs=2)
    assert (accelerated["p50_finish"], accelerated["p80_finish"]) == ("2026-11-27", "2026-11-30")


def test_deadline_extension_and_an_idle_expert_do_not_change_finish_dates(report):
    base = report["baseline"]["stage-1"]
    assert report["scenarios"]["expert-only"]["milestones"]["stage-1"] == base
    extended = report["scenarios"]["extend"]["milestones"]["stage-1"]
    assert extended["deadline"] == "2026-12-02"
    assert extended["p_on_time"] == pytest.approx(.88, abs=.025)
    assert extended["p_on_time_at_original_deadline"] == base["p_on_time"]
    assert extended["gain_pp_at_original_deadline"] == 0
    assert (extended["p50_finish"], extended["p80_finish"]) == (base["p50_finish"], base["p80_finish"])


def test_risk_events_and_impact_are_distinct(report):
    risk = {item["id"]: item for item in report["risk_register"]}
    survey, approval = risk["survey-delay"], risk["long-approval"]
    assert survey["p_event"] == pytest.approx(.30, abs=.025)
    assert approval["p_event"] == pytest.approx(.40, abs=.025)
    assert survey["milestones"]["stage-1"]["gain_pp_if_capped"] == pytest.approx(30, abs=2.5)
    # All baseline deadline misses involve the shared input. Ensuring quick approval
    # alone improves finish dates but never takes a run across this deadline.
    assert approval["milestones"]["stage-1"]["gain_pp_if_capped"] == 0
    assert approval["milestones"]["stage-1"]["mean_days_earlier_if_capped"] > 0


def test_reproducible_without_input_mutation_or_future_observations(inputs):
    snapshot, history = inputs
    original = deepcopy(snapshot)
    modified = pd.concat([history, history.iloc[[0]].assign(resolved_at="2026-12-24", remaining_days=70)])
    first = forecast(snapshot, modified, runs=27, seed=17)
    assert first == forecast(snapshot, history, runs=27, seed=17)
    report, rows, settings = first
    assert report["settings"] == settings
    assert report["history_counts"] == {
        "package/survey-input": 30, "task/approval": 30, "task/section-a": 30, "task/section-b": 30,
    }
    assert len(rows) == len(history) == 120
    assert snapshot == original


@pytest.mark.parametrize(("field", "invalid"), [
    ("milestones", {"stage-1": "missing"}),
    ("deadlines", {}),
    ("scenarios", [{"id": "baseline"}]),
    ("scenarios", [{"id": "option", "duration_changes": {"unknown": -1}}]),
    ("scenarios", [{"id": "option", "extra_resources": {"b": ["missing"]}}]),
    ("scenarios", [{"id": "option", "duration_changes": {"b": -1.5}}]),
    ("scenarios", [{"id": "option", "extra_cost_rub": -5}]),
    ("risk_rules", [{"id": "r", "kind": "task", "source_id": "sign", "threshold_days": 0}]),
])
def test_invalid_forecasts_fail(inputs, field, invalid):
    snapshot, history = inputs
    with pytest.raises(ValueError):
        forecast({**snapshot, field: invalid}, history, runs=2)
