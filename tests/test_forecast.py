import hashlib
import json
import os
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
    return forecast(snapshot, history, method="empirical", runs=5000, seed=42)[0]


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
    first = forecast(snapshot, modified, method="empirical", runs=27, seed=17)
    assert first == forecast(snapshot, history, method="empirical", runs=27, seed=17)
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


def test_default_method_documents_constant_package_support_without_models(inputs, tmp_path):
    snapshot, history = inputs
    group = history["kind"] == "package"
    history.loc[~group, "remaining_days"] = 5
    history.loc[group, "remaining_days"] = [2, 4, 4] * 10
    absent = tmp_path / "absent.ckpt"
    report, _, settings = forecast(snapshot, history, runs=20, model_path=absent, classifier_model_path=absent)
    assert settings["method"] == "tabicl" and settings["engine_version"] == "0.2.0"
    assert settings["model_sha256"] is None and settings["classifier_sha256"] is None
    assert "tabicl" not in settings["dependency_versions"]
    assert report["package_forecasts"]["survey"] == {
        "method": "constant_group", "p_wait": 1, "positive_history_count": 30,
        "positive_wait_days": [{"days": 2, "count": 10}, {"days": 4, "count": 20}],
    }


@pytest.mark.skipif(
    not all(os.getenv(key) for key in ("TABICL_TEST_CHECKPOINT", "TABICL_TEST_CLASSIFIER_CHECKPOINT")),
    reason="set both local TabICL checkpoints",
)
def test_default_models_are_archived_and_classifier_output_differs_from_event_frequency(inputs):
    snapshot, history = inputs
    regressor = Path(os.environ["TABICL_TEST_CHECKPOINT"])
    classifier = Path(os.environ["TABICL_TEST_CLASSIFIER_CHECKPOINT"])
    report, _, settings = forecast(snapshot, history, runs=1, model_path=regressor,
                                  classifier_model_path=classifier)
    for path, key in [(regressor, "model_sha256"), (classifier, "classifier_sha256")]:
        with path.open("rb") as stream:
            assert settings[key] == hashlib.file_digest(stream, "sha256").hexdigest()
    package = report["package_forecasts"]["survey"]
    assert package["method"] == "tabicl_classifier" and 0 < package["p_wait"] < 1
    assert package["positive_history_count"] == 9
    assert package["positive_wait_days"] == [{"days": 4, "count": 9}]
    event = next(r for r in report["risk_register"] if r["id"] == "survey-delay")
    assert event["p_event"] in (0, 1)
    assert event["p_event"] != package["p_wait"]


def test_completed_milestone_has_no_model_dependencies(inputs, tmp_path):
    _, history = inputs
    snapshot = {
        "project_id": "done", "as_of": "2026-11-02",
        "tasks": [{"id": "work", "status": "done", "actual_finish": "2026-10-29"}],
        "milestones": {"delivery": "work"}, "deadlines": {"delivery": "2026-10-30"},
    }
    absent = tmp_path / "absent.ckpt"
    report, rows, settings = forecast(snapshot, history.iloc[:0], runs=3, model_path=absent,
                                      classifier_model_path=absent)
    assert report["baseline"]["delivery"]["p50_finish"] == "2026-10-29"
    assert report["baseline"]["delivery"]["p_on_time"] == 1
    assert rows == [] and report["package_forecasts"] == {}
    assert settings["model_sha256"] is None and settings["classifier_sha256"] is None
