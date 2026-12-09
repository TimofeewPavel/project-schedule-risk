from datetime import date

import pytest

from schedule_risk.calendar_engine import schedule


def task(key, **values):
    return {"id": key, "status": "open", "planned_remaining": 1, **values}


def snapshot(*tasks, packages=(), resources=()):
    return {
        "as_of": "2026-03-06",  # end of Friday
        "holidays": ["2026-03-09"],
        "tasks": list(tasks),
        "packages": [{"id": key} for key in packages],
        "resources": list(resources),
    }


def day(number):
    return date(2026, 3, number)


def test_fixed_actual_and_inclusive_working_day_calendar():
    plan = snapshot(
        task("done", status="done", actual_finish="2026-03-04", planned_remaining=0),
        task("running", status="in_progress", predecessors=["done"]),
        task("final", predecessors=["running"]),
    )
    assert schedule(plan, {"running": 2}, {}) == {
        "done": day(4), "running": day(11), "final": day(12),
    }


def test_shared_input_is_sampled_once_and_can_overlap_other_work():
    plan = snapshot(
        task("A", packages=["drawings"]),
        task("B", packages=["drawings"]),
        task("review", predecessors=["A", "B"], packages=["drawings"]),
        task("independent"),
        packages=["drawings"],
    )
    assert schedule(plan, {}, {"drawings": 2}) == {
        "A": day(12), "B": day(12), "review": day(13), "independent": day(10),
    }
    assert schedule(plan, {}, {"drawings": 0})["review"] == day(11)


@pytest.mark.parametrize("capacity, ends", [(1, [10, 11, 12]), (2, [10, 10, 11])])
def test_pool_capacity(capacity, ends):
    plan = snapshot(
        *(task(key, resource="engineer") for key in ["A", "B", "C"]),
        resources=[{"id": "engineer", "capacity": capacity}],
    )
    assert sorted(schedule(plan, {}, {}).values()) == [day(n) for n in ends]


def test_two_resources_must_be_simultaneously_available():
    plan = snapshot(
        task("design", resources=["designers", "surveyors"], planned_remaining=2),
        task("review", resource="designers"), task("survey", resource="surveyors"),
        resources=[{"id": "designers"}, {"id": "surveyors"}],
    )
    assert schedule(plan, {}, {}) == {"design": day(11), "review": day(12), "survey": day(12)}


def test_adjustment_applies_to_sampled_remaining_effort():
    plan = snapshot(task("A", planned_remaining=5))
    assert schedule(plan, {"A": 3}, {}, {"A": -2}) == {"A": day(10)}
    with pytest.raises(ValueError):
        schedule(plan, {"A": 3}, {}, {"A": -3})


@pytest.mark.parametrize("tasks", [
    [task("X", predecessors=["unknown"])],
    [task("X", predecessors=["Y"]), task("Y", predecessors=["X"])],
    [task("X", packages=["unknown"])],
    [task("X", resources=["unknown"])],
    [task("X", planned_remaining=1.5)],
    [task("X", status="done", actual_finish="2026-03-10")],
    [task("X"), task("Y", predecessors=["X"], status="done", planned_remaining=0, actual_finish="2026-03-04")],
    [task("X", predecessors=[{"id": "Y", "type": "SS"}]), task("Y")],
])
def test_reject_invalid_inputs(tasks):
    with pytest.raises(ValueError):
        schedule(snapshot(*tasks), {}, {})


def test_missing_release_for_a_known_package_is_an_error():
    with pytest.raises(ValueError, match="missing delay"):
        schedule(snapshot(task("X", packages=["A"]), packages=["A"]), {}, {})


def test_all_finished_and_weekend_actuals_stay_fixed():
    completed = task("X", status="done", planned_remaining=0, actual_finish="2026-03-01")
    assert schedule(snapshot(completed), {}, {}) == {"X": day(1)}
    with pytest.raises(ValueError, match="nonzero"):
        schedule(snapshot({**completed, "planned_remaining": 1}), {}, {})
