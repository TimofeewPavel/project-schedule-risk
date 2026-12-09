"""Set SCHEDULE_RISK_TEST_DSN to a disposable PostgreSQL database to run integration tests."""
from concurrent.futures import ThreadPoolExecutor
import os
from uuid import uuid4

import pytest

from schedule_risk.storage import load_run, store_run


def example():
    return (
        {"project_id": uuid4().hex, "snapshot_id": "revision-1", "as_of": "2026-12-01"},
        [{"kind": "task", "remaining_days": 2, "resolved_at": "2026-11-03"}],
        {"method": "empirical", "seed": 11, "scenario": {}, "runs": 500},
        {"milestones": {"design": {"probability_on_time": 0.83}}},
    )


def test_invalid_json_rejected_before_writing():
    snap, history, settings, result = example()
    result["bad"] = float("nan")
    with pytest.raises(ValueError, match="JSON"):
        store_run("", snap, history, settings, result)


@pytest.fixture
def dsn():
    value = os.getenv("SCHEDULE_RISK_TEST_DSN")
    if not value:
        pytest.skip("SCHEDULE_RISK_TEST_DSN is unset")
    return value


def test_concurrent_idempotent_round_trip(dsn):
    snap, history, settings, result = example()
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: store_run(dsn, snap, history, settings, result), range(8)))
    assert len(set(ids)) == 1
    assert load_run(dsn, ids[0]) == {
        "run_id": ids[0], "snapshot": snap, "history_records": history,
        "settings": settings, "result": result,
    }


def test_snapshot_and_result_are_immutable(dsn):
    snap, history, settings, result = example()
    run_id = store_run(dsn, snap, history, settings, result)
    with pytest.raises(ValueError, match="snapshot_id"):
        store_run(dsn, {**snap, "cost": 50}, history, settings, result)
    with pytest.raises(ValueError, match="result"):
        store_run(dsn, snap, history, settings, {"milestones": {}})
    assert load_run(dsn, run_id)["result"] == result
    assert store_run(dsn, snap, history, {**settings, "seed": 13}, result) != run_id


def test_run_identity_distinguishes_used_history_and_ignores_dict_key_order(dsn):
    snap, history, settings, result = example()
    original = store_run(dsn, snap, history, settings, result)
    reordered = {k: settings[k] for k in reversed(settings)}
    assert store_run(dsn, snap, history, reordered, result) == original
    assert store_run(dsn, snap, history + [{"remaining_days": 3}], settings, result) != original
    with pytest.raises(KeyError):
        load_run(dsn, "missing-" + uuid4().hex)
