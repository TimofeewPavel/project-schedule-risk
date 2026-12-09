import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from schedule_risk.cli import main

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"
RUN = ["forecast", "--snapshot", str(DEMO / "snapshot.json")]
HISTORY = ["--history", str(DEMO / "history.csv")]


def test_batch_commands_and_expert_mode(tmp_path):
    output = tmp_path / "reports" / "result.json"
    assert main([*RUN, *HISTORY, "--runs", "25", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["settings"]["method"] == "empirical"
    assert main([*RUN, "--method", "expert", "--runs", "25", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["settings"]["method"] == "expert" and result["history_counts"] == {}
    assert main(["backtest", "--cases", str(DEMO / "cases.json"), *HISTORY,
                 "--runs", "20", "--output", str(output)]) == 0
    assert set(json.loads(output.read_text())["metrics"]) == {"empirical", "plan"}


def test_bad_inputs_preserve_existing_output(tmp_path, capsys):
    output = tmp_path / "existing.json"
    output.write_text("existing report")
    with pytest.raises(SystemExit) as failure:
        main([*RUN, "--output", str(output)])
    assert failure.value.code == 2
    assert "--history is required" in capsys.readouterr().err
    assert output.read_text() == "existing report"
    with pytest.raises(SystemExit):
        main([*RUN, *HISTORY, "--output", str(DEMO / "snapshot.json")])


def test_archived_report_matches_cli_output(tmp_path, monkeypatch):
    dsn = os.getenv("SCHEDULE_RISK_TEST_DSN")
    if not dsn:
        pytest.skip("Set SCHEDULE_RISK_TEST_DSN to a disposable PostgreSQL instance")
    monkeypatch.setenv("SCHEDULE_RISK_DSN", dsn)
    output = tmp_path / "result.json"
    snapshot = json.loads((DEMO / "snapshot.json").read_text())
    snapshot["snapshot_id"] = uuid4().hex
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot))
    assert main(["forecast", "--snapshot", str(snapshot_path), *HISTORY, "--runs", "37",
                 "--store", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    run_id = result.pop("run_id")
    assert main(["show-run", run_id, "--output", str(output)]) == 0
    archive = json.loads(output.read_text())
    assert archive["result"] == result and archive["run_id"] == run_id
    assert len(archive["history_records"]) == 120
