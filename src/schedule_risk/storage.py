"""Immutable PostgreSQL archive of schedule-risk inputs and simulation results.

Inputs are JSON-compatible values: dates use ISO 8601 and missing optional values
use JSON null. History row order is part of the input, including for in-context ML.
"""
import hashlib
import json
from typing import Any


def _json(value: Any) -> str:
    try:
        return json.dumps(value, allow_nan=False, ensure_ascii=False,
                          sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected JSON with finite numbers and ISO date strings") from exc


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _connect(dsn: str):
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("A PostgreSQL DSN is required")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("PostgreSQL storage requires psycopg 3") from exc
    return psycopg.connect(dsn)


def _ensure_schema(conn) -> None:
    if conn.execute("SELECT to_regclass('schedule_risk.runs')").fetchone()[0] is not None:
        return
    # PostgreSQL may race on system catalogs when two clients concurrently issue
    # CREATE TABLE IF NOT EXISTS against a fresh database. Lock only first use.
    conn.execute("SELECT pg_advisory_xact_lock(158423277, 1)")
    if conn.execute("SELECT to_regclass('schedule_risk.runs')").fetchone()[0] is not None:
        return
    conn.execute("CREATE SCHEMA IF NOT EXISTS schedule_risk")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schedule_risk.snapshots (
            snapshot_key text PRIMARY KEY,
            payload jsonb NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schedule_risk.runs (
            run_id text PRIMARY KEY,
            snapshot_key text NOT NULL REFERENCES schedule_risk.snapshots(snapshot_key),
            history_records jsonb NOT NULL,
            settings jsonb NOT NULL,
            result jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)


def store_run(dsn: str, snapshot: dict, history_records: list[dict],
              settings: dict, result: dict) -> str:
    """Atomically store one run. Identical inputs must give identical results.

    Include the model/checkpoint version, seed and scenarios in settings. If
    snapshot_id is supplied it identifies an immutable revision within project_id.
    """
    if not all(isinstance(v, dict) for v in (snapshot, settings, result)):
        raise ValueError("snapshot, settings and result must be JSON objects")
    if not isinstance(history_records, list) or not all(isinstance(v, dict) for v in history_records):
        raise ValueError("history_records must be a list of JSON objects")
    snapshot_json, history_json, settings_json, result_json = map(
        _json, (snapshot, history_records, settings, result)
    )
    snapshot_hash = _hash(snapshot_json)
    snapshot_key = snapshot_hash
    if "snapshot_id" in snapshot:
        project_id, snapshot_id = snapshot.get("project_id"), snapshot["snapshot_id"]
        if not all(isinstance(v, str) and v.strip() for v in (project_id, snapshot_id)):
            raise ValueError("An explicit snapshot_id requires non-empty project_id and snapshot_id strings")
        snapshot_key = _hash(_json(["named-snapshot", project_id, snapshot_id]))
    run_id = _hash(_json(["run-v1", snapshot_hash, _hash(history_json), _hash(settings_json)]))
    with _connect(dsn) as conn:
        _ensure_schema(conn)
        inserted = conn.execute("""
            INSERT INTO schedule_risk.snapshots (snapshot_key, payload) VALUES (%s, %s::jsonb)
            ON CONFLICT (snapshot_key) DO NOTHING RETURNING snapshot_key
        """, (snapshot_key, snapshot_json)).fetchone()
        if inserted is None and conn.execute("""
            SELECT 1 FROM schedule_risk.snapshots WHERE snapshot_key = %s AND payload = %s::jsonb
        """, (snapshot_key, snapshot_json)).fetchone() is None:
            raise ValueError("Conflicting data for the same project_id and snapshot_id")
        inserted = conn.execute("""
            INSERT INTO schedule_risk.runs (run_id, snapshot_key, history_records, settings, result)
            VALUES (%s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
            ON CONFLICT (run_id) DO NOTHING RETURNING run_id
        """, (run_id, snapshot_key, history_json, settings_json, result_json)).fetchone()
        if inserted is None and conn.execute("""
            SELECT 1 FROM schedule_risk.runs
            WHERE run_id = %s AND snapshot_key = %s AND history_records = %s::jsonb
                  AND settings = %s::jsonb AND result = %s::jsonb
        """, (run_id, snapshot_key, history_json, settings_json, result_json)).fetchone() is None:
            raise ValueError("Conflicting result for an existing run with the same inputs")
    return run_id


def load_run(dsn: str, run_id: str) -> dict:
    """Retrieve the stored inputs, settings, and outputs or raise KeyError."""
    with _connect(dsn) as conn:
        if conn.execute("SELECT to_regclass('schedule_risk.runs')").fetchone()[0] is not None:
            row = conn.execute("""
                SELECT r.run_id, s.payload, r.history_records, r.settings, r.result
                FROM schedule_risk.runs AS r
                JOIN schedule_risk.snapshots AS s ON s.snapshot_key = r.snapshot_key
                WHERE r.run_id = %s
            """, (run_id,)).fetchone()
            if row is not None:
                return dict(zip(("run_id", "snapshot", "history_records", "settings", "result"), row))
    raise KeyError(run_id)
