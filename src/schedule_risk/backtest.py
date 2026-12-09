"""Chronological, project-held-out scoring of milestone forecasts."""

from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar_engine import schedule
from .forecast import forecast


def load_cases(manifest: str | Path) -> list[tuple[dict, dict[str, str]]]:
    """Read a JSON array of {snapshot: relative filename, actual_finishes: mapping}."""
    path = Path(manifest)
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("backtest manifest must be a JSON array")
    cases = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("snapshot"), str):
            raise ValueError("each backtest case needs a snapshot filename")
        snapshot = json.loads((path.parent / entry["snapshot"]).read_text(encoding="utf-8"))
        cases.append((snapshot, entry.get("actual_finishes")))
    return cases


def _held_out_projects(cases):
    projects, seen, truth = set(), set(), {}
    for snapshot, actual in cases:
        project = snapshot.get("project_id")
        if not isinstance(project, str) or not project.strip():
            raise ValueError("each evaluation snapshot requires project_id")
        project = project.strip()
        projects.add(project)
        as_of = date.fromisoformat(snapshot["as_of"])
        milestones = snapshot["milestones"]
        if not isinstance(actual, dict) or not actual or actual.keys() - milestones.keys():
            raise ValueError("actual_finishes must map known milestone IDs to actual finish dates")
        active = {t["id"] for t in snapshot["tasks"] if t.get("status") != "done"}
        for milestone, value in actual.items():
            actual_date = date.fromisoformat(value)
            if milestones[milestone] not in active or actual_date <= as_of:
                raise ValueError("score only unresolved milestones with an actual finish after as_of")
            key = (project, as_of, milestone)
            if key in seen:
                raise ValueError(f"duplicate forecast for {key}")
            seen.add(key)
            if truth.setdefault((project, milestone), actual_date) != actual_date:
                raise ValueError(f"inconsistent actual finish for {project}/{milestone}")
    return projects


def _plan(snapshot):
    waits = {p["id"]: p["planned_remaining"] for p in snapshot.get("packages", [])}
    finishes = schedule(snapshot, {}, waits)
    result = {}
    for milestone, key in snapshot["milestones"].items():
        finish = finishes[key]
        deadline = date.fromisoformat(snapshot["deadlines"][milestone])
        result[milestone] = {"p50_finish": finish.isoformat(), "p80_finish": finish.isoformat(),
                             "p_on_time": float(finish <= deadline)}
    return result


def _metrics(observations, method):
    errors, probabilities, outcomes, covered = [], [], [], []
    for row in observations:
        prediction = row["predictions"][method]
        errors.append(prediction["abs_error_workdays"])
        probabilities.append(prediction["p_on_time"])
        outcomes.append(row["on_time"])
        covered.append(row["actual_finish"] <= prediction["p80_finish"])
    p, y = np.array(probabilities), np.array(outcomes)
    buckets = np.minimum((10 * p).astype(int), 9)
    reliability = []
    for bucket in np.unique(buckets):
        selector = buckets == bucket
        reliability.append({
            "lower": float(bucket / 10), "upper": float((bucket + 1) / 10),
            "count": int(selector.sum()), "mean_probability": float(p[selector].mean()),
            "observed_frequency": float(y[selector].mean()),
        })
    return {"count": len(observations), "mae_workdays": float(np.mean(errors)),
            "brier": float(np.mean((p - y) ** 2)), "p80_coverage": float(np.mean(covered)),
            "reliability": reliability}


def evaluate(cases: list[tuple[dict, dict[str, str]]], history: pd.DataFrame,
             methods: tuple[str, ...] = ("tabicl",), runs: int = 5000, seed: int = 42,
             model_path=None, classifier_model_path=None) -> dict:
    """Score each (project, as_of, milestone) once, withholding all evaluation projects.

    The deterministic plan represents a point distribution. Dates use the
    snapshot's calendar. Reliability bins are left-inclusive; the last includes 1.
    Each forecast uses context with outcomes known by the end of its as_of date.
    """
    if not cases:
        raise ValueError("at least one backtest case is required")
    if unknown := set(methods) - {"plan", "empirical", "tabicl"}:
        raise ValueError(f"unknown backtest methods: {sorted(unknown)}")
    if type(runs) is not int or runs < 1 or type(seed) is not int or seed < 0:
        raise ValueError("runs must be a positive integer and seed a nonnegative integer")
    projects = _held_out_projects(cases)
    if "project_id" not in history:
        raise ValueError("history.project_id is required for project-held-out evaluation")
    ids = history["project_id"].astype("string").str.strip()
    if ids.isna().any() or (ids == "").any():
        raise ValueError("every history record needs project_id for evaluation")
    training = history.loc[~ids.isin(projects)]
    methods = tuple(dict.fromkeys(("plan", *methods)))
    observations = []
    for snapshot, actuals in cases:
        predictions = {"plan": _plan(snapshot)}
        base = dict(snapshot, scenarios=[], risk_rules=[])
        for method in methods[1:]:
            report, _, _ = forecast(base, training, method=method, runs=runs,
                                    seed=seed, model_path=model_path, classifier_model_path=classifier_model_path)
            predictions[method] = report["baseline"]
        holidays = np.array(snapshot.get("holidays", []), dtype="datetime64[D]")
        for milestone, actual_iso in actuals.items():
            actual = date.fromisoformat(actual_iso)
            deadline = date.fromisoformat(snapshot["deadlines"][milestone])
            row = {"project_id": snapshot["project_id"].strip(), "as_of": snapshot["as_of"],
                   "milestone": milestone, "deadline": deadline.isoformat(),
                   "actual_finish": actual.isoformat(), "on_time": actual <= deadline,
                   "predictions": {}}
            for method, values in predictions.items():
                pred = {k: values[milestone][k] for k in ("p50_finish", "p80_finish", "p_on_time")}
                # Count working days after the earlier finish, inclusive of the later finish.
                first, last = sorted((actual, date.fromisoformat(pred["p50_finish"])))
                pred["abs_error_workdays"] = int(np.busday_count(
                    first + timedelta(days=1), last + timedelta(days=1), holidays=holidays))
                row["predictions"][method] = pred
            observations.append(row)
    cuts = {(row["project_id"], row["as_of"]) for row in observations}
    return {
        "counts": {"projects": len(projects), "snapshots": len(cuts), "forecasts": len(observations)},
        "metrics": {method: _metrics(observations, method) for method in methods},
        "observations": observations,
    }
