"""Seeded schedule risk simulation; probabilities refer to end-of-day deadlines."""
from collections import Counter
from copy import deepcopy
from datetime import date
from functools import lru_cache
from importlib.metadata import version
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar_engine import schedule
from .predictors import (
    DEFAULT_CLASSIFIER_PATH, DEFAULT_REGRESSOR_PATH, build_distributions, eligible_history,
)


def _nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _iso(value):
    return date.fromisoformat(value)


def _named_items(items, label):
    seen = set()
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{label} entries must be a list of objects")
    for item in items:
        name = item.get("id")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError(f"missing or duplicate {label} id: {name!r}")
        seen.add(name)
    return seen


def _variant(snapshot, spec, active, resource_ids, deadlines):
    if unknown := spec.keys() - {"id", "description", "duration_changes", "extra_resources",
                                 "deadline_overrides", "extra_cost_rub"}:
        raise ValueError(f"unsupported scenario settings: {sorted(unknown)}")
    plan = deepcopy(snapshot)
    tasks = {task["id"]: task for task in plan["tasks"]}
    changes = spec.get("duration_changes", {})
    extras = spec.get("extra_resources", {})
    if (changes.keys() | extras.keys()) - active:
        raise ValueError("scenario refers to an unknown or completed task")
    for value in changes.values():
        if type(value) is not int:
            raise ValueError("duration_changes must contain integers in working days")
    for key, new_resources in extras.items():
        if not isinstance(new_resources, list) or set(new_resources) - resource_ids:
            raise ValueError(f"unknown resource assignment on {key}")
        t = tasks[key]
        assigned = list(t.get("resources", []))
        if t.get("resource"):
            assigned.append(t.pop("resource"))
        assigned.extend(new_resources)
        if len(set(assigned)) != len(assigned):
            raise ValueError(f"duplicate resource assignment on {key}")
        t["resources"] = assigned
    allowed_dates = dict(deadlines)
    overrides = spec.get("deadline_overrides", {})
    if overrides.keys() - deadlines.keys():
        raise ValueError("scenario overrides an unknown milestone deadline")
    allowed_dates.update({k: _iso(v) for k, v in overrides.items()})
    cost = spec.get("extra_cost_rub")
    if cost is not None and (type(cost) not in (int, float) or not np.isfinite(cost) or cost < 0):
        raise ValueError("extra_cost_rub must be finite and nonnegative")
    return plan, changes, allowed_dates


def _dates_for_draws(plan, task_draws, package_draws, runs, milestones):
    task_ids, package_ids = tuple(task_draws), tuple(package_draws)
    milestone_tasks = tuple(milestones.values())

    @lru_cache(maxsize=4096)
    def solve(durations, waits):
        finishes = schedule(plan, dict(zip(task_ids, durations)), dict(zip(package_ids, waits)))
        return tuple(finishes[k].toordinal() for k in milestone_tasks)

    samples = np.empty((runs, len(milestones)), dtype=np.int32)
    for index in range(runs):
        d = tuple(int(task_draws[k][index]) for k in task_ids)
        p = tuple(int(package_draws[k][index]) for k in package_ids)
        samples[index] = solve(d, p)
    return {key: samples[:, i] for i, key in enumerate(milestones)}


def _summarize(dates, deadlines, original_deadlines, baseline):
    metrics = {}
    for key, samples in dates.items():
        target = deadlines[key].toordinal()
        orig = original_deadlines[key].toordinal()
        on_time = float(np.mean(samples <= target))
        at_orig = float(np.mean(samples <= orig))
        p50, p80 = np.quantile(samples, [0.5, 0.8], method="inverted_cdf")
        metrics[key] = {
            "deadline": deadlines[key].isoformat(), "p_on_time": on_time,
            "p_late": 1 - on_time,
            "p50_finish": date.fromordinal(int(p50)).isoformat(),
            "p80_finish": date.fromordinal(int(p80)).isoformat(),
            "p_on_time_at_original_deadline": at_orig,
            "gain_pp_at_original_deadline": round(100 * (at_orig - np.mean(baseline[key] <= orig)), 6),
        }
    return metrics


def _checkpoint_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _describe_package(distribution):
    counts = Counter(int(day) for day in distribution.positive_days)
    return {
        "method": distribution.source,
        "p_wait": distribution.p_wait,
        "positive_history_count": len(distribution.positive_days),
        "positive_wait_days": [{"days": day, "count": count} for day, count in sorted(counts.items())],
    }


def forecast(snapshot, history, *, runs=5000, seed=42, method="tabicl", model_path=None,
             classifier_model_path=None):
    """Return a JSON-serializable report, eligible records, and replay settings."""
    if _nonnegative_int(runs, "runs") < 1:
        raise ValueError("runs must be positive")
    _nonnegative_int(seed, "seed")
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a JSON object")
    if not isinstance(snapshot.get("project_id"), str) or not snapshot["project_id"].strip():
        raise ValueError("project_id is required")
    _iso(snapshot["as_of"])
    tasks = _named_items(snapshot["tasks"], "task")
    packages = _named_items(snapshot.get("packages", []), "package")
    resource_ids = _named_items(snapshot.get("resources", []), "resource")
    milestones = snapshot.get("milestones", {})
    if not milestones or set(milestones.values()) - tasks or set(milestones) != set(snapshot["deadlines"]):
        raise ValueError("milestones must reference tasks and each needs exactly one deadline")
    deadlines = {k: _iso(v) for k, v in snapshot["deadlines"].items()}
    active = {t["id"] for t in snapshot["tasks"] if t.get("status") != "done"}
    specs = snapshot.get("scenarios", [])
    if "baseline" in _named_items(specs, "scenario"):
        raise ValueError("'baseline' is reserved")
    variants = [_variant(snapshot, s, active, resource_ids, deadlines) for s in specs]
    rules = snapshot.get("risk_rules", [])
    _named_items(rules, "risk")
    for rule in rules:
        if rule["kind"] not in {"task", "package"}:
            raise ValueError("risk kind must be task or package")
        if rule["source_id"] not in (active if rule["kind"] == "task" else packages):
            raise ValueError("risk rule refers to an unknown source")
        threshold = _nonnegative_int(rule["threshold_days"], "threshold_days")
        if rule["kind"] == "task" and threshold == 0:
            raise ValueError("task risk threshold must be positive")

    used = pd.DataFrame(columns=["kind", "group"]) if method == "expert" else eligible_history(snapshot, history)
    task_distributions, package_distributions = build_distributions(
        snapshot, used, method=method, model_path=model_path, classifier_model_path=classifier_model_path
    )
    rng = np.random.default_rng(seed)

    def draw(distributions):
        return {key: distributions[key].sample(rng.random(runs)) for key in sorted(distributions)}

    work, waits = draw(task_distributions), draw(package_distributions)
    base = _dates_for_draws(snapshot, work, waits, runs, milestones)
    alternatives = {}
    for spec, (plan, changes, dates) in zip(specs, variants):
        durations = {k: np.maximum(1, v + changes.get(k, 0)) for k, v in work.items()}
        sim = _dates_for_draws(plan, durations, waits, runs, milestones)
        alternatives[spec["id"]] = {
            "description": spec.get("description", ""), "extra_cost_rub": spec.get("extra_cost_rub"),
            "milestones": _summarize(sim, dates, deadlines, base),
        }

    risks = []
    for rule in rules:
        is_task = rule["kind"] == "task"
        key, cap = rule["source_id"], rule["threshold_days"]
        source = (work if is_task else waits)[key]
        capped = np.minimum(source, cap)
        counter = _dates_for_draws(snapshot, {**work, key: capped} if is_task else work,
                                   waits if is_task else {**waits, key: capped}, runs, milestones)
        sensitivity = {}
        for m in milestones:
            deadline = deadlines[m].toordinal()
            pp = 100 * (np.mean(counter[m] <= deadline) - np.mean(base[m] <= deadline))
            p80 = np.quantile(counter[m], .80, method="inverted_cdf")
            sensitivity[m] = {
                "gain_pp_if_capped": round(float(pp), 6),
                "p80_finish_if_capped": date.fromordinal(int(p80)).isoformat(),
                "mean_days_earlier_if_capped": float(np.mean(base[m] - counter[m])),
            }
        risks.append({**rule, "p_event": float(np.mean(source > cap)), "milestones": sensitivity})

    versions = {n: version(n) for n in ("moncapro", "numpy", "pandas")}
    regressor_hash = classifier_hash = None
    if method == "tabicl":
        if any(dist.source == "tabicl_regressor" for dist in task_distributions.values()):
            regressor_hash = _checkpoint_sha256(model_path or DEFAULT_REGRESSOR_PATH)
        if any(dist.source == "tabicl_classifier" for dist in package_distributions.values()):
            classifier_hash = _checkpoint_sha256(classifier_model_path or DEFAULT_CLASSIFIER_PATH)
        if regressor_hash or classifier_hash:
            versions.update({n: version(n) for n in ("tabicl", "torch", "scikit-learn")})
    settings = {
        "method": method, "runs": runs, "seed": seed, "engine_version": "0.2.0",
        "dependency_versions": versions, "model_sha256": regressor_hash, "classifier_sha256": classifier_hash,
    }
    result = {"project_id": snapshot["project_id"], "snapshot_id": snapshot.get("snapshot_id"),
              "as_of": snapshot["as_of"], "settings": settings,
              "history_counts": {f"{kind}/{group}": int(count) for (kind, group), count in
                                 used.groupby(["kind", "group"]).size().items()},
              "baseline": _summarize(base, deadlines, deadlines, base),
              "scenarios": alternatives, "risk_register": risks}
    if method == "tabicl":
        result["package_forecasts"] = {key: _describe_package(dist) for key, dist in package_distributions.items()}
    rows = used.astype(object).where(used.notna(), None).to_dict(orient="records")
    return result, rows, settings
