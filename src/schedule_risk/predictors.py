"""Point-in-time distributions of remaining whole working days.

CSV inputs use ISO calendar dates. A label becomes available at the end of
resolved_at. Keep one labeled observation per comparable historical snapshot.
Rows of the project being forecast are held out if project IDs are available.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# Tail sampling is bounded at the fitted 1st and 99th percentiles.
_QUANTILES = np.array([.01, .05, .10, .25, .50, .75, .90, .95, .99])
_NUMERIC_FEATURES = ("planned_remaining", "elapsed_days", "cost", "work_volume",
                     "effort_hours", "team_size")
_REQUIRED = {"kind", "group", "observed_at", "resolved_at", "remaining_days"}


def _uniforms(values):
    u = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(u) & (u >= 0) & (u <= 1)):
        raise ValueError("uniforms must be finite numbers in [0, 1]")
    return u


@dataclass(frozen=True)
class Distribution:
    values: np.ndarray
    minimum: int
    probabilities: np.ndarray | None = None

    def sample(self, uniforms) -> np.ndarray:
        """Use supplied common random numbers; never uses global RNG state."""
        u = _uniforms(uniforms)
        if self.probabilities is None:
            indexes = np.minimum(np.floor(u * len(self.values)).astype(int), len(self.values) - 1)
            return self.values[indexes].astype(int)
        interpolated = np.interp(u, self.probabilities, self.values)
        return np.maximum(self.minimum, np.floor(interpolated + 0.5)).astype(int)


@dataclass(frozen=True)
class TriangularDays:
    optimistic: int
    most_likely: int
    pessimistic: int

    def sample(self, uniforms) -> np.ndarray:
        u = _uniforms(uniforms)
        lo, mode, hi = self.optimistic, self.most_likely, self.pessimistic
        if lo == hi:
            return np.full(u.shape, lo, dtype=int)
        width = hi - lo
        days = np.where(u < (mode - lo) / width,
                        lo + np.sqrt(u * width * (mode - lo)),
                        hi - np.sqrt((1 - u) * width * (hi - mode)))
        return np.floor(days + 0.5).astype(int)


@dataclass(frozen=True)
class EventDelay:
    probability: float
    days: int

    def sample(self, uniforms) -> np.ndarray:
        u = _uniforms(uniforms)
        if self.probability == 0:
            return np.zeros(u.shape, dtype=int)
        return np.where(u >= 1 - self.probability, self.days, 0)


def _requests(snapshot, *, require_groups=True):
    result = {"task": [], "package": []}
    for kind in result:
        seen = set()
        for record in snapshot.get(kind + "s", []):
            if kind == "task" and record.get("status") == "done":
                continue
            key, group = record.get("id"), record.get("group")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Invalid or duplicate {kind} id: {key!r}")
            if require_groups:
                if not isinstance(group, str) or not group.strip():
                    raise ValueError(f"Missing group for {kind} {key}")
                record = dict(record, group=group.strip())
            seen.add(key)
            result[kind].append(record)
    return result


def _expert_distributions(snapshot):
    requests = _requests(snapshot, require_groups=False)
    tasks, packages = {}, {}
    for task in requests["task"]:
        estimates = task.get("expert_days")
        if (not isinstance(estimates, list) or len(estimates) != 3
                or any(type(day) is not int or day < 1 for day in estimates)
                or estimates != sorted(estimates)):
            raise ValueError(f"{task['id']}.expert_days must contain three ordered positive integers")
        tasks[task["id"]] = TriangularDays(*estimates)
    for package in requests["package"]:
        delay = package.get("expert_delay")
        if not isinstance(delay, dict) or delay.keys() != {"probability", "days"}:
            raise ValueError(f"{package['id']}.expert_delay requires probability and days")
        p, days = delay["probability"], delay["days"]
        if type(p) not in (int, float) or not 0 <= p <= 1 or type(days) is not int or days < 0:
            raise ValueError(f"{package['id']}.expert_delay requires p in [0,1] and whole days >= 0")
        packages[package["id"]] = EventDelay(p, days)
    return tasks, packages


def eligible_history(snapshot, history: pd.DataFrame) -> pd.DataFrame:
    """Select comparable records known by the forecast date without mutating the CSV.

    Unknown outcome dates are pending and excluded. If project_id is supplied
    on both sides, rows with an unknown or matching project ID are excluded.
    Without project IDs this function can only enforce a chronological split.
    """
    if missing := _REQUIRED.difference(history.columns):
        raise ValueError(f"Missing history columns: {', '.join(sorted(missing))}")
    requests = _requests(snapshot)
    cohorts = {(kind, item["group"]) for kind, records in requests.items() for item in records}
    data = history.copy()
    for col in ("kind", "group"):
        data[col] = data[col].astype("string").str.strip()
    data = data.loc[[key in cohorts for key in zip(data["kind"], data["group"])]].copy()
    project = snapshot.get("project_id")
    if project is not None and "project_id" in data:
        ids = data["project_id"].astype("string").str.strip()
        data = data.loc[ids.notna() & (ids != "") & (ids != str(project).strip())].copy()

    as_of = pd.to_datetime(snapshot["as_of"], format="%Y-%m-%d", errors="raise")
    for col in ("observed_at", "resolved_at"):
        data[col] = pd.to_datetime(data[col], format="%Y-%m-%d", errors="raise")
    if data["observed_at"].isna().any():
        raise ValueError("Missing observed_at for a historical record")
    data = data.loc[(data["observed_at"] <= as_of) & (data["resolved_at"] <= as_of)].copy()
    if (data["observed_at"] > data["resolved_at"]).any():
        raise ValueError("resolved_at precedes observed_at")

    y = pd.to_numeric(data["remaining_days"], errors="raise")
    minimum = np.where(data["kind"] == "task", 1, 0)
    if not np.all(np.isfinite(y) & (y >= minimum) & (y == np.floor(y))):
        raise ValueError("remaining_days must be whole working days: task >= 1, package >= 0")
    data["remaining_days"] = y.astype("int64")
    for col in ("observed_at", "resolved_at"):
        data[col] = data[col].dt.strftime("%Y-%m-%d")
    return data.reset_index(drop=True)


def _feature_frames(training, queries):
    frames = []
    for source in (training, pd.DataFrame(queries)):
        x = source.reindex(columns=("group", "contractor_group", *_NUMERIC_FEATURES)).copy()
        x["group"] = x["group"].astype(str)
        contractors = x["contractor_group"].astype("string").str.strip()
        x["contractor_group"] = contractors.astype(object).where(contractors.notna() & contractors.ne(""), np.nan)
        for col in _NUMERIC_FEATURES:
            x[col] = pd.to_numeric(x[col], errors="raise").astype(float)
            if not np.all(x[col].isna() | (np.isfinite(x[col]) & (x[col] >= 0))):
                raise ValueError(f"{col} must be nonnegative and finite when supplied")
        frames.append(x)
    # TabICL cannot learn from a field with no known historical values.
    columns = frames[0].columns[frames[0].notna().any()]
    return frames[0][columns], frames[1][columns]


def build_distributions(snapshot: dict, history: pd.DataFrame, method="empirical", model_path=None):
    """Build task and package distributions once per snapshot, before simulation.

    The empirical forecast samples actual observations from the exact (kind,
    group) cohort. The optional TabICL regressor processes all supported cohorts
    together, separately for work and input packages. Both methods require at
    least two eligible labels per requested cohort (not a quality guarantee).
    Expert mode uses only explicit three-point durations and binary event delays.
    """
    if method == "expert":
        return _expert_distributions(snapshot)
    if method not in ("empirical", "tabicl"):
        raise ValueError(f"Unknown prediction method: {method}")
    if method == "tabicl":
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError("TabICL requires a local v2 regressor checkpoint")
        try:
            from tabicl import TabICLRegressor
        except ImportError as exc:
            raise ImportError("Install the tabicl optional dependency before offline use") from exc

    data = eligible_history(snapshot, history)
    results = {"task": {}, "package": {}}
    for kind, requests in _requests(snapshot).items():
        if not requests:
            continue
        training = data.loc[data["kind"] == kind]
        groups = training.groupby("group")["remaining_days"]
        counts = groups.size()
        for name in sorted({item["group"] for item in requests}):
            if counts.get(name, 0) < 2:
                raise ValueError(f"At least 2 eligible records required for {kind} group {name!r}")
        minimum = 1 if kind == "task" else 0
        if method == "empirical":
            for item in requests:
                values = np.sort(groups.get_group(item["group"]).to_numpy(dtype=int))
                results[kind][item["id"]] = Distribution(values, minimum)
            continue

        x_train, x_query = _feature_frames(training, requests)
        y = training["remaining_days"].to_numpy(dtype=float)
        if y.min() == y.max():
            forecast = np.full((len(requests), len(_QUANTILES)), y[0])
        else:
            regressor = TabICLRegressor(model_path=str(model_path), allow_auto_download=False,
                                        device="cpu", random_state=42)
            regressor.fit(x_train, y)
            forecast = np.asarray(regressor.predict(x_query, output_type="quantiles",
                                                    alphas=_QUANTILES.tolist()), dtype=float)
        if forecast.shape != (len(requests), len(_QUANTILES)) or not np.isfinite(forecast).all():
            raise ValueError("TabICL returned invalid duration quantiles")
        for item, values in zip(requests, forecast):
            results[kind][item["id"]] = Distribution(np.sort(values), minimum, _QUANTILES)
    return results["task"], results["package"]
