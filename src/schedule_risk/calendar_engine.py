"""Resource-constrained scheduling of remaining work using MoncaPro 0.2.0."""

from datetime import date, datetime, time, timedelta
from graphlib import TopologicalSorter

from moncapro.models.cpm import CPMCalculator
from moncapro.models.project import Project
from moncapro.models.resources import Resource
from moncapro.models.tasks import SimpleTask
from moncapro.work_calendar import WorkCalendar


def _date(value, field: str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        except ValueError:
            pass
    raise ValueError(f"{field}: expected YYYY-MM-DD")


def _integer(value, field: str, minimum: int | None = None) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{field}: invalid whole working-day or capacity value {value!r}")
    return value


def _by_id(rows, field: str) -> dict:
    if not isinstance(rows, list):
        raise ValueError(f"{field}: expected a list")
    result = {}
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"{field}: invalid or duplicate id {key!r}")
        result[key] = row
    return result


def _references(task: dict, field: str) -> list[str]:
    refs = task.get(field, [])
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        raise ValueError(f"{task['id']}.{field}: expected an array of IDs")
    if len(refs) != len(set(refs)):
        raise ValueError(f"{task['id']}.{field}: duplicate ID")
    return refs


def schedule(
    snapshot: dict,
    remaining_days: dict[str, int],
    package_delays: dict[str, int],
    duration_changes: dict[str, int] | None = None,
) -> dict[str, date]:
    """Return inclusive finish dates for all tasks for one deterministic draw.

    Positive integer efforts describe remaining work from the end of as_of.
    Every package delay represents a single release gate shared by all consumers.
    A resource pool provides capacity parallel slots; each active task occupies
    one slot per assigned pool for its entire remaining work. An in-progress
    task can be rescheduled. MoncaPro chooses eligible tasks by earliest
    available start, then minimum latest start, then input order.
    """
    as_of = _date(snapshot.get("as_of"), "as_of")
    holidays = frozenset(_date(day, "holiday").isoformat() for day in snapshot.get("holidays", []))
    calendar = WorkCalendar(skip_weekends=True, holidays=holidays)
    tasks = _by_id(snapshot.get("tasks"), "tasks")
    if not tasks:
        raise ValueError("tasks: empty schedule")
    resources = _by_id(snapshot.get("resources", []), "resources")
    pools = []
    for key, resource in resources.items():
        if resource.keys() - {"id", "capacity", "name"}:
            raise ValueError(f"{key}: unsupported resource fields")
        count = _integer(resource.get("capacity", 1), f"{key}.capacity", 1)
        pools.append(Resource(id=key, count=count))

    duration_changes = {} if duration_changes is None else duration_changes
    unknown = (remaining_days.keys() | duration_changes.keys()) - tasks.keys()
    if unknown:
        raise ValueError(f"Unknown task IDs in sampled durations: {sorted(unknown)}")
    package_ids = (
        _by_id(snapshot["packages"], "packages").keys()
        if "packages" in snapshot else package_delays.keys()
    )
    if unknown_packages := package_delays.keys() - package_ids:
        raise ValueError(f"Unknown package IDs in sampled delays: {sorted(unknown_packages)}")
    for key, value in package_delays.items():
        _integer(value, f"package_delays.{key}", 0)

    graph = {}
    facts = {}
    durations = {}
    assignments = {}
    for key, task in tasks.items():
        status = task.get("status")
        if status not in ("done", "open", "in_progress"):
            raise ValueError(f"{key}: invalid status {status!r}")
        predecessors = _references(task, "predecessors")
        if missing := set(predecessors) - tasks.keys():
            raise ValueError(f"{key}: unknown predecessors {sorted(missing)}")
        graph[key] = predecessors
        packages = _references(task, "packages")
        if missing := set(packages) - package_ids:
            raise ValueError(f"{key}: unknown packages {sorted(missing)}")
        assigned = list(_references(task, "resources"))
        single = task.get("resource")
        if single is not None:
            if not isinstance(single, str):
                raise ValueError(f"{key}: resource must be an ID")
            if single not in assigned:
                assigned.append(single)
        if missing := set(assigned) - resources.keys():
            raise ValueError(f"{key}: unknown resources {sorted(missing)}")
        assignments[key] = assigned
        if status == "done":
            facts[key] = _date(task.get("actual_finish"), f"{key}.actual_finish")
            if facts[key] > as_of:
                raise ValueError(f"{key}: actual_finish is after as_of")
            if _integer(task.get("planned_remaining", 0), f"{key}.planned_remaining") != 0:
                raise ValueError(f"{key}: completed work has nonzero planned remaining work")
            if key in duration_changes or _integer(remaining_days.get(key, 0), key) != 0:
                raise ValueError(f"{key}: completed work cannot be rescheduled")
            continue
        if task.get("actual_finish") is not None:
            raise ValueError(f"{key}: actual_finish requires done status")
        planned = _integer(task.get("planned_remaining"), f"{key}.planned_remaining", 1)
        sampled = _integer(remaining_days.get(key, planned), f"remaining_days.{key}", 1)
        adjustment = _integer(duration_changes.get(key, 0), f"duration_changes.{key}")
        durations[key] = _integer(sampled + adjustment, f"{key}.adjusted_remaining", 1)

    # Validate the complete graph, including finished tasks removed from CPM.
    tuple(TopologicalSorter(graph).static_order())
    for key, predecessors in graph.items():
        if tasks[key]["status"] == "open":
            continue
        for previous in predecessors:
            if previous not in facts or (key in facts and facts[previous] > facts[key]):
                raise ValueError(f"{key}: predecessor {previous} conflicts with actual status")
    if not durations:
        return facts

    # Internal integer IDs keep arbitrary 1C references separate from synthetic gates
    # and MoncaPro's legacy reserved string prefixes.
    ids = {key: number for number, key in enumerate(durations)}
    successors = {key: [] for key in durations}
    consumers: dict[str, list[int]] = {}
    for key in durations:
        for previous in graph[key]:
            if previous in durations:
                successors[previous].append(ids[key])
        for package in tasks[key].get("packages", []):
            if package not in package_delays:
                raise ValueError(f"{key}: missing delay for package {package}")
            consumers.setdefault(package, []).append(ids[key])

    work = [
        SimpleTask(
            id=ids[key], name=key, duration=f"{effort}d", successors=successors[key],
            resources=assignments[key],
        )
        for key, effort in durations.items()
    ]
    for package, gates in consumers.items():
        delay = package_delays[package]
        if delay:
            work.append(SimpleTask(id=len(work), name=package, duration=f"{delay}d", successors=gates))
    start = calendar.next_work_start(datetime.combine(as_of + timedelta(days=1), time.min))
    result = CPMCalculator(
        Project(project="forecast", tasks=work, resources=pools),
        start_date=start, calendar=calendar, leveling_rule="min_latest_start",
    ).calculate()
    finishes = {key: result.tasks[number].fez for key, number in ids.items()}
    dates = {end: result.date_at(end, is_end=True).date() for end in set(finishes.values())}
    return facts | {key: dates[end] for key, end in finishes.items()}
