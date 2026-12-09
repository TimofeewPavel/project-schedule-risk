"""Batch entry points for local project risk analysis."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd

from .forecast import forecast
from .predictors import DEFAULT_CLASSIFIER_PATH, DEFAULT_REGRESSOR_PATH
from .storage import load_run, store_run


def _options(parser, *, require_history=True):
    parser.add_argument("--history", type=Path, required=require_history, help="CSV of historical observations")
    parser.add_argument("--runs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", type=Path, help=f"Local TabICL v2 regressor weights (default: {DEFAULT_REGRESSOR_PATH})")
    parser.add_argument("--classifier-model-path", type=Path,
                        help=f"Local TabICL v2 classifier weights (default: {DEFAULT_CLASSIFIER_PATH})")


def _parser():
    parser = argparse.ArgumentParser(description="Local project schedule risk analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("forecast", help="Simulate a project snapshot")
    run.add_argument("--snapshot", type=Path, required=True)
    _options(run, require_history=False)
    run.add_argument("--method", choices=("empirical", "tabicl", "expert"), default="tabicl",
                     help="Forecast method (default: tabicl)")
    run.add_argument("--store", action="store_true", help="Archive the calculation in PostgreSQL")

    backtest = commands.add_parser("backtest", help="Evaluate past forecasts against actual dates")
    backtest.add_argument("--cases", type=Path, required=True, help="JSON manifest with actual finishes")
    _options(backtest)
    backtest.add_argument("--method", choices=("empirical", "tabicl", "both"), default="tabicl",
                     help="Forecast method (default: tabicl)")

    show = commands.add_parser("show-run", help="Read a complete archived calculation")
    show.add_argument("run_id")
    for cmd in (run, backtest, show):
        cmd.add_argument("--output", type=Path, help="Output JSON file (default: standard output)")
    return parser


def _dsn():
    value = os.environ.get("SCHEDULE_RISK_DSN")
    if not value:
        raise ValueError("Set SCHEDULE_RISK_DSN to use PostgreSQL storage")
    return value


def _emit(result, output):
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if output is None:
        sys.stdout.write(payload)
        return
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                     delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temp_path.replace(output)
        finally:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        inputs = [getattr(args, field, None) for field in
                  ("history", "snapshot", "cases", "model_path", "classifier_model_path")]
        if getattr(args, "method", None) in ("tabicl", "both"):
            inputs.extend((args.model_path or DEFAULT_REGRESSOR_PATH,
                           args.classifier_model_path or DEFAULT_CLASSIFIER_PATH))
        if args.output and any(p and p.resolve() == args.output.resolve() for p in inputs):
            raise ValueError("Output must be distinct from the input files")
        if args.command == "show-run":
            report = load_run(_dsn(), args.run_id)
        else:
            if args.method == "expert":
                if args.history is not None:
                    raise ValueError("Expert mode reads assumptions from the snapshot. Omit --history")
                history = None
            else:
                if args.history is None:
                    raise ValueError("--history is required for this method")
                history = pd.read_csv(args.history, dtype={k: "string" for k in ("project_id", "group", "kind")})
            if args.command == "forecast":
                snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
                dsn = _dsn() if args.store else None
                report, rows, settings = forecast(
                    snapshot, history, runs=args.runs, seed=args.seed, method=args.method,
                    model_path=args.model_path, classifier_model_path=args.classifier_model_path,
                )
                if dsn:
                    run_id = store_run(dsn, snapshot, rows, settings, report)
                    report = {**report, "run_id": run_id}
            else:
                from .backtest import evaluate, load_cases

                cases = load_cases(args.cases)
                methods = ("empirical", "tabicl") if args.method == "both" else (args.method,)
                report = evaluate(cases, history, methods=methods, runs=args.runs,
                                  seed=args.seed, model_path=args.model_path,
                                  classifier_model_path=args.classifier_model_path)
        _emit(report, args.output)
        return 0
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"schedule-risk: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
