"""Compare saved baseline and revised evaluation artifacts without rerunning them."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

from evals import report
from evals import _unified_stages as stages
from rich.console import Console
from rich.table import Table


_BATCHES = ("aop", "rlpm", "shiro", "target")
_LIVE_TIMINGS = {
    "application_request": "Request latency (ms)",
    "pipeline": "Pipeline latency (ms)",
    "application_ttft": "Application TTFT (ms)",
    "generator_ttft": "Generator TTFT (ms)",
}
_NON_QUESTION_TIMINGS = {
    "evaluation",
    "setup_indexing",
    "result_serialization",
    "trace_upload_wait",
    "langsmith_usage_fetch",
}
_LIVE_USAGE = {
    "model_calls": "Model calls",
    "input_tokens": "Input tokens",
    "output_tokens": "Output tokens",
    "total_tokens": "Total tokens",
    "cost": "Model cost",
}


def _parse_batch_value(value: str, option: str) -> tuple[str, str]:
    batch, separator, item = value.partition("=")
    if not separator or batch not in _BATCHES or not item:
        raise argparse.ArgumentTypeError(
            f"{option} must be BATCH=VALUE, where BATCH is one of "
            f"{', '.join(_BATCHES)}"
        )
    return batch, item


def _parse_retry_options(values: list[str], option: str) -> dict[str, list[str]]:
    parsed: dict[str, list[str]] = defaultdict(list)
    for value in values:
        batch, item = _parse_batch_value(value, option)
        parsed[batch].append(item)
    return dict(parsed)


def _capture_path(results_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (results_root / path).resolve()


def _merge_failed_captures(
    primary: dict[str, Any],
    retry_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    questions = {item["question_key"]: item for item in primary["questions"]}
    replaced: set[str] = set()
    for retry_report in retry_reports:
        for retry_question in retry_report["questions"]:
            key = retry_question["question_key"]
            original = questions.get(key)
            if (
                original is None
                or original["capture_status"] != "failed"
                or retry_question["capture_status"] != "complete"
                or key in replaced
            ):
                continue
            questions[key] = retry_question
            replaced.add(key)
    result = dict(primary)
    result["questions"] = [questions[item["question_key"]] for item in primary["questions"]]
    return result


def _load_side(
    *,
    results_root: Path,
    batch: str,
    run_suffix: str,
    score_id: str,
    score_retries: dict[str, list[str]],
    capture_retries: dict[str, list[str]],
) -> dict[str, Any]:
    capture_dir = _capture_path(results_root, f"{batch}-{run_suffix}")
    primary = report._load_report_data(
        capture_dir,
        score_id,
        score_retries.get(batch, []),
    )
    retry_reports: list[dict[str, Any]] = []
    for retry_id in capture_retries.get(batch, []):
        retry_dir = _capture_path(results_root, retry_id)
        manifest = stages._load_capture_manifest(retry_dir)
        retry_batches = {question["batch"] for question in manifest["questions"]}
        if retry_batches and retry_batches != {batch}:
            raise ValueError(
                f"Capture retry {retry_id!r} contains batches "
                f"{', '.join(sorted(retry_batches))}; expected only {batch}"
            )
        retry_reports.append(report._load_report_data(retry_dir, score_id))
    return _merge_failed_captures(primary, retry_reports)


def _metric_definitions(
    before: dict[str, Any], after: dict[str, Any]
) -> list[tuple[str, str, str, str | None]]:
    definitions: list[tuple[str, str, str, str | None]] = []
    for evaluator in report._EVALUATORS:
        component, metrics = stages._EVALUATOR_TABLES[evaluator]
        for label, metric in metrics:
            definitions.append((component, evaluator, label, metric))

    all_questions = [*before["questions"], *after["questions"]]
    timing_names = {
        name
        for question in all_questions
        for name, value in (
            question.get("live_operations", {}).get("timings_ms") or {}
        ).items()
        if name not in _NON_QUESTION_TIMINGS
        and name not in _LIVE_TIMINGS
        and report._is_number(value)
    }
    for name in sorted(timing_names):
        definitions.append(
            (
                "Live",
                "Timing",
                (
                    f"{report._TIMING_LABELS.get(name, name.replace('_', ' ').title())}"
                    " (ms)"
                ),
                f"timing:{name}",
            )
        )
    for key, label in _LIVE_TIMINGS.items():
        if any(
            report._is_number(
                (question.get("live_operations", {}).get("timings_ms") or {}).get(key)
            )
            for question in all_questions
        ):
            definitions.append(("Live", "Timing", label, f"timing:{key}"))

    usage_names = {
        key
        for question in all_questions
        for key, value in report._operation_totals(
            question.get("live_operations")
        ).items()
        if key in _LIVE_USAGE and report._is_number(value)
    }
    for key, label in _LIVE_USAGE.items():
        if key in usage_names:
            definitions.append(("Live", "Usage", label, f"usage:{key}"))
    return definitions


def _question_metric(question: dict[str, Any], metric: str, evaluator: str) -> Any:
    if question["capture_status"] != "complete":
        return None
    if metric.startswith("timing:"):
        timing_name = metric.removeprefix("timing:")
        timings = question.get("live_operations", {}).get("timings_ms") or {}
        return timings.get(timing_name)
    if metric.startswith("usage:"):
        usage_name = metric.removeprefix("usage:")
        return report._operation_totals(question.get("live_operations")).get(
            usage_name
        )
    return (
        question.get("evaluators", {})
        .get(evaluator, {})
        .get("metrics", {})
        .get(metric, {})
        .get("score")
    )


def _paired_rows(
    before: dict[str, Any],
    after: dict[str, Any],
) -> list[dict[str, Any]]:
    before_questions = {item["question_key"]: item for item in before["questions"]}
    after_questions = {item["question_key"]: item for item in after["questions"]}
    paired_questions = sorted(before_questions.keys() & after_questions.keys())
    rows = []
    for component, evaluator, label, metric in _metric_definitions(before, after):
        pairs = []
        if metric is not None:
            for key in paired_questions:
                before_score = _question_metric(
                    before_questions[key], metric, evaluator
                )
                after_score = _question_metric(after_questions[key], metric, evaluator)
                if report._is_number(before_score) and report._is_number(after_score):
                    pairs.append((float(before_score), float(after_score)))
        before_mean = (
            sum(pair[0] for pair in pairs) / len(pairs) if pairs else None
        )
        after_mean = sum(pair[1] for pair in pairs) / len(pairs) if pairs else None
        rows.append(
            {
                "component": component,
                "metric": label,
                "before_mean": before_mean,
                "after_mean": after_mean,
                "delta": (
                    after_mean - before_mean
                    if before_mean is not None and after_mean is not None
                    else None
                ),
                "paired_n": len(pairs),
            }
        )
    return rows


def _format_number(value: Any) -> str:
    if not report._is_number(value):
        return "N/A"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _print_batch(
    batch: str,
    rows: list[dict[str, Any]],
    console: Console,
) -> None:
    table = Table(title=batch.upper())
    for label, justify in (
        ("Component", "left"),
        ("Metric", "left"),
        ("Before mean", "right"),
        ("After mean", "right"),
        ("Δ", "right"),
        ("Paired n", "right"),
    ):
        table.add_column(label, justify=justify, no_wrap=True)
    for row in rows:
        table.add_row(
            row["component"],
            row["metric"],
            _format_number(row["before_mean"]),
            _format_number(row["after_mean"]),
            _format_number(row["delta"]),
            str(row["paired_n"]),
        )
    console.print(table)


def _compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare saved baseline and revised evaluation artifacts using "
            "paired means; never reruns Kotaemon or evaluators."
        )
    )
    parser.add_argument("--results-root", type=Path, default=Path("results/evals"))
    parser.add_argument("--score-id", default="full-eval")
    parser.add_argument("--before-suffix", default="baseline")
    parser.add_argument("--after-suffix", default="revised-v1")
    parser.add_argument(
        "--batch",
        action="append",
        choices=_BATCHES,
        help="Compare one or more batches; defaults to all four.",
    )
    parser.add_argument(
        "--before-fill-from",
        action="append",
        default=[],
        metavar="BATCH=SCORE_ID",
        help="Fill failed metrics from a saved retry score run for this batch.",
    )
    parser.add_argument(
        "--after-fill-from",
        action="append",
        default=[],
        metavar="BATCH=SCORE_ID",
        help="Fill failed metrics from a saved retry score run for this batch.",
    )
    parser.add_argument(
        "--before-capture-retry",
        action="append",
        default=[],
        metavar="BATCH=RUN_ID",
        help="Replace failed before captures with successful captures from RUN_ID.",
    )
    parser.add_argument(
        "--after-capture-retry",
        action="append",
        default=[],
        metavar="BATCH=RUN_ID",
        help="Replace failed after captures with successful captures from RUN_ID.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _compare_parser()
    args = parser.parse_args(argv)
    selected_batches = args.batch or list(_BATCHES)
    if len(selected_batches) != len(set(selected_batches)):
        parser.error("--batch values must be unique")
    try:
        before_fill = _parse_retry_options(
            args.before_fill_from, "--before-fill-from"
        )
        after_fill = _parse_retry_options(args.after_fill_from, "--after-fill-from")
        before_capture_retry = _parse_retry_options(
            args.before_capture_retry, "--before-capture-retry"
        )
        after_capture_retry = _parse_retry_options(
            args.after_capture_retry, "--after-capture-retry"
        )
        results_root = args.results_root.expanduser()
        if not results_root.is_absolute():
            results_root = (Path.cwd() / results_root).resolve()
        console = Console(
            file=sys.stdout,
            force_terminal=False,
            no_color=True,
            width=160,
        )
        for batch in selected_batches:
            before = _load_side(
                results_root=results_root,
                batch=batch,
                run_suffix=args.before_suffix,
                score_id=args.score_id,
                score_retries=before_fill,
                capture_retries=before_capture_retry,
            )
            after = _load_side(
                results_root=results_root,
                batch=batch,
                run_suffix=args.after_suffix,
                score_id=args.score_id,
                score_retries=after_fill,
                capture_retries=after_capture_retry,
            )
            print(
                f"\n{batch.upper()}: {before['capture_run']} "
                f"({args.score_id}) → {after['capture_run']} ({args.score_id})"
            )
            _print_batch(batch, _paired_rows(before, after), console)
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
