"""Print a read-only report from saved capture and score artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

from evals import run_unified as core
from evals import _unified_stages as stages
from rich.console import Console
from rich.table import Table


_EVALUATORS = tuple(core._EVALUATORS)
_TIMING_LABELS = {
    "query_embedding": "Query embed",
    "search": "Search",
    "retrieval": "Retrieval",
    "reranking": "Reranking",
    "evidence_preparation": "Evidence prep",
    "answer_generation": "Answer gen",
    "generator": "Generator",
    "answer_stream": "Answer stream",
    "citation_processing": "Citation",
}
_NON_STAGE_TIMINGS = {
    "application_request",
    "application_ttft",
    "generator_ttft",
    "pipeline",
    "setup_indexing",
    "evaluation",
    "result_serialization",
    "trace_upload_wait",
    "langsmith_usage_fetch",
}


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read {label} {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is invalid JSON ({path}): {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object ({path})")
    return value


def _safe_child(root: Path, *parts: str) -> Path:
    root = root.resolve()
    candidate = root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Artifact path escapes its run directory: {candidate}"
        ) from exc
    return candidate


def _score_question_dir(score_dir: Path, question: dict[str, Any]) -> Path:
    return _safe_child(
        score_dir,
        "questions",
        question["batch"],
        core._safe_stem(question["question_id"]),
    )


def _load_score_run(capture_dir: Path, score_id: str) -> dict[str, Any]:
    stages._validate_id(score_id, "--score-id/--fill-from")
    score_dir = capture_dir / "scores" / score_id
    summary = _read_json(score_dir / "summary.json", f"score summary {score_id!r}")
    settings = summary.get("settings")
    selected_evaluators = (
        settings.get("evaluators", []) if isinstance(settings, dict) else []
    )
    selection = summary.get("selection")
    selected_questions = (
        set(selection.get("questions", [])) if isinstance(selection, dict) else set()
    )

    rows_by_question = {
        row["question_key"]: row
        for row in summary.get("results", [])
        if isinstance(row, dict) and isinstance(row.get("question_key"), str)
    }
    failures_by_question: dict[str, list[dict[str, Any]]] = {}
    for failure in summary.get("failures", []):
        if not isinstance(failure, dict) or not isinstance(
            failure.get("question"), str
        ):
            continue
        failures_by_question.setdefault(failure["question"], []).append(failure)
    return {
        "score_id": score_id,
        "score_dir": score_dir,
        "summary": summary,
        "selected_evaluators": set(selected_evaluators),
        "selected_questions": selected_questions,
        "rows_by_question": rows_by_question,
        "failures_by_question": failures_by_question,
        "question_data": {},
    }


def _load_score_question(
    run: dict[str, Any], capture_question: dict[str, Any]
) -> dict[str, Any]:
    key = capture_question["question_key"]
    if key in run["question_data"]:
        return run["question_data"][key]
    score_dir = run["score_dir"]
    question_dir = _score_question_dir(score_dir, capture_question)
    row = run["rows_by_question"].get(key, {})
    combined_path = _safe_child(question_dir, "combined.json")
    combined: dict[str, Any] = {}
    if combined_path.is_file():
        combined = _read_json(combined_path, f"{run['score_id']} combined score")

    evaluator_details = combined.get("evaluators")
    if not isinstance(evaluator_details, dict):
        evaluator_details = {}
    if not evaluator_details:
        for name in _EVALUATORS:
            path = _safe_child(question_dir, "evaluators", f"{name}.json")
            if path.is_file():
                evaluator_details[name] = _read_json(
                    path, f"{run['score_id']} {name} score"
                )

    operations = combined.get("scoring_operations")
    if not isinstance(operations, dict):
        operations = None
        for name in _EVALUATORS:
            path = _safe_child(question_dir, "evaluators", f"{name}.json")
            if not path.is_file():
                continue
            detail = _read_json(path, f"{run['score_id']} {name} score")
            candidate = detail.get("scoring_operations")
            if isinstance(candidate, dict):
                operations = candidate
                break

    result = {
        "row": row,
        "failures": run["failures_by_question"].get(key, []),
        "combined": combined,
        "evaluators": evaluator_details,
        "operations": operations,
        "selected": (
            key in run["selected_questions"]
            if run["selected_questions"]
            else key in run["rows_by_question"]
        ),
    }
    run["question_data"][key] = result
    return result


def _metric_payload(evaluator: str, metric: str, detail: dict[str, Any]) -> Any:
    if evaluator == "retriever":
        return (detail.get("evaluation") or {}).get(metric)
    if evaluator == "generator":
        return detail.get(metric)
    if evaluator in {"pipeline", "safety"}:
        return (detail.get("metrics") or {}).get(metric)
    if evaluator == "application":
        return detail.get(metric)
    if evaluator == "role":
        return detail
    if evaluator == "style":
        return (detail.get("style") or {}).get(metric)
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _failure_entries(run_question: dict[str, Any]) -> list[dict[str, Any]]:
    entries = run_question.get("failures") or run_question["row"].get("failures", [])
    return [entry for entry in entries if isinstance(entry, dict)]


def _matching_failure(
    failures: list[dict[str, Any]], evaluator: str, metric: str
) -> dict[str, Any] | None:
    metric_stage = f"evaluator:{evaluator}.{metric}"
    evaluator_stage = f"evaluator:{evaluator}"
    return next(
        (
            entry
            for entry in failures
            if entry.get("stage") in {metric_stage, evaluator_stage}
        ),
        None,
    )


def _metric_status(
    capture_status: str,
    run: dict[str, Any],
    run_question: dict[str, Any],
    evaluator: str,
    metric: str,
    detail: dict[str, Any],
) -> str:
    if capture_status != "complete":
        return "skipped"
    if not run_question["selected"] or evaluator not in run["selected_evaluators"]:
        return "skipped"

    payload = _metric_payload(evaluator, metric, detail)
    payload_status = payload.get("status") if isinstance(payload, dict) else None
    if payload_status == "failed":
        return "failed"
    if payload_status == "skipped" or detail.get("status") == "skipped":
        return "skipped"
    if _matching_failure(_failure_entries(run_question), evaluator, metric):
        return "failed"
    if detail.get("status") == "failed":
        return "failed"
    return "unavailable"


def _score_for_metric(evaluator: str, metric: str, detail: dict[str, Any]) -> Any:
    return stages._individual_metric_score(evaluator, metric, detail)


def _format_score_cell(metric: dict[str, Any], evaluator: str) -> str:
    score = metric.get("score")
    if not _is_number(score):
        return {
            "failed": "FAILED",
            "skipped": "SKIPPED",
            "unavailable": "N/A",
        }.get(metric.get("status"), "N/A")
    rendered = f"{score:.3f}"
    if evaluator == "safety":
        passed = metric.get("passed")
        rendered += (
            " (pass)" if passed is True else " (fail)" if passed is False else ""
        )
    if metric.get("recovered"):
        rendered += "*"
    return rendered


def _operation_totals(operations: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(operations, dict):
        return {
            "evaluation_ms": None,
            "model_calls": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cost": None,
        }
    timings = operations.get("timings_ms") or {}
    calls = operations.get("model_calls")
    if not isinstance(calls, list):
        calls = []

    def sum_usage(key: str) -> int | None:
        values = [
            call["usage"][key]
            for call in calls
            if isinstance(call, dict)
            and isinstance(call.get("usage"), dict)
            and _is_number(call["usage"].get(key))
        ]
        return sum(values) if values else None

    costs = [
        call["cost"]
        for call in calls
        if isinstance(call, dict) and _is_number(call.get("cost"))
    ]
    return {
        "evaluation_ms": timings.get("evaluation"),
        "model_calls": len(calls) if "model_calls" in operations else None,
        "input_tokens": sum_usage("input_tokens"),
        "output_tokens": sum_usage("output_tokens"),
        "total_tokens": sum_usage("total_tokens"),
        "cost": sum(costs) if costs else None,
    }


def _load_report_data(
    capture_dir: Path,
    score_id: str,
    fill_from: list[str] | None = None,
) -> dict[str, Any]:
    manifest = stages._load_capture_manifest(capture_dir)
    baseline = _load_score_run(capture_dir, score_id)
    retries = [_load_score_run(capture_dir, retry_id) for retry_id in (fill_from or [])]
    questions: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    aggregates: dict[str, list[float]] = {name: [] for name in core._METRIC_NAMES}

    for capture_question in manifest["questions"]:
        key = capture_question["question_key"]
        capture_path = stages._capture_artifact_path(capture_dir, capture_question)
        capture_data = (
            _read_json(capture_path, f"capture artifact for {key}")
            if capture_path.is_file()
            else {}
        )
        capture_status = capture_data.get(
            "capture_status", capture_question.get("capture_status", "unavailable")
        )
        if capture_status not in {"complete", "failed", "pending"}:
            capture_status = "unavailable"
        baseline_question = _load_score_question(baseline, capture_question)
        retry_questions = [
            (run, _load_score_question(run, capture_question)) for run in retries
        ]
        evaluator_rows: dict[str, dict[str, Any]] = {}
        question_failed_stages: list[dict[str, str]] = []

        for evaluator in _EVALUATORS:
            baseline_detail = baseline_question["evaluators"].get(evaluator)
            if not isinstance(baseline_detail, dict):
                baseline_detail = {}
            metrics: dict[str, dict[str, Any]] = {}
            for _, metric in stages._EVALUATOR_TABLES[evaluator][1]:
                score = _score_for_metric(evaluator, metric, baseline_detail)
                state = _metric_status(
                    capture_status,
                    baseline,
                    baseline_question,
                    evaluator,
                    metric,
                    baseline_detail,
                )
                payload = _metric_payload(evaluator, metric, baseline_detail)
                score_payload = payload
                if _is_number(score) and not (
                    isinstance(payload, dict) and payload.get("status") == "failed"
                ):
                    state = "available"
                    source = score_id
                else:
                    score = None
                    source = None
                    if state == "failed":
                        for retry_run, retry_question in retry_questions:
                            if (
                                key not in retry_run["selected_questions"]
                                or evaluator not in retry_run["selected_evaluators"]
                            ):
                                continue
                            retry_detail = retry_question["evaluators"].get(evaluator)
                            if not isinstance(retry_detail, dict):
                                continue
                            retry_score = _score_for_metric(
                                evaluator, metric, retry_detail
                            )
                            retry_payload = _metric_payload(
                                evaluator, metric, retry_detail
                            )
                            if _is_number(retry_score) and not (
                                isinstance(retry_payload, dict)
                                and retry_payload.get("status") == "failed"
                            ):
                                score = retry_score
                                state = "available"
                                source = retry_run["score_id"]
                                score_payload = retry_payload
                                recovered.append(
                                    {
                                        "question_key": key,
                                        "metric": f"{evaluator}.{metric}",
                                        "score_id": source,
                                        "score": retry_score,
                                    }
                                )
                                break
                metric_data = {
                    "score": score,
                    "status": state,
                    "source": source,
                    "recovered": source is not None and source != score_id,
                }
                if evaluator == "safety" and isinstance(score_payload, dict):
                    passed = score_payload.get("passed")
                    if isinstance(passed, bool):
                        metric_data["passed"] = passed
                metrics[metric] = metric_data
                qualified_name = f"{evaluator}.{metric}"
                if _is_number(score):
                    aggregates[qualified_name].append(float(score))

            states = [value["status"] for value in metrics.values()]
            detail_status = baseline_detail.get("status")
            if capture_status != "complete" or (
                not baseline_question["selected"]
                or evaluator not in baseline["selected_evaluators"]
            ):
                detail_status = "skipped"
            elif any(value["recovered"] for value in metrics.values()):
                detail_status = (
                    "recovered"
                    if all(state == "available" for state in states)
                    else "partial"
                )
            evaluator_rows[evaluator] = {
                "status": detail_status or "unavailable",
                "metrics": metrics,
            }

        live_operations = capture_data.get("live_operations") or capture_data.get(
            "operations"
        )
        baseline_totals = _operation_totals(baseline_question["operations"])
        retry_totals = [
            {
                "score_id": run["score_id"],
                **_operation_totals(question_data["operations"]),
            }
            for run, question_data in retry_questions
        ]
        question = {
            "question_key": key,
            "question_id": capture_question["question_id"],
            "batch": capture_question["batch"],
            "capture_status": capture_status,
            "capture_error": capture_data.get("capture_error")
            or capture_question.get("capture_error"),
            "live_operations": (
                live_operations if isinstance(live_operations, dict) else {}
            ),
            "evaluators": evaluator_rows,
            "baseline_operations": baseline_totals,
            "retry_operations": retry_totals,
            "retry_operations_total": _sum_operation_totals(retry_totals),
            "failed_stages": question_failed_stages,
        }
        questions.append(question)

    _collect_remaining_failures(
        questions,
        baseline,
        retries,
        recovered,
        failures,
    )

    metrics_summary = {
        name: {
            "mean": sum(scores) / len(scores) if scores else None,
            "valid_score_count": len(scores),
        }
        for name, scores in aggregates.items()
    }
    return {
        "capture_run": manifest.get("run_id", capture_dir.name),
        "capture_dir": capture_dir,
        "score_id": score_id,
        "fill_from": fill_from or [],
        "questions": questions,
        "indexing_operations": manifest.get("indexing_operations"),
        "metrics": metrics_summary,
        "recovered": recovered,
        "failures": failures,
    }


def _sum_operation_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in (
        "evaluation_ms",
        "model_calls",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cost",
    ):
        values = [row[key] for row in rows if _is_number(row.get(key))]
        result[key] = sum(values) if values else None
    return result


def _collect_remaining_failures(
    questions: list[dict[str, Any]],
    baseline: dict[str, Any],
    retries: list[dict[str, Any]],
    recovered: list[dict[str, Any]],
    output: list[dict[str, str]],
) -> None:
    recovered_keys = {(item["question_key"], item["metric"]) for item in recovered}
    runs = [baseline, *retries]
    for question in questions:
        key = question["question_key"]
        if question["capture_status"] == "failed":
            error = question.get("capture_error") or "Capture failed; no saved error."
            output.append({"question": key, "stage": "capture", "error": error})
        for run in runs:
            run_question = _load_score_question(
                run,
                {
                    "question_key": key,
                    "batch": question["batch"],
                    "question_id": question["question_id"],
                },
            )
            for failure in _failure_entries(run_question):
                stage = str(failure.get("stage") or "unknown")
                evaluator, metric = _split_failure_stage(stage)
                if evaluator and metric:
                    if (key, f"{evaluator}.{metric}") in recovered_keys:
                        continue
                    state = (
                        question["evaluators"][evaluator]["metrics"][metric]["status"]
                        if evaluator in question["evaluators"]
                        and metric in question["evaluators"][evaluator]["metrics"]
                        else "unavailable"
                    )
                    if state != "failed":
                        continue
                elif evaluator:
                    metric_states = (
                        question["evaluators"].get(evaluator, {}).get("metrics", {})
                    )
                    if metric_states and not any(
                        item["status"] == "failed" for item in metric_states.values()
                    ):
                        continue
                output.append(
                    {
                        "question": key,
                        "stage": f"{run['score_id']}:{stage}",
                        "error": str(failure.get("error") or "No saved error."),
                    }
                )


def _split_failure_stage(stage: str) -> tuple[str | None, str | None]:
    match = re.fullmatch(r"evaluator:([a-z_]+)(?:\.([a-z_]+))?", stage)
    return (match.group(1), match.group(2)) if match else (None, None)


def _format_value(value: Any, suffix: str = "") -> str:
    if not _is_number(value):
        return "N/A"
    return f"{value:.3f}{suffix}"


def _format_count(value: Any) -> str:
    return str(value) if _is_number(value) else "N/A"


def _stage_timing_names(questions: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for question in questions:
        timings = question.get("live_operations", {}).get("timings_ms") or {}
        names.update(
            name
            for name, value in timings.items()
            if name not in _NON_STAGE_TIMINGS
            and name not in {"application_request", "application_ttft"}
            and value is not None
        )
    return sorted(names, key=lambda value: (_TIMING_LABELS.get(value, value), value))


def _print_live_operations(report: dict[str, Any], console: Console) -> None:
    questions = report["questions"]
    print("\nLive Kotaemon operations")
    latency = Table(title="Request latency and TTFT")
    for label, justify in (
        ("Question ID", "left"),
        ("Capture", "center"),
        ("Application ms", "right"),
        ("Pipeline ms", "right"),
        ("Application TTFT ms", "right"),
        ("Generator TTFT ms", "right"),
    ):
        latency.add_column(label, justify=justify, no_wrap=True)
    for question in questions:
        timings = question["live_operations"].get("timings_ms") or {}
        latency.add_row(
            question["question_key"],
            question["capture_status"],
            _format_value(timings.get("application_request")),
            _format_value(timings.get("pipeline")),
            _format_value(timings.get("application_ttft")),
            _format_value(timings.get("generator_ttft")),
        )
    console.print(latency)

    stage_names = _stage_timing_names(questions)
    for index in range(0, len(stage_names), 6):
        names = stage_names[index : index + 6]
        table = Table(title="Live stage timings (ms)")
        table.add_column("Question ID", no_wrap=True)
        for name in names:
            table.add_column(
                _TIMING_LABELS.get(name, name), justify="right", no_wrap=True
            )
        for question in questions:
            timings = question["live_operations"].get("timings_ms") or {}
            table.add_row(
                question["question_key"],
                *[_format_value(timings.get(name)) for name in names],
            )
        console.print(table)

    usage = Table(title="Live model calls and provider usage")
    for label, justify in (
        ("Question ID", "left"),
        ("Model calls", "right"),
        ("Input tokens", "right"),
        ("Output tokens", "right"),
        ("Total tokens", "right"),
        ("Cost", "right"),
    ):
        usage.add_column(label, justify=justify, no_wrap=True)
    for question in questions:
        totals = _operation_totals(question["live_operations"])
        usage.add_row(
            question["question_key"],
            _format_count(totals["model_calls"]),
            _format_count(totals["input_tokens"]),
            _format_count(totals["output_tokens"]),
            _format_count(totals["total_tokens"]),
            _format_value(totals["cost"]),
        )
    console.print(usage)

    setup = _operation_totals(report.get("indexing_operations"))
    setup_table = Table(title="Shared capture setup/indexing (once per capture)")
    for label, justify in (
        ("Scope", "left"),
        ("Setup/indexing ms", "right"),
        ("Model calls", "right"),
        ("Input tokens", "right"),
        ("Output tokens", "right"),
        ("Total tokens", "right"),
        ("Cost", "right"),
    ):
        setup_table.add_column(label, justify=justify, no_wrap=True)
    setup_timings = (report.get("indexing_operations") or {}).get("timings_ms") or {}
    setup_table.add_row(
        "Shared",
        _format_value(setup_timings.get("setup_indexing")),
        _format_count(setup["model_calls"]),
        _format_count(setup["input_tokens"]),
        _format_count(setup["output_tokens"]),
        _format_count(setup["total_tokens"]),
        _format_value(setup["cost"]),
    )
    console.print(setup_table)


def _print_evaluation_metrics(report: dict[str, Any], console: Console) -> None:
    print("\nEvaluation metrics")
    for evaluator in _EVALUATORS:
        title, metric_columns = stages._EVALUATOR_TABLES[evaluator]
        table = Table(title=title)
        table.add_column("Question ID", no_wrap=True)
        table.add_column("Status", justify="center", no_wrap=True)
        for label, _ in metric_columns:
            table.add_column(label, justify="right", no_wrap=True)
        for question in report["questions"]:
            evaluator_data = question["evaluators"][evaluator]
            table.add_row(
                question["question_key"],
                evaluator_data["status"],
                *[
                    _format_score_cell(evaluator_data["metrics"][metric], evaluator)
                    for _, metric in metric_columns
                ],
            )
        console.print(table)


def _print_scoring_operations(report: dict[str, Any], console: Console) -> None:
    print("\nScoring operations (separate from live requests)")
    table = Table(title="Per-question judge usage")
    columns = [
        ("Question ID", "left"),
        ("Baseline eval ms", "right"),
        ("Baseline calls", "right"),
        ("Baseline tokens", "right"),
        ("Baseline cost", "right"),
    ]
    if report["fill_from"]:
        columns.extend(
            [
                ("Retry eval ms", "right"),
                ("Retry calls", "right"),
                ("Retry tokens", "right"),
                ("Retry cost", "right"),
            ]
        )
    for label, justify in columns:
        table.add_column(label, justify=justify, no_wrap=True)
    for question in report["questions"]:
        base = question["baseline_operations"]
        row = [
            question["question_key"],
            _format_value(base["evaluation_ms"]),
            _format_count(base["model_calls"]),
            _format_count(base["total_tokens"]),
            _format_value(base["cost"]),
        ]
        if report["fill_from"]:
            retry = question["retry_operations_total"]
            row.extend(
                [
                    _format_value(retry["evaluation_ms"]),
                    _format_count(retry["model_calls"]),
                    _format_count(retry["total_tokens"]),
                    _format_value(retry["cost"]),
                ]
            )
        table.add_row(*row)
    console.print(table)

    if report["fill_from"]:
        print("Retry operation totals include these score runs:")
        for question in report["questions"]:
            for item in question["retry_operations"]:
                print(
                    f"  {question['question_key']} [{item['score_id']}]: "
                    f"evaluation={_format_value(item['evaluation_ms'])} ms, "
                    f"calls={_format_count(item['model_calls'])}, "
                    f"tokens={_format_count(item['total_tokens'])}, "
                    f"cost={_format_value(item['cost'])}"
                )


def _print_summary(report: dict[str, Any]) -> None:
    print("\nSummary: metric means (valid scores)")
    for name in core._METRIC_NAMES:
        values = report["metrics"][name]
        mean = values["mean"]
        print(
            f"  {name}: "
            f"{'N/A' if mean is None else f'{mean:.3f}'} "
            f"({values['valid_score_count']})"
        )
    if report["recovered"]:
        print("\nRecovered metrics:")
        for item in report["recovered"]:
            print(
                f"  {item['question_key']}.{item['metric']} = {item['score']:.3f} "
                f"(from {item['score_id']})"
            )
    if report["failures"]:
        print("\nRemaining failed stages:")
        for failure in report["failures"]:
            print(f"  {failure['question']}@{failure['stage']}: {failure['error']}")
    else:
        print("\nRemaining failed stages: none")
    if not report["recovered"]:
        print("\nRecovered metrics: none")


def _print_report(report: dict[str, Any], console: Console | None = None) -> None:
    if console is None:
        console = Console(
            file=sys.stdout,
            force_terminal=False,
            no_color=True,
            width=160,
        )
    print(
        f"Capture run: {report['capture_run']} | "
        f"Baseline score: {report['score_id']} | "
        f"Retry score runs: {', '.join(report['fill_from']) or 'none'}"
    )
    _print_live_operations(report, console)
    _print_evaluation_metrics(report, console)
    _print_scoring_operations(report, console)
    _print_summary(report)


def _report_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print saved capture and scoring metrics without rerunning evaluations."
    )
    parser.add_argument("--capture-run", required=True)
    parser.add_argument("--score-id", required=True)
    parser.add_argument(
        "--fill-from",
        action="append",
        default=[],
        metavar="SCORE_ID",
        help="Use a retry score run to fill an attempted, failed baseline metric.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _report_parser()
    args = parser.parse_args(argv)
    if len(args.fill_from) != len(set(args.fill_from)):
        parser.error("--fill-from score IDs must be unique")
    try:
        capture_dir = stages._resolve_capture_dir(args.capture_run)
        report = _load_report_data(capture_dir, args.score_id, args.fill_from)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
