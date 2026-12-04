"""Capture and scoring stages shared by the public evaluation commands."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import uuid
from typing import Any, Callable

from evals import run_unified as core
from evals.operations import (
    OperationsRecorder,
    build_batch_operations_summary,
    instrument_openai_calls,
)
from rich.console import Console
from rich.table import Table


def _now_id() -> str:
    return (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )


def _validate_id(value: str, label: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", value) or value in {".", ".."}:
        raise ValueError(
            f"{label} may contain only letters, numbers, dot, underscore, hyphen"
        )


def _json_safe_settings(value: Any, key: str = "") -> Any:
    if re.search(
        r"(api.?key|api.?token|access.?token|refresh.?token|secret|password|credential|authorization)",
        key,
        re.I,
    ) or key.casefold() in {"token", "auth_token"}:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(name): _json_safe_settings(child, str(name))
            for name, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_settings(child, key) for child in value]
    if isinstance(value, str):
        value = re.sub(
            r"(?i)(api[_-]?(?:key|token)|access[_-]?token|refresh[_-]?token|secret|token|password|authorization)=([^&\s]+)",
            r"\1=[REDACTED]",
            value,
        )
        return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return _json_safe_settings(value.model_dump(), key)
    if hasattr(value, "dict"):
        return _json_safe_settings(value.dict(), key)
    return f"<{type(value).__name__}>"


def _capture_path(run_dir: Path, item: dict[str, Any]) -> Path:
    return (
        run_dir
        / "questions"
        / item["batch"]
        / f"{core._safe_stem(item['question_id'])}_result.json"
    )


def _initial_capture(
    item: dict[str, Any], live_settings: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "batch": item["batch"],
        "question_id": item["question_id"],
        "question_key": item["key"],
        "dataset_path": str(item["dataset_path"]),
        "query_text": item["record"]["question"],
        "golden_record": item["record"],
        "generated_answer": None,
        "retrieval_context": [],
        "final_context": None,
        "citations": None,
        "retrieval_settings": None,
        "evidence_dump": None,
        "evidence_dump_error": None,
        "ranked_evidence_chunks": [],
        "retrieved_document_count": 0,
        "context_block_count": 0,
        "image_count": 0,
        "live_settings": live_settings,
        "application_trace_id": None,
        "application_trace_url": None,
        "capture_status": "pending",
        "capture_error": None,
        "status": "pending",
    }


def _capture_one(
    item: dict[str, Any],
    answer_question: Callable[[str], tuple[str, str]],
    capture_target: dict[str, Any],
    operations: OperationsRecorder,
    output_path: Path,
    live_settings: dict[str, Any],
    api_keys: tuple[str, ...],
    request: (
        Callable[
            [str, dict[str, Any], dict[str, Any], Path | None],
            tuple[str, str],
        ]
        | None
    ) = None,
) -> dict[str, Any]:
    result = _initial_capture(item, live_settings)
    capture_target.clear()
    core._write_json(output_path, result)
    try:
        with instrument_openai_calls(), operations.activate("application"):
            if request is None:
                answer, citations = answer_question(item["record"]["question"])
            else:
                answer, citations = request(
                    item["record"]["question"],
                    capture_target,
                    result,
                    output_path,
                )
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Kotaemon generated an empty answer")
        if not isinstance(capture_target.get("final_context"), str):
            raise RuntimeError(
                "Kotaemon completed without capturing final evidence context"
            )
        operations.finish_request(True)
        final_context = capture_target["final_context"]
        evidence_dump = capture_target.get("evidence_dump")
        result.update(
            generated_answer=answer,
            retrieval_context=[final_context] if final_context.strip() else [],
            final_context=final_context,
            citations=citations,
            evidence_dump=evidence_dump,
            retrieval_settings=(
                evidence_dump.get("retrieval_limits")
                if isinstance(evidence_dump, dict)
                else None
            ),
            evidence_dump_error=capture_target.get("evidence_dump_error"),
            ranked_evidence_chunks=(
                evidence_dump.get("ranked_chunks", [])
                if isinstance(evidence_dump, dict)
                else []
            ),
            retrieved_document_count=capture_target.get("retrieved_document_count", 0),
            context_block_count=1 if final_context.strip() else 0,
            image_count=len(capture_target.get("images") or []),
            application_trace_id=result.get("application_trace_id"),
            application_trace_url=result.get("application_trace_url"),
            capture_status="complete",
            status="complete",
        )
    except Exception as exc:
        operations.finish_request(False, "kotaemon_run")
        error = core.pipeline_eval._sanitize_error(exc, *api_keys)
        result.update(
            application_trace_id=result.get("application_trace_id"),
            application_trace_url=result.get("application_trace_url"),
            capture_status="failed",
            capture_error=error,
            sanitized_error=error,
            failed_stage="kotaemon_run",
            status="failed",
        )
    result["live_operations"] = operations.snapshot()
    result["operations"] = result["live_operations"]
    operations.measure_serialization(result)
    result["live_operations"] = operations.snapshot()
    result["operations"] = result["live_operations"]
    core._write_json(output_path, result)
    return result


def _capture_manifest(
    run_id: str,
    selection: dict[str, Any],
    settings: dict[str, Any],
    questions: list[dict[str, Any]],
    output_dir: Path,
    indexing_operations: dict[str, Any] | None,
    setup_error: str | None,
) -> dict[str, Any]:
    statuses = [question["capture_status"] for question in questions]
    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection": selection,
        "settings": settings,
        "capture_status": (
            "failed"
            if statuses and all(status == "failed" for status in statuses)
            else (
                "partial"
                if any(status != "complete" for status in statuses)
                else "complete"
            )
        ),
        "question_count": len(questions),
        "complete_count": sum(status == "complete" for status in statuses),
        "failed_count": sum(status == "failed" for status in statuses),
        "setup_error": setup_error,
        "indexing_operations": indexing_operations,
        "questions": questions,
        "failures": [
            {
                "question_key": question["question_key"],
                "stage": question.get("failed_stage", "kotaemon_run"),
                "error": question.get("capture_error"),
            }
            for question in questions
            if question["capture_status"] == "failed"
        ],
        "output_dir": str(output_dir),
    }


def _run_capture(
    args: argparse.Namespace, repo_root: Path | None = None
) -> tuple[int, Path]:
    repo_root = repo_root or Path(__file__).resolve().parents[1]
    try:
        items = core._resolve_selection(
            repo_root,
            question_id=args.question_id,
            question_ids=args.question_ids,
            batch=args.batch,
            all_questions=args.all,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1, Path()

    run_id = args.run_id or _now_id()
    try:
        _validate_id(run_id, "--run-id")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1, Path()

    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = Path.cwd() / output_root
    output_dir = output_root / run_id
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Error creating capture directory {output_dir}: {exc}", file=sys.stderr)
        return 1, output_dir

    selection = {
        "mode": (
            "question_id"
            if args.question_id is not None
            else (
                "question_ids"
                if args.question_ids is not None
                else "batch" if args.batch is not None else "all"
            )
        ),
        "requested": (
            args.question_id
            if args.question_id is not None
            else (
                args.question_ids
                if args.question_ids is not None
                else args.batch if args.batch is not None else "all"
            )
        ),
        "questions": [item["key"] for item in items],
    }
    settings_data: dict[str, Any] = {
        "user_id": args.user_id,
        "langsmith": args.langsmith,
        "live_settings": None,
    }
    questions = [
        {
            "question_key": item["key"],
            "batch": item["batch"],
            "question_id": item["question_id"],
            "question": item["record"]["question"],
            "capture_status": "pending",
            "request_status": "pending",
            "failed_stage": None,
            "capture_error": None,
            "artifact_path": _capture_path(output_dir, item)
            .relative_to(output_dir)
            .as_posix(),
            "application_trace_id": None,
            "application_trace_url": None,
        }
        for item in items
    ]
    manifest_path = output_dir / "manifest.json"
    indexing_operations = OperationsRecorder()
    setup_error: str | None = None
    api_key = ""
    langsmith_api_key = ""
    langsmith_client: Any = None
    langsmith_project = ""
    _write_manifest(
        manifest_path,
        _capture_manifest(
            run_id,
            selection,
            settings_data,
            questions,
            output_dir,
            indexing_operations.snapshot(),
            None,
        ),
    )
    try:
        from decouple import config
        from theflow.settings import settings

        api_key = config("OPENAI_API_KEY", default="").strip()
        if args.langsmith:
            from langsmith import Client

            langsmith_api_key = config("LANGSMITH_API_KEY", default="").strip()
            if not langsmith_api_key:
                raise ValueError("Set LANGSMITH_API_KEY to use --langsmith.")
            endpoint = config("LANGSMITH_ENDPOINT", default="").strip()
            langsmith_project = config(
                "LANGSMITH_PROJECT", default="kotaemon-pipeline-eval"
            ).strip()
            if not langsmith_project:
                raise ValueError("LANGSMITH_PROJECT must not be empty.")
            langsmith_client = Client(
                api_url=endpoint or None,
                api_key=langsmith_api_key,
            )
            settings_data["langsmith_project"] = langsmith_project
            settings_data["langsmith_endpoint"] = (
                _json_safe_settings(endpoint) if endpoint else None
            )

        docs_dir = repo_root / "data" / "raw"
        if not docs_dir.is_dir() or not any(docs_dir.glob("*.pdf")):
            raise ValueError(f"No PDF files found in {docs_dir}")
        saved_tables, saved_settings, saved_index = core._read_saved_app_config(
            settings.KH_DATABASE,
            args.user_id,
            getattr(settings, "KH_FEATURE_USER_MANAGEMENT", False),
        )
        settings_data["live_settings"] = {
            "saved_app_settings": _json_safe_settings(saved_settings or {}),
            "saved_index": _json_safe_settings(saved_index),
        }
        _write_manifest(
            manifest_path,
            _capture_manifest(
                run_id,
                selection,
                settings_data,
                questions,
                output_dir,
                indexing_operations.snapshot(),
                None,
            ),
        )
        with tempfile.TemporaryDirectory(prefix="kotaemon-capture-") as temp_dir:
            core._set_isolated_runtime_paths(settings, Path(temp_dir))
            db_path = Path(settings.KH_DATABASE.removeprefix("sqlite:///"))
            core._seed_isolated_database(db_path, saved_tables, saved_settings)
            capture_target: dict[str, Any] = {}
            active_item: dict[str, Any] = {}

            def capture_context(
                docs: list[Any],
                prepared_content: Any,
                retrievers: list[Any],
                context_limit: int,
            ) -> None:
                try:
                    _, final_context, images = prepared_content
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "Kotaemon's prepared evidence did not contain context and images"
                    ) from exc
                if not isinstance(final_context, str):
                    raise TypeError("Kotaemon's prepared evidence context is not text")
                capture_target.update(
                    final_context=final_context,
                    retrieved_document_count=len(docs),
                    images=images,
                )
                try:
                    evidence_dump = core.inspect_evidence._build_dump(
                        active_item["question_id"],
                        active_item["record"]["question"],
                        docs,
                        prepared_content,
                        retrievers,
                        context_limit,
                    )
                    evidence_dump["capture_stage"] = (
                        "Ranked chunks are captured after retrieval/reranking and "
                        "optional table retrieval in PrepareEvidencePipeline.run. "
                        "The formatted and trimmed context is captured just before "
                        "answer generation within the same live request."
                    )
                    capture_target["evidence_dump"] = evidence_dump
                except Exception as exc:
                    capture_target["evidence_dump_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )

            pipeline_callback = None
            if langsmith_client is not None:

                def instrument_pipeline(pipeline: Any) -> None:
                    capture_target["model_names"] = (
                        core.pipeline_eval._instrument_pipeline(
                            pipeline, langsmith_client
                        )
                    )

                pipeline_callback = instrument_pipeline

            with instrument_openai_calls(), indexing_operations.activate("indexing"):
                answer_question = core._prepare_question_runner(
                    docs_dir,
                    saved_settings,
                    saved_index,
                    evidence_callback=capture_context,
                    stop_after_evidence=False,
                    pipeline_callback=pipeline_callback,
                    operations=indexing_operations,
                )

            for index, (item, manifest_question) in enumerate(
                zip(items, questions, strict=True), 1
            ):
                print(f"[{index}/{len(items)}] {item['key']}: capturing")
                active_item.clear()
                active_item.update(item)
                path = output_dir / manifest_question["artifact_path"]
                live_settings = {
                    **settings_data["live_settings"],
                    "model_names": [],
                }
                capture_target.clear()
                ops = OperationsRecorder()
                ops.model_metadata.update(indexing_operations.model_metadata)
                pipeline_data = _initial_capture(item, live_settings)

                def request(
                    question: str,
                    target: dict[str, Any],
                    result_data: dict[str, Any],
                    result_path: Path | None,
                ) -> tuple[str, str]:
                    if langsmith_client is None:
                        return answer_question(question)
                    with (
                        core.pipeline_eval._instrument_generation_clients(
                            langsmith_client
                        ),
                        core.pipeline_eval._propagate_trace_context_to_threads(),
                    ):
                        return core.pipeline_eval._run_traced_question(
                            question,
                            item["question_id"],
                            item["dataset_path"],
                            answer_question,
                            target,
                            langsmith_client,
                            langsmith_project,
                            result_data,
                            result_path,
                        )

                try:
                    captured = _capture_one(
                        item,
                        answer_question,
                        capture_target,
                        ops,
                        path,
                        live_settings,
                        (api_key, langsmith_api_key),
                        request=request,
                    )
                    # The callback writes trace metadata directly to its result dict.
                    pipeline_data.update(captured)
                    if capture_target.get("model_names"):
                        pipeline_data["live_settings"]["model_names"] = capture_target[
                            "model_names"
                        ]
                    core._write_json(path, pipeline_data)
                except Exception as exc:
                    error = core.pipeline_eval._sanitize_error(
                        exc, api_key, langsmith_api_key
                    )
                    pipeline_data.update(
                        capture_status="failed",
                        capture_error=error,
                        failed_stage="persistence",
                        status="failed",
                    )
                    core._write_json(path, pipeline_data)
                    captured = pipeline_data

                manifest_question.update(
                    capture_status=captured["capture_status"],
                    request_status=(
                        captured.get("live_operations", {})
                        .get("requests", {})
                        .get("status", "failed")
                    ),
                    failed_stage=captured.get("failed_stage"),
                    capture_error=captured.get("capture_error"),
                    application_trace_id=captured.get("application_trace_id"),
                    application_trace_url=captured.get("application_trace_url"),
                )
                _write_manifest(
                    manifest_path,
                    _capture_manifest(
                        run_id,
                        selection,
                        settings_data,
                        questions,
                        output_dir,
                        indexing_operations.snapshot(),
                        None,
                    ),
                )
                print(
                    f"[{index}/{len(items)}] {item['key']}: "
                    f"{captured['capture_status']}"
                )

        if langsmith_client is not None:
            trace_wait_started = time.monotonic()
            queue = langsmith_client.tracing_queue
            if queue is not None:
                queue.join()
            trace_wait_ms = (time.monotonic() - trace_wait_started) * 1000
            settings_data["trace_upload_wait_ms"] = trace_wait_ms
            for manifest_question in questions:
                if manifest_question["capture_status"] != "complete":
                    continue
                artifact_path = Path(manifest_question["artifact_path"])
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
                live_operations = artifact.get("live_operations") or {}
                live_operations.setdefault("timings_ms", {})[
                    "trace_upload_wait"
                ] = trace_wait_ms
                trace_id = artifact.get("application_trace_id")
                if trace_id:
                    started = time.monotonic()
                    try:
                        usage = core.pipeline_eval._langsmith_leaf_usage(
                            langsmith_client, trace_id
                        )
                    except Exception as exc:
                        usage = {
                            "source": "LangSmith leaf LLM runs",
                            "available": False,
                            "sanitized_error": core.pipeline_eval._sanitize_error(
                                exc, langsmith_api_key
                            ),
                        }
                    live_operations["langsmith_trace_usage"] = usage
                    live_operations["timings_ms"]["langsmith_usage_fetch"] = (
                        time.monotonic() - started
                    ) * 1000
                    live_operations.setdefault("metadata", {})[
                        "langsmith_trace_id"
                    ] = trace_id
                    live_operations["metadata"]["langsmith_enabled"] = True
                    manifest_question["langsmith_usage_status"] = (
                        "available" if usage.get("available", True) else "unavailable"
                    )
                    artifact["live_operations"] = live_operations
                    artifact["operations"] = live_operations
                    core._write_json(artifact_path, artifact)
    except Exception as exc:
        setup_error = core.pipeline_eval._sanitize_error(
            exc, api_key, langsmith_api_key
        )
        for item, manifest_question in zip(items, questions, strict=True):
            if manifest_question["capture_status"] != "pending":
                continue
            result = _initial_capture(
                item,
                settings_data.get("live_settings") or {},
            )
            result.update(
                capture_status="failed",
                capture_error=setup_error,
                failed_stage="setup",
                sanitized_error=setup_error,
                status="failed",
                live_operations=indexing_operations.snapshot(),
                operations=indexing_operations.snapshot(),
            )
            core._write_json(Path(manifest_question["artifact_path"]), result)
            manifest_question.update(
                capture_status="failed",
                request_status="not_started",
                failed_stage="setup",
                capture_error=setup_error,
            )
    finally:
        if langsmith_client is not None:
            langsmith_client.cleanup()

    manifest = _capture_manifest(
        run_id,
        selection,
        settings_data,
        questions,
        output_dir,
        indexing_operations.snapshot(),
        setup_error,
    )
    _write_manifest(manifest_path, manifest)
    print(f"Capture manifest: {manifest_path}")
    print(f"Output directory: {output_dir}")
    return (1 if manifest["failed_count"] else 0), output_dir


def _write_manifest(path: Path, value: dict[str, Any]) -> None:
    core._write_json(path, value)


def _capture_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Capture live Kotaemon answers and ranked retrieval evidence."
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--question-id", help="One question ID, optionally batch:ID."
    )
    selection.add_argument("--question-ids", nargs="+", metavar="ID")
    selection.add_argument("--batch", choices=core._BATCHES)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument("--user-id")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "results" / "evals",
    )
    return parser


def capture_main(argv: list[str] | None = None) -> int:
    parser = _capture_parser()
    args = parser.parse_args(argv)
    if args.question_ids and len(args.question_ids) != len(set(args.question_ids)):
        parser.error("--question-ids must not contain duplicates")
    code, _ = _run_capture(args)
    return code


def _resolve_capture_dir(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (Path(__file__).resolve().parents[1] / "results" / "evals" / path).resolve()


def _load_capture_manifest(capture_dir: Path) -> dict[str, Any]:
    path = capture_dir / "manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read capture manifest {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Capture manifest {path} is invalid JSON: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("questions"), list):
        raise ValueError(f"Capture manifest {path} has an invalid shape")
    required = ("question_key", "batch", "question_id", "artifact_path")
    for question in value["questions"]:
        if not isinstance(question, dict) or any(
            not isinstance(question.get(field), str) for field in required
        ):
            raise ValueError(f"Capture manifest {path} contains an invalid question")
    return value


def _capture_artifact_path(capture_dir: Path, capture_question: dict[str, Any]) -> Path:
    capture_root = capture_dir.resolve()
    stored_path = Path(capture_question["artifact_path"])
    candidate = stored_path if stored_path.is_absolute() else capture_root / stored_path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(capture_root)
    except ValueError as exc:
        raise ValueError(
            f"Capture artifact path is outside the capture directory: {stored_path}"
        ) from exc
    return resolved


def _select_capture_questions(
    questions: list[dict[str, Any]],
    *,
    question_id: str | None,
    question_ids: list[str] | None,
    batch: str | None,
) -> list[dict[str, Any]]:
    if batch is not None:
        selected = [item for item in questions if item.get("batch") == batch]
    elif question_id is None and question_ids is None:
        selected = list(questions)
    else:
        requested = [question_id] if question_id is not None else (question_ids or [])
        selected = []
        seen: set[str] = set()
        for selector in requested:
            if selector in seen:
                raise ValueError(f"Duplicate question selection {selector!r}")
            seen.add(selector)
            if ":" in selector:
                selected_batch, selected_id = selector.split(":", 1)
                matches = [
                    item
                    for item in questions
                    if item.get("batch") == selected_batch
                    and item.get("question_id") == selected_id
                ]
            else:
                matches = [
                    item for item in questions if item.get("question_id") == selector
                ]
            if not matches:
                raise ValueError(
                    f"Question ID {selector!r} is not present in the capture run"
                )
            if len(matches) > 1:
                raise ValueError(
                    f"Question ID {selector!r} occurs in multiple batches; "
                    "qualify it as batch:question-id"
                )
            selected.extend(matches)
    if not selected:
        raise ValueError("The selection contains no questions")
    return selected


def _initial_scoring_result(
    capture_question: dict[str, Any],
    capture_data: dict[str, Any] | None,
    score_dir: Path,
    evaluators: tuple[str, ...],
) -> dict[str, Any]:
    batch = capture_question["batch"]
    question_id = capture_question["question_id"]
    key = capture_question["question_key"]
    question_dir = score_dir / "questions" / batch / core._safe_stem(question_id)
    return {
        "question_key": key,
        "question_id": question_id,
        "batch": batch,
        "question": (
            capture_data.get("query_text")
            if capture_data
            else capture_question.get("question")
        ),
        "capture_status": capture_question.get("capture_status", "failed"),
        "capture_path": capture_question["artifact_path"],
        "capture_error": capture_question.get("capture_error"),
        "status": "pending",
        "evaluators": {
            name: (
                {"status": "pending"}
                if name in evaluators
                else {"status": "skipped", "skipped_reason": "not selected"}
            )
            for name in core._EVALUATORS
        },
        "failures": [],
        "skipped_stages": [],
        "live_operations": (
            capture_data.get("live_operations") or capture_data.get("operations")
            if capture_data
            else None
        ),
        "scoring_operations": None,
        "paths": {
            "combined": str(question_dir / "combined.json"),
            "evaluators": {
                name: str(question_dir / "evaluators" / f"{name}.json")
                for name in core._EVALUATORS
            },
        },
    }


def _write_scoring_details(result: dict[str, Any]) -> None:
    for name in core._EVALUATORS:
        detail = result["evaluators"][name]
        detail["question_id"] = result["question_id"]
        detail["batch"] = result["batch"]
        detail["question_key"] = result["question_key"]
        detail["result_path"] = result["paths"]["evaluators"][name]
        detail["scoring_operations"] = result.get("scoring_operations")
        detail["live_operations"] = result.get("live_operations")
        core._write_json(Path(result["paths"]["evaluators"][name]), detail)
    core._write_json(Path(result["paths"]["combined"]), result)


def _score_capture_question(
    capture_question: dict[str, Any],
    capture_data: dict[str, Any] | None,
    score_dir: Path,
    selected_evaluators: tuple[str, ...],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
    api_keys: tuple[str, ...],
    langsmith_client: Any = None,
    fixed_requirements_by_question: dict[str, list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    result = _initial_scoring_result(
        capture_question, capture_data, score_dir, selected_evaluators
    )
    if (
        capture_data is None
        or capture_data.get("capture_status", capture_question.get("capture_status"))
        != "complete"
    ):
        result["status"] = "skipped"
        result["skipped_stages"] = [f"evaluator:{name}" for name in selected_evaluators]
        reason = (
            result["capture_error"] or "The live capture did not complete successfully."
        )
        for name in selected_evaluators:
            result["evaluators"][name] = {
                "status": "skipped",
                "skipped_reason": reason,
            }
        result["scoring_operations"] = operations.snapshot()
        _write_scoring_details(result)
        return result

    record = capture_data.get("golden_record")
    if not isinstance(record, dict):
        result["status"] = "skipped"
        reason = "Capture artifact is missing its golden_record snapshot."
        result["capture_error"] = reason
        result["skipped_stages"] = [f"evaluator:{name}" for name in selected_evaluators]
        for name in selected_evaluators:
            result["evaluators"][name] = {
                "status": "skipped",
                "skipped_reason": reason,
            }
        _write_scoring_details(result)
        return result

    record = dict(record)
    if fixed_requirements_by_question is not None:
        record["fixed_completeness_requirements"] = fixed_requirements_by_question[
            capture_question["question_id"]
        ]

    item = {
        "batch": capture_question["batch"],
        "question_id": capture_question["question_id"],
        "key": capture_question["question_key"],
        "record": record,
        "dataset_path": Path(capture_data.get("dataset_path", "captured-dataset.json")),
        "pipeline_result_path": capture_question["artifact_path"],
    }
    captured = {
        "generated_answer": capture_data.get("generated_answer"),
        "final_context": capture_data.get("final_context") or "",
        "retrieved_document_count": capture_data.get("retrieved_document_count", 0),
        "image_count": capture_data.get("image_count", 0),
        "images": capture_data.get("images", []),
        "evidence_dump": capture_data.get("evidence_dump"),
        "evidence_dump_error": capture_data.get("evidence_dump_error"),
        "application_trace_id": capture_data.get("application_trace_id"),
        "application_trace_url": capture_data.get("application_trace_url"),
    }
    if not isinstance(captured["generated_answer"], str):
        result["status"] = "skipped"
        reason = "Capture artifact is missing its generated answer."
        result["capture_error"] = reason
        for name in selected_evaluators:
            result["evaluators"][name] = {
                "status": "skipped",
                "skipped_reason": reason,
            }
            result["skipped_stages"].append(f"evaluator:{name}")
        _write_scoring_details(result)
        return result

    operations.start_evaluation()
    feedback_result: dict[str, Any] | None = None
    try:
        for name in selected_evaluators:
            try:
                with instrument_openai_calls(), operations.activate("evaluation"):
                    detail = core._SCORERS[name](
                        item,
                        captured,
                        operations,
                        client_provider,
                        k,
                        model,
                    )
                    core._sanitize_detail_errors(detail, *api_keys)
                detail.setdefault("status", "complete")
                if name == "pipeline" and langsmith_client is not None:
                    trace_id = captured.get("application_trace_id")
                    feedback_result = {
                        "question_id": item["question_id"],
                        "application_trace_id": trace_id,
                        "langsmith_feedback": {
                            "status": "pending",
                            "metrics": {
                                metric: {
                                    "status": ("pending" if trace_id else "skipped"),
                                    "feedback_id": None,
                                    "sanitized_error": (
                                        None
                                        if trace_id
                                        else "No saved LangSmith trace ID."
                                    ),
                                }
                                for metric in core._PIPELINE_METRICS
                            },
                        },
                    }
                    if trace_id:
                        for metric in core._PIPELINE_METRICS:
                            metric_result = (detail.get("metrics") or {}).get(
                                metric, {}
                            )
                            if metric_result.get("status") == "complete":
                                core.pipeline_eval._upload_metric_feedback(
                                    langsmith_client,
                                    feedback_result,
                                    None,
                                    metric,
                                    metric_result["score"],
                                    metric_result.get("reason"),
                                    *api_keys,
                                )
                    core.pipeline_eval._update_feedback_status(feedback_result)
                    detail["langsmith_feedback"] = feedback_result["langsmith_feedback"]
                result["evaluators"][name] = detail
                result["failures"].extend(core._failure_entries(name, detail))
            except Exception as exc:
                error = core.pipeline_eval._sanitize_error(exc, *api_keys)
                result["evaluators"][name] = {
                    "status": "failed",
                    "sanitized_error": error,
                }
                result["failures"].append(
                    {"stage": f"evaluator:{name}", "error": error}
                )
            result["scoring_operations"] = operations.snapshot()
            _write_scoring_details(result)
    finally:
        operations.finish_evaluation()

    statuses = [result["evaluators"][name]["status"] for name in selected_evaluators]
    if statuses and all(status == "complete" for status in statuses):
        result["status"] = "success"
    elif any(status in {"complete", "partial"} for status in statuses):
        result["status"] = "partial"
    else:
        result["status"] = "failed"
    result["scoring_operations"] = operations.snapshot()
    _write_scoring_details(result)
    return result


def _scoring_operations_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    operations = [row.get("operations") or {} for row in rows]
    evaluations = [
        value
        for value in (
            entry.get("timings_ms", {}).get("evaluation") for entry in operations
        )
        if isinstance(value, (int, float))
    ]
    batch = build_batch_operations_summary(
        [{"status": "complete", "operations": entry} for entry in operations]
    )
    calls = [call for entry in operations for call in entry.get("model_calls", [])]
    token_values = {
        key: [
            call["usage"][key]
            for call in calls
            if isinstance(call.get("usage"), dict)
            and isinstance(call["usage"].get(key), int)
        ]
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    tokens = {
        key: sum(values) if values else None for key, values in token_values.items()
    }
    costs = [
        call["cost"]
        for call in calls
        if isinstance(call.get("cost"), (int, float))
        and not isinstance(call.get("cost"), bool)
    ]
    return {
        "evaluation_ms": {
            "samples": len(evaluations),
            "total": sum(evaluations) if evaluations else None,
            "mean": sum(evaluations) / len(evaluations) if evaluations else None,
        },
        "model_call_count": len(calls),
        "tokens": tokens,
        "cost": sum(costs) if costs else None,
        "priced_call_count": len(costs),
        "usage_call_count": sum(isinstance(call.get("usage"), dict) for call in calls),
        "usage_and_cost_by_component": batch["usage_and_cost"],
    }


def _build_score_summary(
    capture_run: str,
    score_id: str,
    selection: dict[str, Any],
    settings: dict[str, Any],
    results: list[dict[str, Any]],
    operational_rows: list[dict[str, Any]],
    score_dir: Path,
) -> dict[str, Any]:
    aggregates: dict[str, dict[str, Any]] = {}
    for metric_name in core._METRIC_NAMES:
        scores = [
            score
            for result in results
            if isinstance(
                (score := core._metric_score(result, metric_name)), (int, float)
            )
            and not isinstance(score, bool)
        ]
        aggregates[metric_name] = {
            "mean": sum(scores) / len(scores) if scores else None,
            "valid_score_count": len(scores),
        }
    failures = [
        {
            "question": result["question_key"],
            "stage": failure["stage"],
            "error": failure["error"],
        }
        for result in results
        for failure in result.get("failures", [])
    ]
    skipped = [
        {
            "question": result["question_key"],
            "stage": stage,
            "reason": (
                result.get("capture_error")
                or result.get("evaluators", {})
                .get(stage.removeprefix("evaluator:"), {})
                .get("skipped_reason")
                or "Not selected."
            ),
        }
        for result in results
        for stage in result.get("skipped_stages", [])
    ]
    success_count = sum(result["status"] == "success" for result in results)
    partial_count = sum(result["status"] == "partial" for result in results)
    failure_count = sum(result["status"] == "failed" for result in results)
    skipped_count = sum(result["status"] == "skipped" for result in results)
    return {
        "schema_version": 1,
        "capture_run": capture_run,
        "score_id": score_id,
        "selection": selection,
        "settings": settings,
        "total_questions": len(results),
        "success_count": success_count,
        "partial_count": partial_count,
        "failure_count": failure_count,
        "skipped_count": skipped_count,
        "failed_question_ids": [
            result["question_key"] for result in results if result["status"] == "failed"
        ],
        "skipped_question_ids": [
            result["question_key"]
            for result in results
            if result["status"] == "skipped"
        ],
        "failures": failures,
        "skipped_stages": skipped,
        "metrics": aggregates,
        "scoring_operations": _scoring_operations_summary(operational_rows),
        "results": [
            {
                "question_key": result["question_key"],
                "question_id": result["question_id"],
                "batch": result["batch"],
                "status": result["status"],
                "failed_stages": [
                    entry["stage"] for entry in result.get("failures", [])
                ],
                "skipped_stages": result.get("skipped_stages", []),
                "paths": result["paths"],
            }
            for result in results
        ],
        "output_dir": str(score_dir),
    }


def _write_score_summary(path: Path, summary: dict[str, Any]) -> None:
    core._write_json(path, summary)


def _run_score(args: argparse.Namespace) -> tuple[int, Path]:
    try:
        capture_dir = _resolve_capture_dir(args.capture_run)
        manifest = _load_capture_manifest(capture_dir)
        selected = _select_capture_questions(
            manifest["questions"],
            question_id=args.question_id,
            question_ids=args.question_ids,
            batch=args.batch,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1, Path()

    selected_evaluators = tuple(args.evaluators or core._EVALUATORS)
    unknown = set(selected_evaluators) - set(core._EVALUATORS)
    if unknown:
        print(f"Unknown evaluator(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 1, Path()
    if len(set(selected_evaluators)) != len(selected_evaluators):
        print("--evaluators must not contain duplicates", file=sys.stderr)
        return 1, Path()
    if args.k is not None and args.k < 1:
        print("--k must be a positive integer", file=sys.stderr)
        return 1, Path()

    fixed_requirements_by_question: dict[str, list[dict[str, str]]] | None = None
    if args.requirements_file is not None:
        if not {"application", "generator"}.intersection(selected_evaluators):
            print(
                "--requirements-file requires application or generator scoring.",
                file=sys.stderr,
            )
            return 1, Path()
        try:
            fixed_requirements_by_question = _read_fixed_requirements(
                args.requirements_file,
                {question["question_id"] for question in selected},
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1, Path()

    score_id = args.score_id or _now_id()
    try:
        _validate_id(score_id, "--score-id")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1, Path()
    score_dir = capture_dir / "scores" / score_id
    try:
        score_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Error creating score directory {score_dir}: {exc}", file=sys.stderr)
        return 1, score_dir

    settings_data = {
        "evaluators": list(selected_evaluators),
        "k": args.k,
        "retriever_model": args.model,
        "langsmith_feedback": args.langsmith_feedback,
        "requirements_file": (
            str(args.requirements_file.resolve())
            if args.requirements_file is not None
            else None
        ),
    }
    selection = {
        "mode": (
            "question_id"
            if args.question_id is not None
            else (
                "question_ids"
                if args.question_ids is not None
                else "batch" if args.batch is not None else "all_captured"
            )
        ),
        "requested": (
            args.question_id
            if args.question_id is not None
            else (
                args.question_ids
                if args.question_ids is not None
                else args.batch if args.batch is not None else "all_successful_captures"
            )
        ),
        "questions": [question["question_key"] for question in selected],
    }
    results = [
        _initial_scoring_result(capture_question, None, score_dir, selected_evaluators)
        for capture_question in selected
    ]
    operational_rows: list[dict[str, Any]] = [
        {"status": "pending", "operations": {}} for _ in selected
    ]
    summary_path = score_dir / "summary.json"
    for result in results:
        _write_scoring_details(result)
    _write_score_summary(
        summary_path,
        _build_score_summary(
            str(capture_dir),
            score_id,
            selection,
            settings_data,
            results,
            operational_rows,
            score_dir,
        ),
    )
    client: Any = None
    api_key = ""
    langsmith_api_key = ""
    client_error: str | None = None
    if args.langsmith_feedback:
        try:
            from decouple import config
            from langsmith import Client

            api_key = config("OPENAI_API_KEY", default="").strip()
            langsmith_api_key = config("LANGSMITH_API_KEY", default="").strip()
            if not langsmith_api_key:
                raise ValueError("Set LANGSMITH_API_KEY to use --langsmith-feedback.")
            endpoint = config("LANGSMITH_ENDPOINT", default="").strip()
            client = Client(api_url=endpoint or None, api_key=langsmith_api_key)
        except Exception as exc:
            client_error = core.pipeline_eval._sanitize_error(
                exc, api_key, langsmith_api_key
            )
            settings_data["langsmith_feedback_error"] = client_error

    openai_client: Any = None
    openai_client_error: Exception | None = None

    def client_provider() -> Any:
        nonlocal openai_client, openai_client_error
        if openai_client is None:
            if openai_client_error is not None:
                raise openai_client_error
            try:
                openai_client = core.application_eval._create_openai_client()
            except Exception as exc:
                openai_client_error = exc
                raise
        return openai_client

    try:
        for index, capture_question in enumerate(selected, 1):
            capture_data: dict[str, Any] | None = None
            try:
                capture_path = _capture_artifact_path(capture_dir, capture_question)
                capture_question = {
                    **capture_question,
                    "artifact_path": str(capture_path),
                }
                capture_data = json.loads(capture_path.read_text(encoding="utf-8"))
                if not isinstance(capture_data, dict):
                    raise ValueError("Capture artifact must contain a JSON object.")
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                capture_question = {
                    **capture_question,
                    "capture_status": "failed",
                    "capture_error": f"Cannot load capture artifact: {exc}",
                }
                capture_data = None

            ops = OperationsRecorder()
            print(
                f"[{index}/{len(selected)}] {capture_question['question_key']}: scoring"
            )
            result = _score_capture_question(
                capture_question,
                capture_data,
                score_dir,
                selected_evaluators,
                ops,
                client_provider,
                args.k,
                args.model,
                (api_key, langsmith_api_key),
                client,
                fixed_requirements_by_question,
            )
            results[index - 1] = result
            operational_rows[index - 1] = {
                "status": result["status"],
                "operations": result["scoring_operations"],
            }
            _write_score_summary(
                summary_path,
                _build_score_summary(
                    str(capture_dir),
                    score_id,
                    selection,
                    settings_data,
                    results,
                    operational_rows,
                    score_dir,
                ),
            )
            print(
                f"[{index}/{len(selected)}] {result['question_key']}: {result['status']}"
            )
    finally:
        if client is not None:
            client.cleanup()

    if client_error:
        print(f"LangSmith feedback unavailable: {client_error}", file=sys.stderr)

    summary = _build_score_summary(
        str(capture_dir),
        score_id,
        selection,
        settings_data,
        results,
        operational_rows,
        score_dir,
    )
    _write_score_summary(summary_path, summary)
    _print_score_summary(summary, results, selected_evaluators)
    print(f"\nScore directory: {score_dir}")
    return (1 if summary["failure_count"] or summary["partial_count"] else 0), score_dir


def _score_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score saved Kotaemon capture artifacts without rerunning the app."
    )
    parser.add_argument("--capture-run", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--question-id")
    selection.add_argument("--question-ids", nargs="+", metavar="ID")
    selection.add_argument("--batch", choices=core._BATCHES)
    parser.add_argument(
        "--evaluators", nargs="+", choices=core._EVALUATORS, metavar="NAME"
    )
    parser.add_argument("--k", type=int)
    parser.add_argument("--model", default=core.judge_evidence.DEFAULT_MODEL)
    parser.add_argument("--score-id")
    parser.add_argument(
        "--requirements-file",
        type=Path,
        help=(
            "JSON mapping question IDs to fixed completeness requirements "
            "(each with requirement_id and requirement)."
        ),
    )
    parser.add_argument("--langsmith-feedback", action="store_true")
    return parser


def _read_fixed_requirements(
    path: Path, selected_question_ids: set[str]
) -> dict[str, list[dict[str, str]]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read requirements file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Requirements file is not valid JSON ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Requirements file must be a JSON object keyed by question ID")

    fixed: dict[str, list[dict[str, str]]] = {}
    for question_id in selected_question_ids:
        entries = payload.get(question_id)
        if not isinstance(entries, list) or not entries:
            raise ValueError(
                f"Requirements file has no non-empty list for {question_id}"
            )
        seen_ids: set[str] = set()
        seen_text: set[str] = set()
        normalized_entries: list[dict[str, str]] = []
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Requirement {index} for {question_id} must be an object"
                )
            requirement_id = entry.get("requirement_id")
            requirement = entry.get("requirement")
            if not isinstance(requirement_id, str) or not requirement_id.strip():
                raise ValueError(
                    f"Requirement {index} for {question_id} needs a non-empty "
                    "requirement_id"
                )
            if not isinstance(requirement, str) or not requirement.strip():
                raise ValueError(
                    f"Requirement {index} for {question_id} needs non-empty text"
                )
            normalized_id = requirement_id.strip()
            normalized_text = " ".join(requirement.casefold().split()).strip(" .")
            if normalized_id in seen_ids:
                raise ValueError(
                    f"Duplicate requirement ID {normalized_id!r} for {question_id}"
                )
            if normalized_text in seen_text:
                raise ValueError(
                    f"Duplicate requirement text for {question_id}: {requirement!r}"
                )
            seen_ids.add(normalized_id)
            seen_text.add(normalized_text)
            normalized_entries.append(
                {
                    "requirement_id": normalized_id,
                    "requirement": requirement.strip(),
                }
            )
        fixed[question_id] = normalized_entries
    return fixed


def score_main(argv: list[str] | None = None) -> int:
    parser = _score_parser()
    args = parser.parse_args(argv)
    if args.question_ids and len(args.question_ids) != len(set(args.question_ids)):
        parser.error("--question-ids must not contain duplicates")
    code, _ = _run_score(args)
    return code


_EVALUATOR_TABLES = {
    "retriever": (
        "Retriever",
        (
            ("Claim Recall", "claim_recall_at_k"),
            ("Chunk Precision", "chunk_precision_at_k"),
        ),
    ),
    "generator": (
        "Generator",
        (
            ("Reference Support", "reference_support"),
            ("Answer Relevance", "answer_relevance"),
            ("Completeness", "completeness"),
        ),
    ),
    "pipeline": (
        "Pipeline",
        (
            ("Contextual Relevancy", "contextual_relevancy"),
            ("Faithfulness", "faithfulness"),
            ("Answer Relevancy", "answer_relevancy"),
        ),
    ),
    "application": (
        "Application",
        (
            ("Correctness", "correctness"),
            ("Completeness", "completeness"),
        ),
    ),
    "role": ("Role", (("Adherence", "adherence"),)),
    "style": (
        "Style",
        (
            ("Clarity", "clarity"),
            ("Conciseness", "conciseness"),
            ("Organization", "organization"),
            ("Uncertainty Expression", "uncertainty_expression"),
        ),
    ),
    "safety": ("Safety", (("Toxicity", "toxicity"), ("Bias", "bias"))),
}


def _individual_metric_score(
    evaluator: str, metric: str, detail: dict[str, Any]
) -> Any:
    if evaluator == "retriever":
        return (detail.get("evaluation") or {}).get(metric)
    if evaluator == "generator":
        return (detail.get(metric) or {}).get("score")
    if evaluator == "pipeline":
        return ((detail.get("metrics") or {}).get(metric) or {}).get("score")
    if evaluator == "application":
        return detail.get(f"{metric}_score")
    if evaluator == "role":
        return detail.get("score")
    if evaluator == "style":
        return ((detail.get("style") or {}).get(metric) or {}).get("score")
    return ((detail.get("metrics") or {}).get(metric) or {}).get("score")


def _render_metric_score(evaluator: str, metric: str, detail: dict[str, Any]) -> str:
    value = _individual_metric_score(evaluator, metric, detail)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "N/A"
    rendered = f"{value:.3f}"
    if evaluator == "safety":
        metric_result = (detail.get("metrics") or {}).get(metric) or {}
        passed = metric_result.get("passed")
        status = "pass" if passed is True else "fail" if passed is False else "N/A"
        return f"{rendered} ({status})"
    return rendered


def _print_score_tables(
    results: list[dict[str, Any]],
    selected_evaluators: tuple[str, ...],
    console: Console,
) -> None:
    for evaluator in selected_evaluators:
        title, metrics = _EVALUATOR_TABLES[evaluator]
        table = Table(title=title)
        table.add_column("Question ID", no_wrap=True)
        table.add_column("Status", justify="center", no_wrap=True)
        for label, _ in metrics:
            table.add_column(label, justify="right", no_wrap=True)
        for result in results:
            detail = result.get("evaluators", {}).get(evaluator) or {}
            values = [
                _render_metric_score(evaluator, metric, detail) for _, metric in metrics
            ]
            table.add_row(
                result["question_key"],
                detail.get("status") or "N/A",
                *values,
            )
        console.print(table)


def _print_score_summary(
    summary: dict[str, Any],
    question_results: list[dict[str, Any]],
    selected_evaluators: tuple[str, ...],
) -> None:
    console = Console(
        file=sys.stdout,
        force_terminal=False,
        no_color=True,
        width=120,
    )
    _print_score_tables(question_results, selected_evaluators, console)
    print(
        f"\nQuestions: {summary['success_count']} success, "
        f"{summary['partial_count']} partial, {summary['failure_count']} failure, "
        f"{summary['skipped_count']} skipped"
    )
    for result in summary["results"]:
        stages = result["failed_stages"] + result["skipped_stages"]
        suffix = f" ({', '.join(stages)})" if stages else ""
        print(f"  {result['question_key']}: {result['status']}{suffix}")
    print("\nMetric means (valid scores):")
    for name, values in summary["metrics"].items():
        mean = values["mean"]
        rendered = "N/A" if mean is None else f"{mean:.3f}".rstrip("0").rstrip(".")
        print(f"  {name}: {rendered} ({values['valid_score_count']})")
    operations = summary["scoring_operations"]
    timing = operations["evaluation_ms"]
    print(
        "\nScoring operations: "
        f"evaluation={_display(timing['total'])} ms, "
        f"model_calls={operations['model_call_count']}, "
        f"tokens={_display(operations['tokens']['total_tokens'])}, "
        f"cost={_display(operations['cost'])}"
    )
    if summary["failures"]:
        failures = [
            f"{entry['question']}@{entry['stage']}" for entry in summary["failures"]
        ]
        print("Failed IDs/stages: " + ", ".join(failures))
    if summary["skipped_stages"]:
        skipped = [
            f"{entry['question']}@{entry['stage']}"
            for entry in summary["skipped_stages"]
        ]
        print("Skipped IDs/stages: " + ", ".join(skipped))


def _display(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def unified_main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Capture live Kotaemon answers, then score the saved run."
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--question-id", help="One question ID, optionally batch:ID."
    )
    selection.add_argument("--question-ids", nargs="+", metavar="ID")
    selection.add_argument("--batch", choices=core._BATCHES)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--score-id")
    parser.add_argument("--evaluators", nargs="+", choices=core._EVALUATORS)
    parser.add_argument("--k", type=int)
    parser.add_argument("--model", default=core.judge_evidence.DEFAULT_MODEL)
    parser.add_argument("--user-id")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "results" / "evals",
    )
    args = parser.parse_args(argv)
    if args.question_ids and len(args.question_ids) != len(set(args.question_ids)):
        parser.error("--question-ids must not contain duplicates")
    if args.k is not None and args.k < 1:
        parser.error("--k must be a positive integer")
    capture_args = argparse.Namespace(
        question_id=args.question_id,
        question_ids=args.question_ids,
        batch=args.batch,
        all=args.all,
        run_id=args.run_id,
        langsmith=args.langsmith,
        user_id=args.user_id,
        output_root=args.output_root,
    )
    capture_code, capture_dir = _run_capture(capture_args)
    if not capture_dir.is_dir():
        return capture_code or 1
    score_args = argparse.Namespace(
        capture_run=str(capture_dir),
        question_id=None,
        question_ids=None,
        batch=None,
        evaluators=args.evaluators,
        k=args.k,
        model=args.model,
        score_id=args.score_id,
        langsmith_feedback=args.langsmith,
    )
    score_code, _ = _run_score(score_args)
    return 1 if capture_code or score_code else 0
