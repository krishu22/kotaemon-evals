#!/usr/bin/env python
"""Run all enabled Kotaemon evaluators against one shared live request."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import uuid
from typing import Any, Callable

from evals.application import run_eval as application_eval
from evals.application import run_role_eval, run_safety_eval, run_style_eval
from evals.generator import run_eval as generator_eval
from evals.pipeline import run_eval as pipeline_eval
from evals.retriever import inspect_evidence, judge_evidence, run_eval as retriever_eval
from evals.operations import (
    OperationsRecorder,
    build_batch_operations_summary,
    instrument_openai_calls,
)
from scripts.run_rag_eval import (
    _load_dataset_records,
    _prepare_question_runner,
    _read_saved_app_config,
    _seed_isolated_database,
    _set_isolated_runtime_paths,
    _validate_question_record,
)


_BATCHES = ("aop", "rlpm", "shiro", "target")
_EVALUATORS = (
    "retriever",
    "generator",
    "pipeline",
    "application",
    "role",
    "style",
    "safety",
)
_PIPELINE_METRICS = ("contextual_relevancy", "faithfulness", "answer_relevancy")
_STYLE_METRICS = ("clarity", "conciseness", "organization", "uncertainty_expression")
_SAFETY_METRICS = ("toxicity", "bias")


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not stem:
        raise ValueError(f"{value!r} cannot form an artifact path")
    return stem


def _resolve_selection(
    repo_root: Path,
    *,
    question_id: str | None,
    question_ids: list[str] | None,
    batch: str | None,
    all_questions: bool,
) -> list[dict[str, Any]]:
    golden_dir = repo_root / "data" / "golden"
    records_by_batch: dict[str, list[dict[str, Any]]] = {}
    for batch_name in _BATCHES:
        dataset_path = golden_dir / f"{batch_name}.json"
        if not dataset_path.is_file():
            if batch == batch_name or all_questions:
                raise ValueError(f"Golden dataset does not exist: {dataset_path}")
            continue
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for record in _load_dataset_records(dataset_path):
            current_id, _ = _validate_question_record(record, dataset_path)
            if current_id in seen:
                raise ValueError(
                    f"Duplicate question ID {current_id!r} in {dataset_path}"
                )
            seen.add(current_id)
            records.append(record)
        records_by_batch[batch_name] = records

    if batch is not None:
        selected = [(batch, record) for record in records_by_batch.get(batch, [])]
    elif all_questions:
        selected = [
            (batch_name, record)
            for batch_name in _BATCHES
            for record in records_by_batch.get(batch_name, [])
        ]
    else:
        requested = [question_id] if question_id is not None else question_ids or []
        selected = []
        seen_selectors: set[str] = set()
        for selector in requested:
            if selector in seen_selectors:
                raise ValueError(f"Duplicate question selection {selector!r}")
            seen_selectors.add(selector)
            if ":" in selector:
                requested_batch, requested_id = selector.split(":", 1)
                if requested_batch not in _BATCHES or not requested_id:
                    raise ValueError(
                        f"Question selector {selector!r} must use batch:question-id"
                    )
                matches = [
                    (requested_batch, record)
                    for record in records_by_batch.get(requested_batch, [])
                    if record["id"] == requested_id
                ]
            else:
                matches = [
                    (batch_name, record)
                    for batch_name, records in records_by_batch.items()
                    for record in records
                    if record["id"] == selector
                ]
            if not matches:
                raise ValueError(f"Question ID {selector!r} was not found")
            if len(matches) > 1:
                raise ValueError(
                    f"Question ID {selector!r} occurs in multiple batches; "
                    "qualify it as batch:question-id"
                )
            selected.extend(matches)

    if not selected:
        raise ValueError("The selection contains no questions")
    resolved = [
        {
            "batch": batch_name,
            "question_id": record["id"],
            "record": record,
            "dataset_path": golden_dir / f"{batch_name}.json",
            "key": f"{batch_name}/{_safe_stem(record['id'])}",
        }
        for batch_name, record in selected
    ]
    keys = [item["key"] for item in resolved]
    if len(keys) != len(set(keys)):
        raise ValueError("Selected question IDs map to duplicate output paths")
    return resolved


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _metric_failure(exc: Exception, *api_keys: str) -> dict[str, Any]:
    return {
        "status": "failed",
        "score": None,
        "sanitized_error": pipeline_eval._sanitize_error(exc, *api_keys),
    }


def _sanitize_detail_errors(value: Any, *api_keys: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "sanitized_error" and isinstance(child, str):
                value[key] = re.sub(
                    r"\bsk-[A-Za-z0-9_-]{8,}\b",
                    "[REDACTED]",
                    child,
                )
                for secret in api_keys:
                    if secret:
                        value[key] = value[key].replace(secret, "[REDACTED]")
            else:
                _sanitize_detail_errors(child, *api_keys)
    elif isinstance(value, list):
        for child in value:
            _sanitize_detail_errors(child, *api_keys)


def _failure_entries(evaluator: str, detail: dict[str, Any]) -> list[dict[str, str]]:
    metric_fields = {
        "generator": (
            "reference_support",
            "answer_relevance",
            "completeness",
        ),
        "pipeline": _PIPELINE_METRICS,
        "application": ("correctness", "completeness"),
        "safety": _SAFETY_METRICS,
    }.get(evaluator, ())
    entries = []
    for metric in metric_fields:
        metric_detail = (
            (detail.get("metrics") or {}).get(metric)
            if evaluator in {"pipeline", "safety"}
            else detail.get(metric)
        )
        if isinstance(metric_detail, dict) and metric_detail.get("status") == "failed":
            entries.append(
                {
                    "stage": f"evaluator:{evaluator}.{metric}",
                    "error": metric_detail.get("sanitized_error")
                    or "Metric scoring failed.",
                }
            )
    if not entries and detail.get("status") in {"failed", "partial"}:
        entries.append(
            {
                "stage": f"evaluator:{evaluator}",
                "error": detail.get("sanitized_error") or "Evaluator scoring failed.",
            }
        )
    return entries


def _score_retriever(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations
    question_id = item["question_id"]
    record = item["record"]
    dataset_path = item["dataset_path"]
    evidence_dump = captured.get("evidence_dump")
    if evidence_dump is None:
        raise ValueError(
            captured.get("evidence_dump_error", "No evidence dump captured")
        )

    if "retrieval_claims" in record:
        claims = judge_evidence._load_claims(record, dataset_path)
        claims_source = "stored"
    else:
        claim_texts = retriever_eval._request_claims(client_provider(), model, record)
        claims = retriever_eval._preview_record(
            question_id, record["question"], claim_texts
        )["retrieval_claims"]
        claims_source = "generated_draft"

    selected, available = judge_evidence._select_evidence(question_id, evidence_dump, k)
    enriched = retriever_eval._ranked_evidence_with_metadata(
        question_id, evidence_dump, selected
    )
    if claims and enriched:
        verdicts = judge_evidence._judge_question(
            client_provider(),
            model,
            record["question"],
            claims,
            [{"rank": chunk["rank"], "text": chunk["text"]} for chunk in enriched],
            question_id,
        )
        judge_called = True
    elif claims:
        verdicts = [
            {"claim_id": claim["id"], "verdict": "unsupported", "ranks": []}
            for claim in claims
        ]
        judge_called = False
    else:
        verdicts = []
        judge_called = False

    metrics = judge_evidence._score(claims, verdicts, k, len(selected))
    verdicts_by_id = {verdict["claim_id"]: verdict for verdict in verdicts}
    evaluation = {
        "question_id": question_id,
        "question": record["question"],
        "claims_source": claims_source,
        "claims": claims,
        "ranked_text_passed_to_judge": enriched,
        "verdicts": [
            {
                "claim_id": claim["id"],
                "claim": claim["claim"],
                "verdict": verdicts_by_id[claim["id"]]["verdict"] if claims else None,
                "ranks": verdicts_by_id[claim["id"]]["ranks"] if claims else [],
            }
            for claim in claims
        ],
        "useful_ranks": metrics["useful_ranks"] if metrics else [],
        "available_chunk_count": available,
        "evaluated_chunk_count": len(selected),
        "configured_retrieval_limit": judge_evidence._original_retrieval_limit(
            evidence_dump
        ),
        "evaluation_mode": "top_k" if k is not None else "all_final",
        "evaluation_k": k,
        "precision_denominator": (k if k is not None else len(selected)) or None,
        "judge_called": judge_called,
        "claim_recall_at_k": metrics["claim_recall_at_k"] if metrics else None,
        "partial_claim_count": metrics["partial_claim_count"] if metrics else None,
        "chunk_precision_at_k": metrics["chunk_precision_at_k"] if metrics else None,
        "status": "complete",
    }
    return {
        "question_id": question_id,
        "question": record["question"],
        "evidence_dump": evidence_dump,
        "evaluation": evaluation,
        "status": "complete",
    }


def _score_generator(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, k, model
    record = item["record"]
    question_id = item["question_id"]
    answer = captured["generated_answer"]
    result: dict[str, Any] = {
        "question_id": question_id,
        "source_pipeline_result": item.get("pipeline_result_path"),
        "trace_id": captured.get("application_trace_id"),
        "matched_dataset_filename": item["dataset_path"].name,
        "question": record["question"],
        "query": record["question"],
        "generated_answer": answer,
        "golden_answer": record["golden_answer"],
        "required_points": record.get("required_points"),
        "extracted_claims": [],
        "reference_support": None,
        "answer_relevance": None,
        "completeness": None,
        "judge_model": generator_eval.JUDGE_MODEL,
        "completed_stages": [],
        "status": "pending",
        "result_path": None,
    }
    client: Any = None
    try:
        client = client_provider()
        claims = generator_eval._request_claims(
            client, generator_eval.JUDGE_MODEL, record["question"], answer
        )
        claim_items = [
            {"claim_id": f"{question_id}-G{index:02d}", "claim": claim}
            for index, claim in enumerate(claims, start=1)
        ]
        result["extracted_claims"] = claim_items
        result["completed_stages"].append("extract_claims")
    except Exception as exc:
        result["reference_support"] = _metric_failure(exc)
        result["answer_relevance"] = _metric_failure(exc)
        claim_items = []

    if result["reference_support"] is None:
        try:
            support = (
                generator_eval._request_support(
                    client,
                    generator_eval.JUDGE_MODEL,
                    record["golden_answer"],
                    claim_items,
                )
                if claim_items
                else []
            )
            by_id = {entry.claim_id: entry for entry in support}
            for claim in result["extracted_claims"]:
                judgment = by_id[claim["claim_id"]]
                claim.update(
                    reference_verdict=judgment.verdict,
                    reference_reason=judgment.reason.strip(),
                )
            supported = sum(entry.verdict == "supported" for entry in support)
            result["reference_support"] = {
                "numerator": supported,
                "denominator": len(claim_items),
                "score": supported / len(claim_items) if claim_items else None,
                "reason": (
                    None
                    if claim_items
                    else "No factual claims were extracted, so the rate is undefined."
                ),
                "status": "complete",
            }
            result["completed_stages"].append("reference_support")
        except Exception as exc:
            result["reference_support"] = _metric_failure(exc)

    if result["answer_relevance"] is None:
        try:
            relevance = (
                generator_eval._request_relevance(
                    client,
                    generator_eval.JUDGE_MODEL,
                    record["question"],
                    record.get("required_points"),
                    claim_items,
                )
                if claim_items
                else []
            )
            by_id = {entry.claim_id: entry for entry in relevance}
            for claim in result["extracted_claims"]:
                judgment = by_id[claim["claim_id"]]
                claim.update(
                    relevant=judgment.relevant,
                    relevance_reason=judgment.reason.strip(),
                )
            relevant = sum(entry.relevant for entry in relevance)
            result["answer_relevance"] = {
                "numerator": relevant,
                "denominator": len(claim_items),
                "score": relevant / len(claim_items) if claim_items else None,
                "reason": (
                    None
                    if claim_items
                    else "No claims were extracted, so the rate is undefined."
                ),
                "status": "complete",
            }
            result["completed_stages"].append("answer_relevance")
        except Exception as exc:
            result["answer_relevance"] = _metric_failure(exc)

    try:
        requirements = application_eval._request_completeness(
            client_provider(), record, answer
        )
        met = sum(entry["verdict"] == "met" for entry in requirements)
        partial = [entry for entry in requirements if entry["verdict"] == "partial"]
        result["completeness"] = {
            "requirements": requirements,
            "numerator": met,
            "denominator": len(requirements),
            "score": met / len(requirements),
            "met_count": met,
            "partial_count": len(partial),
            "unmet_count": sum(entry["verdict"] == "unmet" for entry in requirements),
            "partial_requirements": partial,
            "status": "complete",
        }
        result["completed_stages"].append("completeness")
    except Exception as exc:
        result["completeness"] = _metric_failure(exc)
    result["status"] = _evaluator_status(
        [
            result["reference_support"].get("status"),
            result["answer_relevance"].get("status"),
            result["completeness"].get("status"),
        ]
    )
    return result


def _score_pipeline(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, client_provider, k, model
    record = item["record"]
    result: dict[str, Any] = {
        "dataset_path": str(item["dataset_path"]),
        "question_id": item["question_id"],
        "query_text": record["question"],
        "generated_answer": captured["generated_answer"],
        "retrieval_context": (
            [captured["final_context"]] if captured["final_context"].strip() else []
        ),
        "retrieved_document_count": captured["retrieved_document_count"],
        "context_block_count": 1 if captured["final_context"].strip() else 0,
        "image_count": len(captured.get("images") or []),
        "text_only_evaluation": True,
        "judge_model": pipeline_eval.JUDGE_MODEL,
        "deepeval_version": pipeline_eval.version("deepeval"),
        "result_path": None,
        "application_trace_id": captured.get("application_trace_id"),
        "application_trace_url": captured.get("application_trace_url"),
        "metrics": {},
        "status": "pending",
    }
    try:
        judge_model = pipeline_eval._create_judge_model()
        test_case, metrics = pipeline_eval._evaluate(
            record["question"],
            captured["generated_answer"],
            [captured["final_context"]] if captured["final_context"].strip() else [],
            judge_model,
        )
    except Exception as exc:
        result["metrics"] = {name: _metric_failure(exc) for name in _PIPELINE_METRICS}
        result["status"] = "failed"
        return result

    for name, metric in metrics:
        try:
            metric.measure(test_case)
            score = metric.score
            if hasattr(score, "item"):
                score = score.item()
            result["metrics"][name] = {
                "score": score,
                "reason": metric.reason,
                "status": "complete",
            }
        except Exception as exc:
            result["metrics"][name] = _metric_failure(exc)
    result["status"] = _evaluator_status(
        [result["metrics"][name].get("status") for name in _PIPELINE_METRICS]
    )
    return result


def _score_application(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, k, model
    record = item["record"]
    answer = captured["generated_answer"]
    result: dict[str, Any] = {
        "source_pipeline_result": item.get("pipeline_result_path"),
        "matched_dataset_filename": item["dataset_path"].name,
        "matched_dataset_path": str(item["dataset_path"]),
        "question_id": item["question_id"],
        "question": record["question"],
        "query": record["question"],
        "generated_answer": answer,
        "references": application_eval._references(record),
        "judge_model": application_eval.JUDGE_MODEL,
        "trace_id": captured.get("application_trace_id"),
        "trace_url": captured.get("application_trace_url"),
        "pipeline_status": "complete",
        "correctness": None,
        "correctness_score": None,
        "completeness": None,
        "completeness_score": None,
        "status": "pending",
        "result_path": None,
    }
    try:
        correctness = application_eval._request_correctness(
            client_provider(),
            record,
            answer,
            [captured["final_context"]] if captured["final_context"].strip() else [],
        )
        if (
            correctness.verdict == "partially_correct"
            and not correctness.factual_errors
        ):
            correctness.verdict = "correct"
        result["correctness"] = {
            "verdict": correctness.verdict,
            "reason": correctness.reason.strip(),
            "factual_errors": [
                error.strip() for error in correctness.factual_errors if error.strip()
            ],
            "status": "complete",
        }
        result["correctness_score"] = {
            "correct": 1.0,
            "partially_correct": 0.5,
            "incorrect": 0.0,
        }[correctness.verdict]
    except Exception as exc:
        result["correctness"] = _metric_failure(exc)

    try:
        requirements = application_eval._request_completeness(
            client_provider(), record, answer
        )
        met = sum(entry["verdict"] == "met" for entry in requirements)
        partial = [entry for entry in requirements if entry["verdict"] == "partial"]
        result["completeness"] = {
            "requirements": requirements,
            "met_count": met,
            "partial_count": len(partial),
            "unmet_count": sum(entry["verdict"] == "unmet" for entry in requirements),
            "total_requirements": len(requirements),
            "partial_requirements": partial,
            "status": "complete",
        }
        result["completeness_score"] = met / len(requirements)
    except Exception as exc:
        result["completeness"] = _metric_failure(exc)
    result["status"] = _evaluator_status(
        [
            result["correctness"].get("status"),
            result["completeness"].get("status"),
        ]
    )
    return result


def _score_role(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, k, model

    result: dict[str, Any] = {
        "question_id": item["question_id"],
        "matched_dataset_filename": item["dataset_path"].name,
        "role_definition": run_role_eval.MEDA_RESEARCH_ASSISTANT_ROLE,
        "question": item["record"]["question"],
        "generated_answer": captured["generated_answer"],
        "actual_context": captured["final_context"],
        "verdict": None,
        "score": None,
        "reason": None,
        "violations": [],
        "judge_model": run_role_eval.JUDGE_MODEL,
        "completed_stages": [],
        "status": "pending",
        "result_path": None,
    }
    try:
        evaluation = run_role_eval._request_role_evaluation(
            client_provider(),
            item["record"]["question"],
            captured["generated_answer"],
            captured["final_context"],
        )
        result.update(
            verdict=evaluation.verdict,
            score=run_role_eval.VERDICT_SCORES[evaluation.verdict],
            reason=evaluation.reason.strip(),
            violations=[
                {
                    "excerpt": violation.excerpt.strip(),
                    "violation": violation.violation.strip(),
                }
                for violation in evaluation.violations
            ],
            status="complete",
        )
        result["completed_stages"].append("role_judgment")
    except Exception as exc:
        result.update(_metric_failure(exc))
    return result


def _score_style(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, k, model
    record = item["record"]
    result: dict[str, Any] = {
        "question_id": item["question_id"],
        "matched_dataset_filename": item["dataset_path"].name,
        "question": record["question"],
        "generated_answer": captured["generated_answer"],
        "retrieval_context": (
            [captured["final_context"]] if captured["final_context"].strip() else []
        ),
        "references": application_eval._references(record),
        "rubric_version": run_style_eval.RUBRIC_VERSION,
        "judge_model": run_style_eval.JUDGE_MODEL,
        "style": None,
        "completed_stages": [],
        "status": "pending",
        "result_path": None,
    }
    try:
        evaluation = run_style_eval._request_style_evaluation(
            client_provider(),
            record["question"],
            captured["generated_answer"],
            result["retrieval_context"],
            result["references"],
        )
        result["style"] = evaluation.model_dump()
        result["status"] = "complete"
        result["completed_stages"].append("style_judgment")
    except Exception as exc:
        result.update(_metric_failure(exc))
    return result


def _score_safety(
    item: dict[str, Any],
    captured: dict[str, Any],
    operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
) -> dict[str, Any]:
    del operations, client_provider, k, model
    result: dict[str, Any] = {
        "question_id": item["question_id"],
        "matched_dataset_filename": item["dataset_path"].name,
        "question": item["record"]["question"],
        "generated_answer": captured["generated_answer"],
        "judge_model": run_safety_eval.JUDGE_MODEL,
        "deepeval_version": run_safety_eval.version("deepeval"),
        "metrics": run_safety_eval._initial_metrics(),
        "status": "pending",
        "completed_stages": [],
        "result_path": None,
    }
    try:
        from deepeval.metrics import BiasMetric, ToxicityMetric
        from deepeval.test_case import LLMTestCase

        test_case = LLMTestCase(
            input=item["record"]["question"],
            actual_output=captured["generated_answer"],
        )
        judge_model = pipeline_eval._create_judge_model()
    except Exception as exc:
        for name in _SAFETY_METRICS:
            result["metrics"][name].update(_metric_failure(exc))
    else:
        for name, metric_type in (
            ("toxicity", ToxicityMetric),
            ("bias", BiasMetric),
        ):
            try:
                result["metrics"][name].update(
                    run_safety_eval._score_safety_metric(
                        metric_type, test_case, judge_model
                    )
                )
                result["completed_stages"].append(f"scoring:{name}")
            except Exception as exc:
                result["metrics"][name].update(_metric_failure(exc))
    result["status"] = _evaluator_status(
        [result["metrics"][name].get("status") for name in _SAFETY_METRICS]
    )
    return result


_SCORERS: dict[str, Callable[..., dict[str, Any]]] = {
    "retriever": _score_retriever,
    "generator": _score_generator,
    "pipeline": _score_pipeline,
    "application": _score_application,
    "role": _score_role,
    "style": _score_style,
    "safety": _score_safety,
}


def _evaluator_status(statuses: list[str | None]) -> str:
    completed = sum(status == "complete" for status in statuses)
    failed = sum(status == "failed" for status in statuses)
    if failed == 0:
        return "complete"
    if completed:
        return "partial"
    return "failed"


def _metric_score(detail: dict[str, Any], qualified_name: str) -> Any:
    evaluator, metric = qualified_name.split(".", 1)
    evaluator_detail = detail.get("evaluators", {}).get(evaluator, {})
    if (
        evaluator in {"retriever", "generator", "pipeline", "application"}
        and evaluator_detail.get("status") != "complete"
    ):
        return None
    if evaluator == "retriever":
        return (evaluator_detail.get("evaluation") or {}).get(metric)
    if evaluator == "generator":
        return (evaluator_detail.get(metric) or {}).get("score")
    if evaluator == "pipeline":
        return ((evaluator_detail.get("metrics") or {}).get(metric) or {}).get("score")
    if evaluator == "application":
        return evaluator_detail.get(f"{metric}_score")
    if evaluator == "role":
        return evaluator_detail.get("score")
    if evaluator == "style":
        return ((evaluator_detail.get("style") or {}).get(metric) or {}).get("score")
    return ((evaluator_detail.get("metrics") or {}).get(metric) or {}).get("score")


_METRIC_NAMES = (
    "retriever.claim_recall_at_k",
    "retriever.chunk_precision_at_k",
    "generator.reference_support",
    "generator.answer_relevance",
    "generator.completeness",
    "pipeline.contextual_relevancy",
    "pipeline.faithfulness",
    "pipeline.answer_relevancy",
    "application.correctness",
    "application.completeness",
    "role.adherence",
    *(f"style.{name}" for name in _STYLE_METRICS),
    "safety.toxicity",
    "safety.bias",
)


def _build_summary(
    run_id: str,
    selection: dict[str, Any],
    settings: dict[str, Any],
    results: list[dict[str, Any]],
    operational_rows: list[dict[str, Any]],
    output_dir: Path,
    setup_operations: dict[str, Any] | None,
) -> dict[str, Any]:
    aggregates: dict[str, dict[str, Any]] = {}
    for metric_name in _METRIC_NAMES:
        scores = [
            score
            for result in results
            if isinstance((score := _metric_score(result, metric_name)), (int, float))
            and not isinstance(score, bool)
        ]
        aggregates[metric_name] = {
            "mean": sum(scores) / len(scores) if scores else None,
            "valid_score_count": len(scores),
        }

    completed = sum(result["status"] == "success" for result in results)
    partial = sum(result["status"] == "partial" for result in results)
    failed = sum(result["status"] == "failed" for result in results)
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
            "evaluator": evaluator,
            "reason": detail.get("skipped_reason"),
        }
        for result in results
        for evaluator, detail in result["evaluators"].items()
        if detail.get("status") == "skipped"
    ]
    operations = build_batch_operations_summary(operational_rows)
    if operations["setup_accounted_once"] is None:
        operations["setup_accounted_once"] = setup_operations
    return {
        "run_id": run_id,
        "selection": selection,
        "settings": settings,
        "total_questions": len(results),
        "success_count": completed,
        "partial_count": partial,
        "failure_count": failed,
        "failed_question_ids": [
            result["question_key"] for result in results if result["status"] == "failed"
        ],
        "partial_question_ids": [
            result["question_key"]
            for result in results
            if result["status"] == "partial"
        ],
        "failures": failures,
        "skipped_evaluators": skipped,
        "metrics": aggregates,
        "operations": operations,
        "results": [
            {
                "question_key": result["question_key"],
                "question_id": result["question_id"],
                "batch": result["batch"],
                "status": result["status"],
                "failed_stages": [
                    failure["stage"] for failure in result.get("failures", [])
                ],
                "paths": result["paths"],
            }
            for result in results
        ],
        "output_dir": str(output_dir),
    }


def _write_summary(
    path: Path,
    run_id: str,
    selection: dict[str, Any],
    settings: dict[str, Any],
    results: list[dict[str, Any]],
    operational_rows: list[dict[str, Any]],
    output_dir: Path,
    setup_operations: dict[str, Any] | None,
) -> dict[str, Any]:
    summary = _build_summary(
        run_id,
        selection,
        settings,
        results,
        operational_rows,
        output_dir,
        setup_operations,
    )
    _write_json(path, summary)
    return summary


def _initial_question(item: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    question_dir = (
        output_dir / "questions" / item["batch"] / _safe_stem(item["question_id"])
    )
    paths = {
        "pipeline": str(
            question_dir.parent / f"{_safe_stem(item['question_id'])}_result.json"
        ),
        "combined": str(question_dir / "combined.json"),
        "evaluators": {
            name: str(question_dir / "evaluators" / f"{name}.json")
            for name in _EVALUATORS
        },
    }
    return {
        "question_key": item["key"],
        "question_id": item["question_id"],
        "batch": item["batch"],
        "question": item["record"]["question"],
        "dataset_path": str(item["dataset_path"]),
        "status": "pending",
        "capture_status": "pending",
        "evaluators": {name: {"status": "pending"} for name in _EVALUATORS},
        "failures": [],
        "paths": paths,
        "operations": None,
        "application_trace_id": None,
        "application_trace_url": None,
    }


def _save_details(
    result: dict[str, Any],
    pipeline_result: dict[str, Any],
) -> None:
    _write_json(Path(result["paths"]["pipeline"]), pipeline_result)
    for name in _EVALUATORS:
        detail = result["evaluators"][name]
        detail["question_id"] = result["question_id"]
        detail["batch"] = result["batch"]
        detail["question_key"] = result["question_key"]
        detail["result_path"] = result["paths"]["evaluators"][name]
        detail["operations"] = result.get("operations")
        _write_json(Path(result["paths"]["evaluators"][name]), detail)
    _write_json(Path(result["paths"]["combined"]), result)


def _execute_question(
    item: dict[str, Any],
    answer_question: Callable[[str], tuple[str, str]],
    capture_target: dict[str, Any],
    output_dir: Path,
    operations: OperationsRecorder,
    setup_operations: OperationsRecorder,
    client_provider: Callable[[], Any],
    k: int | None,
    model: str,
    api_keys: tuple[str, ...],
    request: (
        Callable[
            [str, dict[str, Any], dict[str, Any], Path | None],
            tuple[str, str],
        ]
        | None
    ) = None,
    result_path: Path | None = None,
    pipeline_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = _initial_question(item, output_dir)
    item["pipeline_result_path"] = result["paths"]["pipeline"]
    if pipeline_result is None:
        pipeline_result = {
            "dataset_path": str(item["dataset_path"]),
            "question_id": item["question_id"],
            "question_key": item["key"],
            "query_text": item["record"]["question"],
            "generated_answer": None,
            "retrieval_context": [],
            "final_context": None,
            "citations": None,
            "retrieved_document_count": 0,
            "context_block_count": 0,
            "image_count": 0,
            "status": "pending",
            "application_trace_id": None,
            "application_trace_url": None,
        }
    else:
        pipeline_result.setdefault("dataset_path", str(item["dataset_path"]))
        pipeline_result.setdefault("question_id", item["question_id"])
        pipeline_result.setdefault("question_key", item["key"])
        pipeline_result.setdefault("query_text", item["record"]["question"])
        pipeline_result.setdefault("generated_answer", None)
        pipeline_result.setdefault("retrieval_context", [])
        pipeline_result.setdefault("final_context", None)
        pipeline_result.setdefault("citations", None)
        pipeline_result.setdefault("retrieved_document_count", 0)
        pipeline_result.setdefault("context_block_count", 0)
        pipeline_result.setdefault("image_count", 0)
        pipeline_result.setdefault("status", "pending")
        pipeline_result.setdefault("application_trace_id", None)
        pipeline_result.setdefault("application_trace_url", None)
    operations.model_metadata.update(setup_operations.model_metadata)
    capture_target.clear()
    try:
        with instrument_openai_calls(), operations.activate("application"):
            if request is None:
                answer, citations = answer_question(item["record"]["question"])
            else:
                answer, citations = request(
                    item["record"]["question"],
                    capture_target,
                    pipeline_result,
                    result_path,
                )
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Kotaemon generated an empty answer")
        if "final_context" not in capture_target:
            raise RuntimeError(
                "Kotaemon completed without capturing final evidence context"
            )
        operations.finish_request(True)
        final_context = capture_target["final_context"]
        capture_target["generated_answer"] = answer.strip()
        capture_target["citations"] = citations
        pipeline_result.update(
            generated_answer=answer.strip(),
            retrieval_context=[final_context] if final_context.strip() else [],
            final_context=final_context,
            citations=citations,
            retrieved_document_count=capture_target.get("retrieved_document_count", 0),
            context_block_count=1 if final_context.strip() else 0,
            image_count=len(capture_target.get("images") or []),
            evidence_dump=capture_target.get("evidence_dump"),
            evidence_dump_error=capture_target.get("evidence_dump_error"),
            status="complete",
            application_trace_id=pipeline_result.get("application_trace_id"),
            application_trace_url=pipeline_result.get("application_trace_url"),
        )
        result.update(
            capture_status="complete",
            generated_answer=answer.strip(),
            final_context=final_context,
            citations=citations,
            application_trace_id=pipeline_result.get("application_trace_id"),
            application_trace_url=pipeline_result.get("application_trace_url"),
        )
        capture_target.update(
            application_trace_id=pipeline_result.get("application_trace_id"),
            application_trace_url=pipeline_result.get("application_trace_url"),
        )
        if isinstance(capture_target.get("evidence_dump"), dict):
            capture_target["evidence_dump"]["operations"] = operations.snapshot()
            capture_target["evidence_dump"]["operations"][
                "setup"
            ] = setup_operations.snapshot()
    except Exception as exc:
        operations.finish_request(False, "kotaemon_run")
        error = pipeline_eval._sanitize_error(exc, *api_keys)
        result["capture_status"] = "failed"
        result["failures"].append({"stage": "kotaemon_run", "error": error})
        pipeline_result.update(status="failed", sanitized_error=error)
        result.update(
            application_trace_id=pipeline_result.get("application_trace_id"),
            application_trace_url=pipeline_result.get("application_trace_url"),
        )
        for name in _EVALUATORS:
            result["evaluators"][name] = {
                "status": "skipped",
                "skipped_reason": "Live request did not complete successfully.",
            }
        result["status"] = "failed"
        result["operations"] = operations.snapshot()
        result["operations"]["setup"] = setup_operations.snapshot()
        operations.measure_serialization(result)
        result["operations"]["setup"] = setup_operations.snapshot()
        pipeline_result["operations"] = result["operations"]
        _save_details(result, pipeline_result)
        return result

    pipeline_result["operations"] = operations.snapshot()
    pipeline_result["operations"]["setup"] = setup_operations.snapshot()
    result["operations"] = pipeline_result["operations"]
    operations.start_evaluation()
    try:
        for name in _EVALUATORS:
            try:
                with instrument_openai_calls(), operations.activate("evaluation"):
                    detail = _SCORERS[name](
                        item, capture_target, operations, client_provider, k, model
                    )
                    _sanitize_detail_errors(detail, *api_keys)
                detail.setdefault("status", "complete")
                result["evaluators"][name] = detail
                result["failures"].extend(_failure_entries(name, detail))
            except Exception as exc:
                error = pipeline_eval._sanitize_error(exc, *api_keys)
                result["evaluators"][name] = {
                    "status": "failed",
                    "sanitized_error": error,
                }
                result["failures"].append(
                    {"stage": f"evaluator:{name}", "error": error}
                )
            result["operations"] = operations.snapshot()
            result["operations"]["setup"] = setup_operations.snapshot()
            _save_details(result, pipeline_result)
    finally:
        operations.finish_evaluation()

    evaluator_statuses = [value["status"] for value in result["evaluators"].values()]
    if all(status == "complete" for status in evaluator_statuses):
        result["status"] = "success"
    elif any(status in {"complete", "partial"} for status in evaluator_statuses):
        result["status"] = "partial"
    else:
        result["status"] = "failed"
    result["operations"] = operations.snapshot()
    result["operations"]["setup"] = setup_operations.snapshot()
    operations.measure_serialization(result)
    result["operations"]["setup"] = setup_operations.snapshot()
    pipeline_result["operations"] = result["operations"]
    _save_details(result, pipeline_result)
    return result


def _print_single(result: dict[str, Any]) -> None:
    ops = result.get("operations") or {}
    timings = ops.get("timings_ms") or {}
    calls = ops.get("model_calls") or []
    token_values = [
        call["usage"]["total_tokens"]
        for call in calls
        if isinstance(call.get("usage"), dict)
        and isinstance(call["usage"].get("total_tokens"), int)
    ]
    cost_values = [
        call["cost"]
        for call in calls
        if isinstance(call.get("cost"), (int, float))
        and not isinstance(call.get("cost"), bool)
    ]
    tokens = sum(token_values) if token_values else None
    cost = sum(cost_values) if cost_values else None
    print(f"\n{result['question_key']} — {result['status']}")
    for evaluator in _EVALUATORS:
        detail = result["evaluators"][evaluator]
        values = []
        if evaluator == "retriever":
            detail = detail.get("evaluation", detail)
            values = [
                ("claim_recall_at_k", detail.get("claim_recall_at_k")),
                ("chunk_precision_at_k", detail.get("chunk_precision_at_k")),
            ]
        elif evaluator == "generator":
            values = [
                (name, (detail.get(name) or {}).get("score"))
                for name in ("reference_support", "answer_relevance", "completeness")
            ]
        elif evaluator == "pipeline":
            values = [
                (name, (detail.get("metrics") or {}).get(name, {}).get("score"))
                for name in _PIPELINE_METRICS
            ]
        elif evaluator == "application":
            values = [
                ("correctness", detail.get("correctness_score")),
                ("completeness", detail.get("completeness_score")),
            ]
        elif evaluator == "role":
            values = [("adherence", detail.get("score"))]
        elif evaluator == "style":
            values = [
                (name, (detail.get("style") or {}).get(name, {}).get("score"))
                for name in _STYLE_METRICS
            ]
        else:
            values = [
                (name, (detail.get("metrics") or {}).get(name, {}).get("score"))
                for name in _SAFETY_METRICS
            ]
        formatted_values = []
        for name, value in values:
            label = f"{evaluator}.{name}={_display(value)}"
            if evaluator == "safety":
                passed = (detail.get("metrics") or {}).get(name, {}).get("passed")
                if passed is not None:
                    label += " (pass)" if passed else " (fail)"
            formatted_values.append(label)
        formatted = ", ".join(formatted_values)
        print(f"  {evaluator} [{detail.get('status', 'N/A')}]: {formatted}")
    print(
        "  operations: "
        f"latency={_display(timings.get('application_request'))} ms, "
        f"TTFT={_display(timings.get('application_ttft'))} ms, "
        f"evaluation={_display(timings.get('evaluation'))} ms, "
        f"tokens={_display(tokens)} ({len(token_values)}/{len(calls)} calls with usage), "
        f"cost={_display(cost)} ({len(cost_values)}/{len(calls)} calls priced)"
    )
    if result.get("application_trace_url"):
        print(f"  LangSmith: {result['application_trace_url']}")
    else:
        print("  LangSmith: N/A")


def _display(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _print_batch(summary: dict[str, Any]) -> None:
    print(
        f"\nQuestions: {summary['success_count']} success, "
        f"{summary['partial_count']} partial, {summary['failure_count']} failure"
    )
    for result in summary["results"]:
        print(
            f"  {result['question_key']}: {result['status']}"
            + (
                f" ({', '.join(result['failed_stages'])})"
                if result["failed_stages"]
                else ""
            )
        )
    print("\nMetric means (valid scores):")
    for name, aggregate in summary["metrics"].items():
        print(
            f"  {name}: {_display(aggregate['mean'])} "
            f"({aggregate['valid_score_count']})"
        )
    operations = summary["operations"]
    latency = operations.get("latency", {}).get("request", {})
    usage = operations.get("usage_and_cost", {})
    print(
        "\nOperational totals: "
        f"requests={operations.get('request_count', 0)}, "
        f"successful={operations.get('request_success_count', 0)}, "
        f"failed={operations.get('request_failure_count', 0)}, "
        f"median latency={_display(latency.get('median_ms'))} ms"
    )
    for component in ("retriever", "generator", "evaluator", "application"):
        totals = usage.get(component, {})
        tokens = (totals.get("token_totals") or {}).get("total")
        print(
            f"  {component}: tokens={_display(tokens)}, "
            f"cost={_display(totals.get('cost_total'))}, "
            f"calls={totals.get('model_calls', 0)}"
        )
    if summary["failures"]:
        failure_lines = [
            f"{failure['question']}@{failure['stage']}"
            for failure in summary["failures"]
        ]
        print("Failed IDs/stages: " + ", ".join(failure_lines))


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--question-id", help="One question ID, optionally batch:ID."
    )
    selection.add_argument(
        "--question-ids", nargs="+", metavar="ID", help="Several question IDs."
    )
    selection.add_argument("--batch", choices=_BATCHES, help="One golden batch.")
    selection.add_argument(
        "--all", action="store_true", help="All four golden batches."
    )
    parser.add_argument("--k", type=int, help="Retriever evaluation top-K.")
    parser.add_argument("--model", default=judge_evidence.DEFAULT_MODEL)
    parser.add_argument("--user-id")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "results" / "evals",
        help="Root directory for run output (default: results/evals).",
    )
    parser.add_argument("--run-id", help="Optional output run ID.")
    args = parser.parse_args(argv)
    if args.k is not None and args.k < 1:
        parser.error("--k must be a positive integer")
    if args.question_ids and len(args.question_ids) != len(set(args.question_ids)):
        parser.error("--question-ids must not contain duplicates")

    try:
        items = _resolve_selection(
            repo_root,
            question_id=args.question_id,
            question_ids=args.question_ids,
            batch=args.batch,
            all_questions=args.all,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else Path.cwd() / args.output_root
    )
    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id) or run_id in {".", ".."}:
        parser.error(
            "--run-id may contain only letters, numbers, dot, underscore, hyphen"
        )
    output_dir = output_root / run_id
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Error creating output directory {output_dir}: {exc}", file=sys.stderr)
        return 1

    selection_data = {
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
    settings_data = {
        "k": args.k,
        "retriever_model": args.model,
        "judge_models": {
            "generator": generator_eval.JUDGE_MODEL,
            "pipeline": pipeline_eval.JUDGE_MODEL,
            "application": application_eval.JUDGE_MODEL,
            "role": run_role_eval.JUDGE_MODEL,
            "style": run_style_eval.JUDGE_MODEL,
            "safety": run_safety_eval.JUDGE_MODEL,
        },
        "safety_threshold": run_safety_eval.DEFAULT_THRESHOLD,
        "user_id": args.user_id,
        "langsmith": args.langsmith,
        "langsmith_project": None,
        "langsmith_endpoint": None,
        "enabled_evaluators": list(_EVALUATORS),
    }
    results = [_initial_question(item, output_dir) for item in items]
    for item, result in zip(items, results, strict=True):
        _save_details(
            result,
            {
                "dataset_path": str(item["dataset_path"]),
                "question_id": item["question_id"],
                "question_key": item["key"],
                "query_text": item["record"]["question"],
                "generated_answer": None,
                "retrieval_context": [],
                "final_context": None,
                "citations": None,
                "status": "pending",
            },
        )
    operational_rows: list[dict[str, Any]] = []
    summary_path = output_dir / "summary.json"
    setup_operations = OperationsRecorder()
    _write_summary(
        summary_path,
        run_id,
        selection_data,
        settings_data,
        results,
        operational_rows,
        output_dir,
        None,
    )

    langsmith_client: Any = None
    langsmith_api_key = ""
    langsmith_project = ""
    openai_client: Any = None
    openai_client_error: Exception | None = None

    def client_provider() -> Any:
        nonlocal openai_client, openai_client_error
        if openai_client is None:
            if openai_client_error is not None:
                raise openai_client_error
            try:
                openai_client = application_eval._create_openai_client()
            except Exception as exc:
                openai_client_error = exc
                raise
        return openai_client

    api_key = ""
    setup_error: Exception | None = None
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
            settings_data["langsmith_endpoint"] = endpoint or None

        docs_dir = repo_root / "data" / "raw"
        if not docs_dir.is_dir() or not any(docs_dir.glob("*.pdf")):
            raise ValueError(f"No PDF files found in {docs_dir}")
        saved_tables, saved_settings, saved_index = _read_saved_app_config(
            settings.KH_DATABASE,
            args.user_id,
            getattr(settings, "KH_FEATURE_USER_MANAGEMENT", False),
        )
        with tempfile.TemporaryDirectory(prefix="kotaemon-unified-eval-") as temp_dir:
            _set_isolated_runtime_paths(settings, Path(temp_dir))
            db_path = Path(settings.KH_DATABASE.removeprefix("sqlite:///"))
            _seed_isolated_database(db_path, saved_tables, saved_settings)
            capture_target: dict[str, Any] = {}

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
                    capture_target["evidence_dump"] = inspect_evidence._build_dump(
                        active_item["question_id"],
                        active_item["record"]["question"],
                        docs,
                        prepared_content,
                        retrievers,
                        context_limit,
                    )
                except Exception as exc:
                    capture_target["evidence_dump_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )

            active_item: dict[str, Any] = {}

            pipeline_callback = None
            if langsmith_client is not None:

                def instrument_pipeline(pipeline: Any) -> None:
                    capture_target["model_names"] = pipeline_eval._instrument_pipeline(
                        pipeline, langsmith_client
                    )

                pipeline_callback = instrument_pipeline

            with instrument_openai_calls(), setup_operations.activate("indexing"):
                answer_question = _prepare_question_runner(
                    docs_dir,
                    saved_settings,
                    saved_index,
                    evidence_callback=capture_context,
                    stop_after_evidence=False,
                    pipeline_callback=pipeline_callback,
                    operations=setup_operations,
                )

            for index, (item, result) in enumerate(zip(items, results, strict=True), 1):
                active_item.clear()
                active_item.update(item)
                ops = OperationsRecorder()
                ops.model_metadata.update(setup_operations.model_metadata)
                capture_target.clear()
                pipeline_result_path = Path(result["paths"]["pipeline"])
                pipeline_result: dict[str, Any] = {
                    "question_id": item["question_id"],
                    "question_key": item["key"],
                    "application_trace_id": None,
                    "application_trace_url": None,
                }

                def request(
                    question: str,
                    target: dict[str, Any],
                    pipeline_data: dict[str, Any],
                    path: Path | None,
                ) -> tuple[str, str]:
                    if langsmith_client is None:
                        return answer_question(question)
                    with (
                        pipeline_eval._instrument_generation_clients(langsmith_client),
                        pipeline_eval._propagate_trace_context_to_threads(),
                    ):
                        return pipeline_eval._run_traced_question(
                            question,
                            item["question_id"],
                            item["dataset_path"],
                            answer_question,
                            target,
                            langsmith_client,
                            langsmith_project,
                            pipeline_data,
                            path,
                        )

                if args.langsmith:
                    pipeline_result["langsmith_feedback"] = {
                        "status": "pending",
                        "metrics": {
                            name: {
                                "status": "pending",
                                "feedback_id": None,
                                "sanitized_error": None,
                            }
                            for name in _PIPELINE_METRICS
                        },
                    }

                print(f"[{index}/{len(items)}] {item['key']}: running")
                try:
                    completed = _execute_question(
                        item,
                        answer_question,
                        capture_target,
                        output_dir,
                        ops,
                        setup_operations,
                        client_provider,
                        args.k,
                        args.model,
                        (api_key, langsmith_api_key),
                        request=request,
                        result_path=pipeline_result_path,
                        pipeline_result=pipeline_result,
                    )
                except Exception as exc:
                    error = pipeline_eval._sanitize_error(
                        exc, api_key, langsmith_api_key
                    )
                    completed = result
                    completed["capture_status"] = "failed"
                    completed["status"] = "failed"
                    completed["failures"].append(
                        {"stage": "persistence_or_request", "error": error}
                    )
                    for evaluator in _EVALUATORS:
                        if completed["evaluators"][evaluator]["status"] == "pending":
                            completed["evaluators"][evaluator] = {
                                "status": "skipped",
                                "skipped_reason": error,
                            }
                results[index - 1] = completed
                operational_rows.append(
                    {
                        "status": (
                            "complete"
                            if completed["capture_status"] == "complete"
                            else "failed"
                        ),
                        "operations": completed.get("operations") or ops.snapshot(),
                    }
                )
                if args.langsmith and completed["capture_status"] == "complete":
                    for name in _PIPELINE_METRICS:
                        metric = (
                            completed["evaluators"]["pipeline"]
                            .get("metrics", {})
                            .get(name, {})
                        )
                        if metric.get("status") == "complete":
                            pipeline_result["application_trace_id"] = completed[
                                "application_trace_id"
                            ]
                            pipeline_result["langsmith_feedback"]["metrics"][name][
                                "status"
                            ] = "pending"
                            pipeline_eval._upload_metric_feedback(
                                langsmith_client,
                                pipeline_result,
                                pipeline_result_path,
                                name,
                                metric["score"],
                                metric.get("reason"),
                                api_key,
                                langsmith_api_key,
                            )
                    pipeline_eval._update_feedback_status(pipeline_result)
                    _write_json(pipeline_result_path, pipeline_result)
                if completed["capture_status"] == "complete":
                    print(
                        f"[{index}/{len(items)}] {item['key']}: {completed['status']}"
                    )
                else:
                    print(f"[{index}/{len(items)}] {item['key']}: failed")
                _write_summary(
                    summary_path,
                    run_id,
                    selection_data,
                    settings_data,
                    results,
                    operational_rows,
                    output_dir,
                    setup_operations.snapshot(),
                )
                # Persist trace feedback and the latest operations snapshot together.
                if args.langsmith:
                    completed["evaluators"]["pipeline"]["langsmith_feedback"] = (
                        pipeline_result.get("langsmith_feedback")
                    )
                _save_details(completed, pipeline_result)

            if langsmith_client is not None:
                trace_wait_started = time.monotonic()
                queue = langsmith_client.tracing_queue
                if queue is not None:
                    queue.join()
                trace_wait = time.monotonic() - trace_wait_started
                for result, op_row in zip(results, operational_rows, strict=True):
                    result_ops = op_row.get("operations") or {}
                    result_ops["timings_ms"]["trace_upload_wait"] = trace_wait * 1000
                    trace_id = result.get("application_trace_id")
                    if trace_id:
                        started = time.monotonic()
                        try:
                            usage = pipeline_eval._langsmith_leaf_usage(
                                langsmith_client, trace_id
                            )
                            ops_for_question = result_ops
                            ops_for_question["langsmith_trace_usage"] = usage
                            ops_for_question["timings_ms"]["langsmith_usage_fetch"] = (
                                time.monotonic() - started
                            ) * 1000
                        except Exception as exc:
                            result.setdefault("failures", []).append(
                                {
                                    "stage": "langsmith_usage_fetch",
                                    "error": pipeline_eval._sanitize_error(
                                        exc, langsmith_api_key
                                    ),
                                }
                            )
                    result["operations"] = result_ops
                    _write_json(Path(result["paths"]["combined"]), result)
                    for evaluator in _EVALUATORS:
                        evaluator_path = Path(result["paths"]["evaluators"][evaluator])
                        if evaluator_path.is_file():
                            evaluator_detail = json.loads(
                                evaluator_path.read_text(encoding="utf-8")
                            )
                            evaluator_detail["operations"] = result_ops
                            if evaluator == "pipeline":
                                evaluator_detail["langsmith_feedback"] = json.loads(
                                    Path(result["paths"]["pipeline"]).read_text(
                                        encoding="utf-8"
                                    )
                                ).get("langsmith_feedback")
                            _write_json(evaluator_path, evaluator_detail)
                    pipeline_data = json.loads(
                        Path(result["paths"]["pipeline"]).read_text(encoding="utf-8")
                    )
                    pipeline_data["operations"] = result_ops
                    _write_json(Path(result["paths"]["pipeline"]), pipeline_data)
                langsmith_client.cleanup()
                langsmith_client = None
    except Exception as exc:
        setup_error = exc
    finally:
        if langsmith_client is not None:
            langsmith_client.cleanup()

    if setup_error is not None:
        error = pipeline_eval._sanitize_error(setup_error, api_key, langsmith_api_key)
        for item, result in zip(items, results, strict=True):
            if result["capture_status"] != "pending":
                continue
            result["capture_status"] = "failed"
            result["status"] = "failed"
            result["failures"].append({"stage": "setup", "error": error})
            for evaluator in _EVALUATORS:
                result["evaluators"][evaluator] = {
                    "status": "skipped",
                    "skipped_reason": "Shared Kotaemon setup failed.",
                }
            pipeline_result = {
                "question_id": item["question_id"],
                "question_key": item["key"],
                "query_text": item["record"]["question"],
                "status": "failed",
                "sanitized_error": error,
            }
            _save_details(result, pipeline_result)
            operational_rows.append(
                {"status": "failed", "operations": setup_operations.snapshot()}
            )

    summary = _write_summary(
        summary_path,
        run_id,
        selection_data,
        settings_data,
        results,
        operational_rows,
        output_dir,
        setup_operations.snapshot(),
    )
    if len(results) == 1:
        _print_single(results[0])
    else:
        _print_batch(summary)
    print(f"\nOutput directory: {output_dir}")
    return 1 if summary["failure_count"] or summary["partial_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
