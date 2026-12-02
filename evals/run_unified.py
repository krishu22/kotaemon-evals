#!/usr/bin/env python
"""Shared scoring functions for the Kotaemon evaluation commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from evals.application import run_eval as application_eval
from evals.application import run_role_eval, run_safety_eval, run_style_eval
from evals.generator import run_eval as generator_eval
from evals.pipeline import run_eval as pipeline_eval
from evals.retriever import inspect_evidence, judge_evidence, run_eval as retriever_eval
from evals.operations import OperationsRecorder
from scripts.run_rag_eval import (
    _load_dataset_records,
    _prepare_question_runner,
    _read_saved_app_config,
    _seed_isolated_database,
    _set_isolated_runtime_paths,
    _validate_question_record,
)

__all__ = [
    "_BATCHES",
    "_EVALUATORS",
    "_METRIC_NAMES",
    "_PIPELINE_METRICS",
    "_SAFETY_METRICS",
    "_SCORERS",
    "_STYLE_METRICS",
    "_failure_entries",
    "_load_dataset_records",
    "_metric_score",
    "_prepare_question_runner",
    "_read_saved_app_config",
    "_resolve_selection",
    "_safe_stem",
    "_sanitize_detail_errors",
    "_seed_isolated_database",
    "_set_isolated_runtime_paths",
    "_validate_question_record",
    "_write_json",
    "application_eval",
    "generator_eval",
    "inspect_evidence",
    "judge_evidence",
    "pipeline_eval",
    "retriever_eval",
    "run_role_eval",
    "run_safety_eval",
    "run_style_eval",
]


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
        "image_count": captured.get("image_count", len(captured.get("images") or [])),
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


def main(argv: list[str] | None = None) -> int:
    from evals._unified_stages import unified_main

    return unified_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
