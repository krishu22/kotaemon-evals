import json
from pathlib import Path

from evals import report


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _operations(evaluation_ms=10, calls=None, **timings):
    return {
        "timings_ms": {"evaluation": evaluation_ms, **timings},
        "model_calls": (
            calls
            if calls is not None
            else [
                {
                    "usage": {
                        "input_tokens": 2,
                        "output_tokens": 3,
                        "total_tokens": 5,
                    },
                    "cost": None,
                }
            ]
        ),
    }


def _capture_question(root: Path, batch: str, question_id: str, status: str):
    return {
        "question_key": f"{batch}/{question_id}",
        "batch": batch,
        "question_id": question_id,
        "artifact_path": f"questions/{batch}/{question_id}_result.json",
        "capture_status": status,
        "capture_error": "mock capture error" if status == "failed" else None,
    }


def _score_run(
    root: Path, score_id: str, evaluators, selected_questions, failures, rows
):
    score_dir = root / "scores" / score_id
    _write_json(
        score_dir / "summary.json",
        {
            "capture_run": str(root),
            "score_id": score_id,
            "settings": {"evaluators": evaluators},
            "selection": {"questions": selected_questions},
            "failures": failures,
            "results": rows,
        },
    )
    return score_dir


def test_report_preserves_zero_fills_only_failed_metric_and_includes_all_questions(
    tmp_path,
):
    capture_questions = [
        _capture_question(tmp_path, "aop", "AOP-01", "complete"),
        _capture_question(tmp_path, "rlpm", "RLPM-01", "failed"),
        _capture_question(tmp_path, "target", "TARGET-01", "complete"),
    ]
    _write_json(
        tmp_path / "manifest.json",
        {
            "run_id": "report-fixture",
            "questions": capture_questions,
            "indexing_operations": _operations(
                calls=[
                    {
                        "usage": {
                            "input_tokens": 4,
                            "output_tokens": 1,
                            "total_tokens": 5,
                        },
                        "cost": None,
                    }
                ],
                setup_indexing=123,
            ),
        },
    )
    _write_json(
        tmp_path / "questions/aop/AOP-01_result.json",
        {
            "capture_status": "complete",
            "live_operations": _operations(
                calls=[
                    {
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 6,
                            "total_tokens": 6,
                        },
                        "cost": None,
                    }
                ],
                application_request=250,
                pipeline=240,
                application_ttft=30,
                generator_ttft=10,
                retrieval=90,
            ),
        },
    )
    _write_json(
        tmp_path / "questions/rlpm/RLPM-01_result.json",
        {"capture_status": "failed", "capture_error": "saved capture failure"},
    )
    _write_json(
        tmp_path / "questions/target/TARGET-01_result.json",
        {"capture_status": "complete", "live_operations": _operations()},
    )

    baseline_dir = _score_run(
        tmp_path,
        "baseline",
        ["retriever", "generator"],
        ["aop/AOP-01"],
        [
            {
                "question": "aop/AOP-01",
                "stage": "evaluator:retriever.chunk_precision_at_k",
                "error": "precision judge failed",
            },
            {
                "question": "aop/AOP-01",
                "stage": "evaluator:generator.completeness",
                "error": "completeness judge failed",
            },
        ],
        [{"question_key": "aop/AOP-01"}],
    )
    _write_json(
        baseline_dir / "questions/aop/AOP-01/combined.json",
        {
            "evaluators": {
                "retriever": {
                    "status": "partial",
                    "evaluation": {
                        "claim_recall_at_k": 0.0,
                        "chunk_precision_at_k": None,
                    },
                },
                "generator": {
                    "status": "complete",
                    "reference_support": {"score": 0.0, "status": "complete"},
                    "answer_relevance": {"score": 0.5, "status": "complete"},
                    "completeness": {"score": None, "status": "failed"},
                },
            },
            "scoring_operations": _operations(evaluation_ms=20),
        },
    )

    retry_dir = _score_run(
        tmp_path,
        "retry",
        ["retriever"],
        ["aop/AOP-01"],
        [],
        [{"question_key": "aop/AOP-01"}],
    )
    _write_json(
        retry_dir / "questions/aop/AOP-01/combined.json",
        {
            "evaluators": {
                "retriever": {
                    "status": "complete",
                    "evaluation": {
                        "claim_recall_at_k": 0.9,
                        "chunk_precision_at_k": 0.25,
                    },
                }
            },
            "scoring_operations": _operations(evaluation_ms=7),
        },
    )
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    result = report._load_report_data(tmp_path, "baseline", ["retry"])

    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert [item["question_key"] for item in result["questions"]] == [
        "aop/AOP-01",
        "rlpm/RLPM-01",
        "target/TARGET-01",
    ]
    first = result["questions"][0]
    assert first["evaluators"]["retriever"]["metrics"]["claim_recall_at_k"] == {
        "score": 0.0,
        "status": "available",
        "source": "baseline",
        "recovered": False,
    }
    precision = first["evaluators"]["retriever"]["metrics"]["chunk_precision_at_k"]
    assert precision["score"] == 0.25
    assert precision["source"] == "retry"
    assert precision["recovered"] is True
    assert (
        first["evaluators"]["generator"]["metrics"]["reference_support"]["score"] == 0.0
    )
    assert (
        first["evaluators"]["generator"]["metrics"]["completeness"]["status"]
        == "failed"
    )
    assert result["metrics"]["retriever.claim_recall_at_k"] == {
        "mean": 0.0,
        "valid_score_count": 1,
    }
    assert result["metrics"]["retriever.chunk_precision_at_k"] == {
        "mean": 0.25,
        "valid_score_count": 1,
    }
    assert result["recovered"] == [
        {
            "question_key": "aop/AOP-01",
            "metric": "retriever.chunk_precision_at_k",
            "score_id": "retry",
            "score": 0.25,
        }
    ]
    assert (
        result["questions"][1]["evaluators"]["retriever"]["metrics"][
            "claim_recall_at_k"
        ]["status"]
        == "skipped"
    )
    assert (
        result["questions"][2]["evaluators"]["retriever"]["metrics"][
            "claim_recall_at_k"
        ]["status"]
        == "skipped"
    )
    assert result["failures"] == [
        {
            "question": "aop/AOP-01",
            "stage": "baseline:evaluator:generator.completeness",
            "error": "completeness judge failed",
        },
        {
            "question": "rlpm/RLPM-01",
            "stage": "capture",
            "error": "saved capture failure",
        },
    ]


def test_report_table_keeps_safety_zero_and_missing_states_visible():
    assert (
        report._format_score_cell(
            {"score": 0.0, "status": "available", "passed": True}, "safety"
        )
        == "0.000 (pass)"
    )
    assert report._format_score_cell({"score": None, "status": "failed"}, "role") == (
        "FAILED"
    )
    assert report._format_score_cell({"score": None, "status": "skipped"}, "role") == (
        "SKIPPED"
    )
    assert (
        report._format_score_cell({"score": None, "status": "unavailable"}, "role")
        == "N/A"
    )
