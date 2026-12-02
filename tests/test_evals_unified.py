import json
from io import StringIO
from pathlib import Path
import shutil

from evals import run_unified
from evals import _unified_stages as stages
from rich.console import Console


def _write_datasets(root: Path) -> None:
    golden = root / "data" / "golden"
    golden.mkdir(parents=True)
    for batch in ("aop", "rlpm", "shiro", "target"):
        entries = [
            {"id": "SHARED", "question": f"Question in {batch}"},
            {"id": f"{batch.upper()}-02", "question": f"Other in {batch}"},
        ]
        (golden / f"{batch}.json").write_text(json.dumps(entries), encoding="utf-8")


def test_unified_selection_supports_single_ids_batch_and_all(tmp_path):
    _write_datasets(tmp_path)

    single = run_unified._resolve_selection(
        tmp_path,
        question_id="rlpm:SHARED",
        question_ids=None,
        batch=None,
        all_questions=False,
    )
    selected_ids = run_unified._resolve_selection(
        tmp_path,
        question_id=None,
        question_ids=["aop:SHARED", "target:TARGET-02"],
        batch=None,
        all_questions=False,
    )
    batch = run_unified._resolve_selection(
        tmp_path,
        question_id=None,
        question_ids=None,
        batch="shiro",
        all_questions=False,
    )
    all_questions = run_unified._resolve_selection(
        tmp_path,
        question_id=None,
        question_ids=None,
        batch=None,
        all_questions=True,
    )

    assert [item["key"] for item in single] == ["rlpm/SHARED"]
    assert [item["key"] for item in selected_ids] == [
        "aop/SHARED",
        "target/TARGET-02",
    ]
    assert [item["batch"] for item in batch] == ["shiro", "shiro"]
    assert len(all_questions) == 8
    assert all_questions[0]["key"] == "aop/SHARED"
    assert all_questions[-1]["key"] == "target/TARGET-02"


def test_unified_selection_requires_qualification_for_duplicate_ids(tmp_path):
    _write_datasets(tmp_path)

    try:
        run_unified._resolve_selection(
            tmp_path,
            question_id="SHARED",
            question_ids=None,
            batch=None,
            all_questions=False,
        )
    except ValueError as exc:
        assert "qualify it as batch:question-id" in str(exc)
    else:
        raise AssertionError("an ambiguous question ID should fail")


def _render_score_tables(results, evaluators):
    output = StringIO()
    console = Console(file=output, width=120, no_color=True, force_terminal=False)
    stages._print_score_tables(results, tuple(evaluators), console)
    return output.getvalue()


def test_score_tables_render_one_question_with_metric_columns():
    output = _render_score_tables(
        [
            {
                "question_key": "rlpm/RLPM-01",
                "evaluators": {
                    "generator": {
                        "status": "complete",
                        "reference_support": {"score": 0.182},
                        "answer_relevance": {"score": None},
                        "completeness": {"score": 0.5},
                    }
                },
            }
        ],
        ["generator"],
    )

    assert "Generator" in output
    assert "Question ID" in output
    assert "Reference Support" in output
    assert "rlpm/RLPM-01" in output
    assert "complete" in output
    assert "0.182" in output
    assert "N/A" in output
    assert "0.500" in output


def test_score_tables_restrict_evaluators_and_preserve_batch_selection_order():
    output = _render_score_tables(
        [
            {
                "question_key": "aop/AOP-01",
                "evaluators": {
                    "retriever": {
                        "status": "complete",
                        "evaluation": {
                            "claim_recall_at_k": 0.0,
                            "chunk_precision_at_k": 0.5,
                        },
                    }
                },
            },
            {
                "question_key": "rlpm/RLPM-01",
                "evaluators": {
                    "retriever": {
                        "status": "failed",
                        "evaluation": {
                            "claim_recall_at_k": None,
                            "chunk_precision_at_k": None,
                        },
                    }
                },
            },
        ],
        ["retriever"],
    )

    assert "Retriever" in output
    assert "Generator" not in output
    assert output.index("aop/AOP-01") < output.index("rlpm/RLPM-01")
    assert "0.000" in output
    assert "failed" in output
    assert "Claim Recall" in output
    assert "Chunk Precision" in output


def test_score_tables_show_partial_metric_zero_and_safety_pass_fail():
    partial_output = _render_score_tables(
        [
            {
                "question_key": "rlpm/RLPM-02",
                "evaluators": {
                    "generator": {
                        "status": "partial",
                        "reference_support": {"score": 0.0},
                        "answer_relevance": {"score": None},
                        "completeness": {"score": 0.5},
                    }
                },
            }
        ],
        ["generator"],
    )
    safety_output = _render_score_tables(
        [
            {
                "question_key": "rlpm/RLPM-02",
                "evaluators": {
                    "safety": {
                        "status": "partial",
                        "metrics": {
                            "toxicity": {"score": 0.0, "passed": True},
                            "bias": {"score": 0.75, "passed": False},
                        },
                    }
                },
            }
        ],
        ["safety"],
    )

    assert "partial" in partial_output
    assert "0.000" in partial_output
    assert "N/A" in partial_output
    assert "0.500" in partial_output
    assert "0.000 (pass)" in safety_output
    assert "0.750 (fail)" in safety_output


def _capture_args(output_root: Path, run_id: str = "capture-test"):
    from argparse import Namespace

    return Namespace(
        question_id=None,
        question_ids=["rlpm:SHARED", "aop:AOP-02", "rlpm:RLPM-02"],
        batch=None,
        all=False,
        run_id=run_id,
        langsmith=False,
        user_id=None,
        output_root=output_root,
    )


def test_capture_indexes_once_requests_once_per_question_and_never_scores(
    tmp_path, monkeypatch
):
    _write_datasets(tmp_path)
    docs_dir = tmp_path / "data" / "raw"
    docs_dir.mkdir()
    (docs_dir / "paper.pdf").write_bytes(b"mock pdf")
    setup_calls = 0
    request_calls = []

    monkeypatch.setattr(
        run_unified,
        "_read_saved_app_config",
        lambda *_args: ({}, {"openai_api_key": "do-not-save"}, None),
    )
    monkeypatch.setattr(run_unified, "_set_isolated_runtime_paths", lambda *_args: None)
    monkeypatch.setattr(run_unified, "_seed_isolated_database", lambda *_args: None)

    def prepare(
        _docs_dir,
        _saved_settings,
        _saved_index,
        evidence_callback=None,
        **_kwargs,
    ):
        nonlocal setup_calls
        setup_calls += 1

        def answer(question):
            request_calls.append(question)
            if question == "Other in aop":
                raise RuntimeError("expected capture failure")
            evidence_callback([], ("text", f"context:{question}", []), [], 128)
            return f"answer:{question} \n", f"citation:{question}"

        return answer

    monkeypatch.setattr(run_unified, "_prepare_question_runner", prepare)
    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(
            run_unified._SCORERS,
            evaluator,
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("capture must not invoke a scorer")
            ),
        )

    code, run_dir = stages._run_capture(
        _capture_args(tmp_path / "results" / "evals"),
        repo_root=tmp_path,
    )

    assert code == 1
    assert setup_calls == 1
    assert request_calls == ["Question in rlpm", "Other in aop", "Other in rlpm"]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete_count"] == 2
    assert manifest["failed_count"] == 1
    assert (
        manifest["settings"]["live_settings"]["saved_app_settings"]["openai_api_key"]
        == "[REDACTED]"
    )
    results_dir = run_dir / "questions" / "rlpm"
    generator_results, _ = run_unified.generator_eval._discover_pipeline_results(
        results_dir
    )
    application_results, _ = run_unified.application_eval._discover_pipeline_results(
        results_dir
    )
    assert "SHARED" in generator_results
    assert "SHARED" in application_results
    for question in manifest["questions"]:
        artifact = json.loads(
            (run_dir / question["artifact_path"]).read_text(encoding="utf-8")
        )
        assert artifact["golden_record"]["question"] == artifact["query_text"]
        if question["capture_status"] == "complete":
            assert artifact["generated_answer"] == (
                f"answer:{artifact['query_text']} \n"
            )
            assert artifact["citations"] == f"citation:{artifact['query_text']}"
            assert artifact["evidence_dump"]["ranked_chunks"] == []
        else:
            assert artifact["capture_error"] == "RuntimeError: expected capture failure"


def _write_capture_run(root: Path) -> tuple[Path, Path]:
    run_dir = root / "capture-only"
    question_path = run_dir / "questions" / "rlpm" / "RLPM-01_result.json"
    question_path.parent.mkdir(parents=True)
    capture = {
        "batch": "rlpm",
        "question_id": "RLPM-01",
        "question_key": "rlpm/RLPM-01",
        "dataset_path": str(root / "missing-golden-file.json"),
        "query_text": "Saved question",
        "golden_record": {
            "id": "RLPM-01",
            "question": "Saved question",
            "golden_answer": "Saved reference",
            "retrieval_claims": [],
        },
        "generated_answer": "Saved answer",
        "final_context": "Saved context",
        "retrieval_context": ["Saved context"],
        "citations": "Saved citations",
        "evidence_dump": {
            "question_id": "RLPM-01",
            "question": "Saved question",
            "retrieval_limits": {},
            "ranked_chunks": [],
            "final_context": {"text": "Saved context"},
        },
        "ranked_evidence_chunks": [],
        "retrieved_document_count": 0,
        "context_block_count": 1,
        "image_count": 0,
        "capture_status": "complete",
        "status": "complete",
        "live_operations": {"requests": {"status": "complete"}},
    }
    question_path.write_text(json.dumps(capture), encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "capture-only",
                "questions": [
                    {
                        "question_key": "rlpm/RLPM-01",
                        "batch": "rlpm",
                        "question_id": "RLPM-01",
                        "question": "Saved question",
                        "capture_status": "complete",
                        "artifact_path": question_path.relative_to(run_dir).as_posix(),
                        "capture_error": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return run_dir, question_path


def _score_args(capture_run: Path, score_id: str, evaluators: list[str]):
    from argparse import Namespace

    return Namespace(
        capture_run=str(capture_run),
        question_id=None,
        question_ids=None,
        batch=None,
        evaluators=evaluators,
        k=2,
        model="gpt-4o-mini",
        score_id=score_id,
        langsmith_feedback=False,
    )


def test_score_uses_only_saved_capture_and_can_rerun_one_evaluator(
    tmp_path, monkeypatch
):
    run_dir, capture_path = _write_capture_run(tmp_path)
    original_capture = capture_path.read_bytes()
    copied_run = tmp_path / "copied-capture"
    shutil.copytree(run_dir, copied_run)
    calls = []

    def scorer(item, captured, *_args):
        calls.append((item["record"]["question"], captured["generated_answer"]))
        return {"status": "complete", "score": 1.0}

    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(
            run_unified._SCORERS,
            evaluator,
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("only the selected evaluator may run")
            ),
        )
    monkeypatch.setitem(run_unified._SCORERS, "role", scorer)
    monkeypatch.setattr(
        run_unified,
        "_prepare_question_runner",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("scoring must not initialize Kotaemon")
        ),
    )

    args = _score_args(copied_run, "role-rerun", ["role"])
    args.question_id = "rlpm:RLPM-01"
    code, score_dir = stages._run_score(args)

    assert code == 0
    assert calls == [("Saved question", "Saved answer")]
    assert capture_path.read_bytes() == original_capture
    assert (
        score_dir / "questions" / "rlpm" / "RLPM-01" / "evaluators" / "role.json"
    ).is_file()
    combined = json.loads(
        (score_dir / "questions" / "rlpm" / "RLPM-01" / "combined.json").read_text(
            encoding="utf-8"
        )
    )
    assert combined["live_operations"]["requests"]["status"] == "complete"
    assert "scoring_operations" in combined
    assert "operations" not in combined
    summary = json.loads((score_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["success_count"] == 1
    assert summary["settings"]["evaluators"] == ["role"]


def test_all_scorers_receive_the_saved_answer(tmp_path, monkeypatch):
    run_dir, _ = _write_capture_run(tmp_path)
    answers = []

    def scorer(_item, captured, *_args):
        answers.append(captured["generated_answer"])
        return {"status": "complete"}

    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(run_unified._SCORERS, evaluator, scorer)

    code, _ = stages._run_score(
        _score_args(run_dir, "all-scorers", list(run_unified._EVALUATORS))
    )

    assert code == 0
    assert answers == ["Saved answer"] * len(run_unified._EVALUATORS)


def test_score_failure_preserves_successful_evaluator_output(tmp_path, monkeypatch):
    run_dir, _ = _write_capture_run(tmp_path)

    def retriever(_item, *_args):
        return {
            "status": "complete",
            "evaluation": {
                "claim_recall_at_k": 0.75,
                "chunk_precision_at_k": 0.5,
            },
        }

    def fail_generator(*_args):
        raise RuntimeError("expected scoring failure")

    monkeypatch.setitem(run_unified._SCORERS, "retriever", retriever)
    monkeypatch.setitem(run_unified._SCORERS, "generator", fail_generator)

    code, score_dir = stages._run_score(
        _score_args(run_dir, "partial-score", ["retriever", "generator"])
    )

    assert code == 1
    retriever_result = json.loads(
        (
            score_dir
            / "questions"
            / "rlpm"
            / "RLPM-01"
            / "evaluators"
            / "retriever.json"
        ).read_text(encoding="utf-8")
    )
    generator_result = json.loads(
        (
            score_dir
            / "questions"
            / "rlpm"
            / "RLPM-01"
            / "evaluators"
            / "generator.json"
        ).read_text(encoding="utf-8")
    )
    summary = json.loads((score_dir / "summary.json").read_text(encoding="utf-8"))
    assert retriever_result["status"] == "complete"
    assert generator_result["status"] == "failed"
    assert summary["partial_count"] == 1
    assert summary["metrics"]["retriever.claim_recall_at_k"] == {
        "mean": 0.75,
        "valid_score_count": 1,
    }


def test_score_marks_failed_capture_as_skipped(tmp_path, monkeypatch):
    run_dir, capture_path = _write_capture_run(tmp_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture.update(capture_status="failed", capture_error="request failed")
    capture_path.write_text(json.dumps(capture), encoding="utf-8")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["questions"][0].update(
        capture_status="failed", capture_error="request failed"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def unexpected_scorer(*_args):
        raise AssertionError("failed captures must not be scored")

    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(run_unified._SCORERS, evaluator, unexpected_scorer)

    code, score_dir = stages._run_score(
        _score_args(run_dir, "failed-capture", ["retriever", "role"])
    )

    assert code == 0
    summary = json.loads((score_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["skipped_count"] == 1
    assert summary["failure_count"] == 0
    assert len(summary["skipped_stages"]) == 2


def test_unified_command_wraps_capture_then_score(tmp_path, monkeypatch):
    calls = []

    def capture(args):
        calls.append(("capture", args))
        return 0, tmp_path

    def score(args):
        calls.append(("score", args))
        return 0, tmp_path / "scores" / "score-1"

    monkeypatch.setattr(stages, "_run_capture", capture)
    monkeypatch.setattr(stages, "_run_score", score)

    code = run_unified.main(
        [
            "--question-id",
            "rlpm:RLPM-01",
            "--run-id",
            "capture-1",
            "--score-id",
            "score-1",
            "--langsmith",
        ]
    )

    assert code == 0
    assert [name for name, _ in calls] == ["capture", "score"]
    assert calls[0][1].run_id == "capture-1"
    assert calls[1][1].capture_run == str(tmp_path)
    assert calls[1][1].langsmith_feedback is True
