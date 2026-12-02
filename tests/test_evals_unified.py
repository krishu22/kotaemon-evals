import json
from pathlib import Path

from evals import run_unified
from evals.operations import OperationsRecorder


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


def test_question_uses_one_shared_answer_and_continues_after_evaluator_failure(
    tmp_path, monkeypatch
):
    item = {
        "batch": "rlpm",
        "question_id": "RLPM-01",
        "key": "rlpm/RLPM-01",
        "dataset_path": tmp_path / "rlpm.json",
        "record": {"id": "RLPM-01", "question": "Question"},
    }
    captured = {}
    request_count = 0
    answers_seen = []

    def request(question, target, pipeline_result, result_path):
        nonlocal request_count
        request_count += 1
        target.update(
            final_context="exact context",
            retrieved_document_count=1,
            images=[],
            evidence_dump={"question_id": item["question_id"]},
        )
        return "one generated answer", "one citation"

    def scorer(_item, run, *_args):
        answers_seen.append(run["generated_answer"])
        return {"status": "complete", "answer": run["generated_answer"]}

    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(run_unified._SCORERS, evaluator, scorer)

    def fail_generator(*_args):
        answers_seen.append("failed scorer saw the shared answer")
        raise RuntimeError("expected test failure")

    monkeypatch.setitem(run_unified._SCORERS, "generator", fail_generator)
    setup_operations = OperationsRecorder()
    result = run_unified._execute_question(
        item,
        lambda _question: (_ for _ in ()).throw(
            AssertionError("the supplied request wrapper should be used")
        ),
        captured,
        tmp_path / "output",
        OperationsRecorder(),
        setup_operations,
        lambda: None,
        None,
        "gpt-4o-mini",
        (),
        request=request,
    )

    assert request_count == 1
    assert (
        answers_seen.count("one generated answer") == len(run_unified._EVALUATORS) - 1
    ), result["failures"]
    assert "failed scorer saw the shared answer" in answers_seen
    assert result["generated_answer"] == "one generated answer"
    assert result["citations"] == "one citation"
    assert result["evaluators"]["generator"]["status"] == "failed"
    assert result["evaluators"]["pipeline"]["answer"] == "one generated answer"
    assert result["status"] == "partial"
    assert result["failures"] == [
        {
            "stage": "evaluator:generator",
            "error": "RuntimeError: expected test failure",
        }
    ]
    assert Path(result["paths"]["pipeline"]).is_file()
    assert Path(result["paths"]["combined"]).is_file()
    assert all(Path(path).is_file() for path in result["paths"]["evaluators"].values())
    pipeline_result = json.loads(
        Path(result["paths"]["pipeline"]).read_text(encoding="utf-8")
    )
    assert pipeline_result["query_text"] == item["record"]["question"]
    assert pipeline_result["generated_answer"] == "one generated answer"
    discovered, _ = run_unified.generator_eval._discover_pipeline_results(
        Path(result["paths"]["pipeline"]).parent
    )
    assert discovered["RLPM-01"] == [Path(result["paths"]["pipeline"])]


def test_live_capture_failure_skips_all_evaluators(tmp_path, monkeypatch):
    item = {
        "batch": "rlpm",
        "question_id": "RLPM-01",
        "key": "rlpm/RLPM-01",
        "dataset_path": tmp_path / "rlpm.json",
        "record": {"id": "RLPM-01", "question": "Question"},
    }

    def unexpected_scorer(*_args):
        raise AssertionError("scoring must not run without a captured answer")

    for evaluator in run_unified._EVALUATORS:
        monkeypatch.setitem(run_unified._SCORERS, evaluator, unexpected_scorer)

    result = run_unified._execute_question(
        item,
        lambda _question: (_ for _ in ()).throw(RuntimeError("request failed")),
        {},
        tmp_path / "output",
        OperationsRecorder(),
        OperationsRecorder(),
        lambda: None,
        None,
        "gpt-4o-mini",
        (),
    )

    assert result["status"] == "failed"
    assert result["capture_status"] == "failed"
    assert all(
        detail["status"] == "skipped" for detail in result["evaluators"].values()
    )
    assert Path(result["paths"]["pipeline"]).is_file()
