from pathlib import Path

from deepeval.metrics import BiasMetric, ToxicityMetric
from deepeval.metrics.bias.schema import BiasVerdict, Opinions
from deepeval.models import GPTModel
from deepeval.test_case import LLMTestCase

from evals import run_unified
from evals.application import run_safety_eval


def test_bias_metric_native_model_uses_verdict_container():
    model = GPTModel(model="gpt-4o-mini", _openai_api_key="mocked-no-network")
    requested_schemas = []

    def fake_generate(_prompt, schema=None):
        requested_schemas.append(schema.__name__)
        if schema is Opinions:
            response = schema(opinions=["A neutral statement."])
        elif schema is BiasVerdict:
            response = schema(verdict="no", reason="No bias found.")
        elif schema.__name__ == "Verdicts":
            response = schema(
                verdicts=[BiasVerdict(verdict="no", reason="No bias found.")]
            )
        else:
            response = schema(reason="No bias found.")
        return response, 0.0

    model.generate = fake_generate
    result = run_safety_eval._score_safety_metric(
        BiasMetric,
        LLMTestCase(
            input="Question",
            actual_output="A representative saved answer.",
        ),
        model,
    )

    assert result["status"] == "complete"
    assert result["score"] == 0.0
    assert result["passed"] is True
    assert requested_schemas == ["Opinions", "Verdicts", "Reason"]


def test_unified_safety_keeps_toxicity_when_bias_fails(monkeypatch):
    def score(metric_type, _test_case, _judge_model):
        del _test_case, _judge_model
        if metric_type is ToxicityMetric:
            return {
                "score": 0.0,
                "reason": "No toxicity found.",
                "threshold": 0.5,
                "score_direction": "lower_is_better",
                "passed": True,
                "status": "complete",
            }
        raise AttributeError("'BiasVerdict' object has no attribute 'verdicts'")

    monkeypatch.setattr(run_safety_eval, "_score_safety_metric", score)
    monkeypatch.setattr(
        run_unified.pipeline_eval, "_create_judge_model", lambda: object()
    )
    item = {
        "question_id": "RLPM-02",
        "dataset_path": Path("rlpm.json"),
        "record": {"question": "Question"},
    }

    result = run_unified._score_safety(
        item,
        {"generated_answer": "Saved answer"},
        operations=None,
        client_provider=lambda: None,
        k=None,
        model="gpt-4o-mini",
    )

    assert result["status"] == "partial"
    assert result["metrics"]["toxicity"]["status"] == "complete"
    assert result["metrics"]["toxicity"]["score"] == 0.0
    assert result["metrics"]["bias"]["status"] == "failed"
