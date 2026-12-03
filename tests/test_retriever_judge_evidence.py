import json
from types import SimpleNamespace

import pytest

from evals.retriever.judge_evidence import (
    ClaimVerdict,
    JudgeOutput,
    _judge_question,
    _score,
)


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _judge_response(verdicts):
    message = SimpleNamespace(
        refusal=None,
        parsed=JudgeOutput(verdicts=verdicts),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _client_with_responses(*responses):
    completions = _FakeCompletions(responses)
    client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(completions=completions),
        )
    )
    return client, completions.calls


def _request_payload(call):
    return json.loads(call["messages"][1]["content"])


def test_judge_retries_rank_outside_supplied_evidence():
    claims = [{"id": "RLPM-01-C01", "claim": "Claim under review"}]
    evidence = [{"rank": rank, "text": f"Evidence {rank}"} for rank in range(1, 5)]
    client, calls = _client_with_responses(
        _judge_response(
            [ClaimVerdict(claim_id="RLPM-01-C01", verdict="supported", ranks=[6])]
        ),
        _judge_response(
            [ClaimVerdict(claim_id="RLPM-01-C01", verdict="supported", ranks=[2])]
        ),
    )

    result = _judge_question(
        client, "judge-model", "Question", claims, evidence, "RLPM-01"
    )

    assert result == [{"claim_id": "RLPM-01-C01", "verdict": "supported", "ranks": [2]}]
    assert len(calls) == 2
    first, retry = map(_request_payload, calls)
    assert first["allowed_claim_ids"] == ["RLPM-01-C01"]
    assert first["allowed_evidence_ranks"] == [1, 2, 3, 4]
    assert retry["question"] == first["question"]
    assert retry["verdicts"] == first["verdicts"]
    assert retry["evidence"] == first["evidence"]
    assert retry["allowed_claim_ids"] == first["allowed_claim_ids"]
    assert retry["allowed_evidence_ranks"] == first["allowed_evidence_ranks"]
    assert "rank 6, which was not supplied" in retry["validation_error"]


def test_judge_retries_extra_claim_verdict():
    claims = [
        {"id": f"RLPM-02-C{index:02}", "claim": f"Claim {index}"}
        for index in range(1, 6)
    ]
    evidence = [{"rank": rank, "text": f"Evidence {rank}"} for rank in range(1, 7)]
    valid_verdicts = [
        ClaimVerdict(claim_id=claim["id"], verdict="unsupported", ranks=[])
        for claim in claims
    ]
    client, calls = _client_with_responses(
        _judge_response(
            [
                *valid_verdicts,
                ClaimVerdict(claim_id="RLPM-02-C06", verdict="unsupported", ranks=[]),
            ]
        ),
        _judge_response(valid_verdicts),
    )

    result = _judge_question(
        client, "judge-model", "Question", claims, evidence, "RLPM-02"
    )

    assert [verdict["claim_id"] for verdict in result] == [
        claim["id"] for claim in claims
    ]
    assert len(calls) == 2
    first, retry = map(_request_payload, calls)
    assert first["allowed_claim_ids"] == [claim["id"] for claim in claims]
    assert first["allowed_evidence_ranks"] == [1, 2, 3, 4, 5, 6]
    assert "extra=['RLPM-02-C06']" in retry["validation_error"]
    assert retry["verdicts"] == first["verdicts"]
    assert retry["evidence"] == first["evidence"]


def test_judge_preserves_actionable_error_when_retry_is_invalid():
    claims = [{"id": "RLPM-01-C01", "claim": "Claim under review"}]
    evidence = [{"rank": 1, "text": "Evidence"}]
    client, calls = _client_with_responses(
        _judge_response(
            [ClaimVerdict(claim_id="RLPM-01-C01", verdict="supported", ranks=[6])]
        ),
        _judge_response(
            [ClaimVerdict(claim_id="unexpected", verdict="unsupported", ranks=[])]
        ),
    )

    with pytest.raises(
        ValueError, match=r"missing=\['RLPM-01-C01'\], extra=\['unexpected'\]"
    ):
        _judge_question(client, "judge-model", "Question", claims, evidence, "RLPM-01")

    assert len(calls) == 2


def test_duplicate_batch_verdicts_fall_back_to_valid_per_claim_responses(caplog):
    claims = [
        {"id": "AOP-07-C01", "claim": "First claim"},
        {"id": "AOP-07-C02", "claim": "Second claim"},
    ]
    evidence = [
        {"rank": 1, "text": "First evidence"},
        {"rank": 3, "text": "Second evidence"},
    ]
    duplicate = [
        ClaimVerdict(claim_id="AOP-07-C01", verdict="supported", ranks=[1]),
        ClaimVerdict(claim_id="AOP-07-C01", verdict="partial", ranks=[3]),
    ]
    client, calls = _client_with_responses(
        _judge_response(duplicate),
        _judge_response(duplicate),
        _judge_response(
            [ClaimVerdict(claim_id="AOP-07-C01", verdict="supported", ranks=[1])]
        ),
        _judge_response(
            [ClaimVerdict(claim_id="AOP-07-C02", verdict="partial", ranks=[3])]
        ),
    )

    result = _judge_question(
        client, "judge-model", "Question", claims, evidence, "AOP-07"
    )

    assert result == [
        {"claim_id": "AOP-07-C01", "verdict": "supported", "ranks": [1]},
        {"claim_id": "AOP-07-C02", "verdict": "partial", "ranks": [3]},
    ]
    assert _score(claims, result, k=None, evaluated_chunk_count=2) == {
        "claim_recall_at_k": 0.5,
        "fully_supported_claim_count": 1,
        "partial_claim_count": 1,
        "claim_count": 2,
        "chunk_precision_at_k": 1.0,
        "precision_denominator": 2,
        "useful_ranks": [1, 3],
    }
    assert len(calls) == 4
    batch_request, repair_request = map(_request_payload, calls[:2])
    assert batch_request["verdicts"] == repair_request["verdicts"]
    assert batch_request["evidence"] == repair_request["evidence"]
    assert "duplicate claim verdicts" in repair_request["validation_error"]
    for call, claim in zip(calls[2:], claims, strict=True):
        payload = _request_payload(call)
        assert call["model"] == "judge-model"
        assert payload["question"] == "Question"
        assert payload["verdicts"] == [
            {"claim_id": claim["id"], "claim": claim["claim"]}
        ]
        assert payload["allowed_claim_ids"] == [claim["id"]]
        assert payload["evidence"] == evidence
        assert payload["allowed_evidence_ranks"] == [1, 3]
        assert call["temperature"] == 0
    assert "falling back to one claim per judge request" in caplog.text


def test_invalid_per_claim_verdict_names_failing_claim_id():
    claims = [
        {"id": "AOP-07-C01", "claim": "First claim"},
        {"id": "AOP-07-C02", "claim": "Second claim"},
    ]
    evidence = [{"rank": 1, "text": "Evidence"}]
    duplicate = [
        ClaimVerdict(claim_id="AOP-07-C01", verdict="supported", ranks=[1]),
        ClaimVerdict(claim_id="AOP-07-C01", verdict="partial", ranks=[1]),
    ]
    client, calls = _client_with_responses(
        _judge_response(duplicate),
        _judge_response(duplicate),
        _judge_response(
            [ClaimVerdict(claim_id="AOP-07-C01", verdict="supported", ranks=[1])]
        ),
        _judge_response(
            [ClaimVerdict(claim_id="AOP-07-C02", verdict="supported", ranks=[2])]
        ),
    )

    with pytest.raises(ValueError, match=r"per-claim judge failed for AOP-07-C02"):
        _judge_question(client, "judge-model", "Question", claims, evidence, "AOP-07")

    assert len(calls) == 4
