import json
from types import SimpleNamespace

import pytest

from evals.retriever.judge_evidence import (
    ClaimVerdict,
    JudgeOutput,
    _judge_question,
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
