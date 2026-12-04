from kotaemon.indices.qa.citation_qa import (
    EVIDENCE_CHECK_INSTRUCTION,
    AnswerWithContextPipeline,
)
from kotaemon.indices.qa.format_context import EVIDENCE_MODE_TEXT


def test_qa_prompt_checks_and_corrects_false_premises_even_with_custom_template():
    pipeline = AnswerWithContextPipeline(
        qa_template="Context:\n{context}\nQuestion: {question}\nLanguage: {lang}"
    )
    prompt, context = pipeline.get_prompt(
        "Why is this premise true?", "Evidence", EVIDENCE_MODE_TEXT
    )

    assert EVIDENCE_CHECK_INSTRUCTION in prompt
    assert "check each premise against explicit evidence" in prompt
    assert "Do not transfer facts from a similar paper" in prompt
    assert "Distinguish quantities that sound related" in prompt
    assert "state that limitation and do not estimate it" in prompt
    assert "stop after explaining the gap" in prompt
    assert "entire corpus lacks information only when the context establishes" in prompt
    assert (
        "Context:\nEvidence\nQuestion: Why is this premise true?\nLanguage: English"
        in prompt
    )
    assert context == "Evidence"


def test_prompt_recommends_evidence_bounded_answering_without_case_specific_facts():
    normalized = EVIDENCE_CHECK_INSTRUCTION.casefold()

    assert "answer each part only to the extent the context supports it" in normalized
    assert "do not estimate it" in normalized
    assert all(case_id not in normalized for case_id in ("rlpm-30", "target-05", "aop-15"))
