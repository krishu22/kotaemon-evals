import json
from pathlib import Path

import pytest

from evals._unified_stages import _read_fixed_requirements
from evals.application import run_eval as application_eval
from evals.generator import run_eval as generator_eval


FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "case_study_completeness_requirements.json"
)


def test_completeness_rubric_accepts_unambiguous_equivalent_notation():
    prompt = " ".join(application_eval.COMPLETENESS_SYSTEM_PROMPT.casefold().split())

    assert "judge requirements by meaning, not literal wording or notation" in prompt
    assert "preserve the required quantities" in prompt
    assert "require particular symbols only when the question" in prompt
    assert "canonical symbol omission alone must never lower its verdict" in prompt
    assert "quantity paired with its direction" in prompt
    assert "separate formula requirement" in prompt
    assert "compare each term's function, variables, sign" in prompt
    assert "exact evidence_quote copied from the generated answer" in prompt


def test_completeness_rubric_requires_mathematical_formula_equivalence():
    prompt = " ".join(application_eval.COMPLETENESS_SYSTEM_PROMPT.casefold().split())

    assert "accept only mathematically equivalent formulations" in prompt
    assert "compare its definition with the golden answer" in prompt
    assert (
        "a materially different definition must be partial or unmet"
        in prompt
    )
    assert "exact formulas" in prompt


def test_completeness_rubric_does_not_penalize_untriggered_conditions():
    prompt = " ".join(application_eval.COMPLETENESS_SYSTEM_PROMPT.casefold().split())

    assert "evaluate conditional requirements conditionally" in prompt
    assert "treat that requirement as met" in prompt
    assert "is met when no general answer is provided" in prompt


def test_completeness_rubric_checks_essential_constraints_against_all_claims():
    prompt = " ".join(application_eval.COMPLETENESS_SYSTEM_PROMPT.casefold().split())

    assert (
        "preserve essential attribution, prohibition, and exclusion constraints"
        in prompt
    )
    assert "evaluate them against all claims in the answer" in prompt
    assert "a contradictory claim makes the constraint unmet" in prompt
    assert "a value from another paper is wrong even when the answer does not name" in prompt


def test_compound_requirement_cannot_be_met_when_a_material_part_is_missing():
    requirement = {
        "requirement_id": "3",
        "requirement": "Table 4 includes the exception and overall comparison.",
    }
    output = application_eval.CompletenessOutput(
        requirements=[
            application_eval.CompletenessRequirement(
                **requirement,
                verdict="met",
                reason="One requested comparison is absent.",
                material_parts=[
                    application_eval.CompletenessPart(
                        description="Reports the 10×10/30% comparison.",
                        verdict="met",
                        reason="Present.",
                        evidence_quote="10×10/30% comparison",
                    ),
                    application_eval.CompletenessPart(
                        description="Reports the 13.4 versus 14.5 overall comparison.",
                        verdict="unmet",
                        reason="Absent.",
                        evidence_quote="",
                    ),
                ],
            )
        ]
    )

    [validated] = application_eval._validate_requirements(
        "TARGET-05",
        output,
        fixed_requirements=[requirement],
        generated_answer="10×10/30% comparison",
    )

    assert validated["verdict"] == "partial"
    assert len(validated["material_parts"]) == 2


def test_stated_item_count_requires_each_item_to_be_assessed():
    requirement = {
        "requirement_id": "constraints",
        "requirement": "Gives the three placement constraints.",
    }
    output = application_eval.CompletenessOutput(
        requirements=[
            application_eval.CompletenessRequirement(
                **requirement,
                verdict="met",
                reason="The answer mentions two constraints.",
                material_parts=[
                    application_eval.CompletenessPart(
                        description="Overlap constraint.",
                        verdict="met",
                        reason="Present.",
                        evidence_quote="overlap constraint",
                    ),
                    application_eval.CompletenessPart(
                        description="Dependency constraint.",
                        verdict="met",
                        reason="Present.",
                        evidence_quote="dependency constraint",
                    ),
                ],
            )
        ]
    )

    [validated] = application_eval._validate_requirements(
        "RLPM-08",
        output,
        fixed_requirements=[requirement],
        generated_answer="overlap constraint; dependency constraint",
    )

    assert validated["verdict"] == "partial"
    assert len(validated["material_parts"]) == 3
    assert validated["material_parts"][-1]["verdict"] == "unmet"


def test_unverifiable_judge_excerpt_cannot_earn_credit():
    output = application_eval.CompletenessOutput(
        requirements=[
            application_eval.CompletenessRequirement(
                requirement_id="term",
                requirement="Gives the term equation.",
                verdict="met",
                reason="The equation is stated.",
                material_parts=[
                    application_eval.CompletenessPart(
                        description="Equation is present.",
                        verdict="met",
                        reason="It is stated in the response.",
                        evidence_quote="F1 = x + y",
                    )
                ],
            )
        ]
    )

    [validated] = application_eval._validate_requirements(
        "RLPM-08",
        output,
        fixed_requirements=[
            {"requirement_id": "term", "requirement": "Gives the term equation."}
        ],
        generated_answer="F1 = H / (x² + y² + 1)",
    )

    assert validated["verdict"] == "unmet"
    assert validated["material_parts"][0]["verdict"] == "unmet"


def test_equivalent_formula_notation_matches_but_wrong_structure_does_not():
    cases = (
        (
            "F₁ = H/(x² + y² + 1)",
            "F_1 = T/(i^2 + j^2 + 1)",
            "F_1 = (G^2 + \\tilde{G}^2 + 1)",
            "1",
        ),
        (
            "F₂ = μ₁ − 2𝓑/μ₂",
            "F_2 = a - (2*b)/c",
            "F_2 = (a - 2*b)/c",
            "2",
        ),
    )
    for reference, equivalent, incorrect, term_number in cases:
        expected = application_eval._formula_signature(
            application_eval._named_formula(reference, term_number)
        )
        equivalent_signature = application_eval._formula_signature(
            application_eval._named_formula(equivalent, term_number)
        )
        incorrect_signature = application_eval._formula_signature(
            application_eval._named_formula(incorrect, term_number)
        )

        assert expected is not None
        assert equivalent_signature == expected
        assert incorrect_signature != expected


def test_fixed_requirements_restore_id_text_and_order():
    requirement = {
        "requirement_id": "objective-list",
        "requirement": "Gives the three objectives (min T_p, min 𝓑, max ρ).",
    }
    output = application_eval.CompletenessOutput(
        requirements=[
            application_eval.CompletenessRequirement(
                requirement_id="objective-list",
                requirement="Lists the objectives with their symbols.",
                verdict="met",
                reason="All are present.",
                material_parts=[
                    application_eval.CompletenessPart(
                        description="Minimize time.",
                        verdict="met",
                        reason="Present.",
                        evidence_quote="Minimize time",
                    )
                ],
            )
        ]
    )

    [validated] = application_eval._validate_requirements(
        "RLPM-08", output, fixed_requirements=[requirement]
    )

    assert validated["requirement_id"] == requirement["requirement_id"]
    assert validated["requirement"] == requirement["requirement"]


def test_fixed_requirements_fail_when_judge_drops_an_item():
    output = application_eval.CompletenessOutput(
        requirements=[
            application_eval.CompletenessRequirement(
                requirement_id="one",
                requirement="First.",
                verdict="met",
                reason="Present.",
                material_parts=[
                    application_eval.CompletenessPart(
                        description="First.",
                        verdict="met",
                        reason="Present.",
                        evidence_quote="First.",
                    )
                ],
            )
        ]
    )

    with pytest.raises(ValueError, match="changed the fixed requirement list"):
        application_eval._validate_requirements(
            "RLPM-08",
            output,
            fixed_requirements=[
                {"requirement_id": "one", "requirement": "First."},
                {"requirement_id": "two", "requirement": "Second."},
            ],
        )


def test_fixed_requirement_fixture_keeps_targeted_case_lists_stable():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    loaded = _read_fixed_requirements(
        FIXTURE_PATH,
        {"RLPM-08", "SHIRO-03", "TARGET-05", "AOP-15", "AOP-14", "TARGET-02"},
    )

    assert loaded == fixture
    assert len(loaded["RLPM-08"]) == 7
    assert len(loaded["SHIRO-03"]) == 6
    assert len(loaded["TARGET-05"]) == 5
    assert loaded["AOP-15"][0]["requirement_id"] != loaded["AOP-15"][1]["requirement_id"]


def test_generator_uses_the_shared_application_completeness_judge():
    assert (
        generator_eval._request_completeness is application_eval._request_completeness
    )
