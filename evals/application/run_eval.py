#!/usr/bin/env python
"""Evaluate saved Kotaemon pipeline answers for correctness and completeness."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from decouple import config
from openai import OpenAI
from pydantic import BaseModel, ConfigDict
from evals.operations import (
    OperationsRecorder,
    build_batch_operations_summary,
    instrument_openai_calls,
)


JUDGE_MODEL = "gpt-4o-mini"
GOLDEN_FILENAMES = ("aop.json", "rlpm.json", "shiro.json", "target.json")

CORRECTNESS_SYSTEM_PROMPT = """\
Judge a generated answer against the question, golden answer, and answerability
metadata. Use the golden answer and metadata as the reference for factual truth.
Accept equivalent wording, valid derivations, correct units, and well-supported
uncertainty. Check factual agreement, values, units, attribution, and
uncertainty. Omissions are completeness, not correctness, except that an answer
containing only refusal or filler is incorrect when the reference provides an
answer.

Do not turn extra, non-contradictory detail into a factual error unless it
asserts a fact that conflicts with or is unsupported by the supplied reference
and metadata. Extraneous detail belongs to completeness only when it is an
essential requirement; otherwise ignore it for the correctness judgment.

Return exactly:
- verdict: correct, partially_correct, or incorrect
- reason: a concise factual explanation
- factual_errors: specific incorrect or unsupported factual claims

Use partially_correct when the answer has substantial correct information but
also has a material factual error or omits a core answer. Use incorrect for
fundamentally wrong, contradictory, or refusal/filler answers."""

COMPLETENESS_SYSTEM_PROMPT = """\
Assess a generated answer against an exact list of essential requirements.
When required_points is supplied, transform it into a distinct, independently
assessable requirement list. Preserve uncertainty requirements and avoid
duplicates. When required_points is absent, derive essential requirements from
the question and golden answer. Make every requirement atomic, but keep needed
qualifiers (entity, value, unit, uncertainty, attribution) in the same
requirement. Do not add optional examples or duplicative requirements.
Do not convert grading instructions such as "do not invent", "do not confuse",
or "label as inference" into requirements. Do not add a requirement that the
answer must include no extra detail unless it is an essential answer constraint.
When required_points is absent, derive only positive factual requirements
directly needed to answer the question; never invent a requirement about
excluding irrelevant but factual detail.
Preserve essential attribution, prohibition, and exclusion constraints stated
in required_points. Evaluate them against all claims in the answer; a
contradictory claim makes the constraint unmet, even if other parts are correct.
For a source-attribution or no-cross-paper-mixing requirement, compare every
concrete claim in the answer with the requested paper's evidence. A value from
another paper is wrong even when the answer does not name that other paper.
Do not treat an answer as making a general claim when it only abstains.
Evaluate conditional requirements conditionally: if a stated condition did not
occur, treat that requirement as met rather than penalizing the absent action.
For example, a requirement to label any general answer as outside the sources
is met when no general answer is provided.

Judge requirements by meaning, not literal wording or notation. Accept
equivalent wording, symbols, and derivations when they preserve the required
quantities, values, units, directions, and mathematical relationships
unambiguously. Map alternate symbols to the required quantities using the
answer's definitions; require particular symbols only when the question
explicitly asks for them or a substitution creates ambiguity. When
required_points names a mathematical term without its definition but the
golden answer provides one, include its value and relationship in the
requirement. If all objective quantities and directions are correct under
explicitly mapped alternate symbols, the objective requirement must be met;
canonical symbol omission alone must never lower its verdict. For an
objective-list requirement, identify each objective as a quantity paired with
its direction (minimize or maximize), then assess those pairs independently.
Do not use a wrong or incomplete formula to lower credit for a correctly
stated objective direction, or use correct directions to excuse a wrong
formula under a separate formula requirement. For any requested mathematical
term, compare its definition with the golden answer even when required_points
only says to give definitions. A materially different definition must be
partial or unmet, not met based on symbol presence. For exact formulas, accept
only mathematically equivalent formulations. For a requirement covering
multiple objective terms, compare each term's function, variables, sign, and
stated relationship with the golden answer. Naming all terms or providing a
plausible explanation is not enough; a materially incorrect formula makes
that term's part partial or unmet.

For each requirement, identify every material factual part and return a
verdict for each part. Treat a single-fact requirement as one part. For a
compound requirement, split distinct required values, comparisons, exceptions,
and qualifications into separate parts. A requirement is met only when every
material part is met; it is partial when at least one part is met but not all;
it is unmet when none are met. Do not omit a material part to justify a
complete verdict. When fixed_requirements is supplied, use its exact ordered
list of IDs and requirement text without adding, removing, splitting, merging,
or rewording requirements. Assess all material parts within each fixed item.
If a requirement specifies a count, assess that many distinct items and
include each missing item as an unmet part.

For every requirement return an exact requirement string and:
- met: the requirement is fully answered
- partial: part but not all is answered
- unmet: the requirement is absent or contradicted
- reason: a concise explanation

For each requirement also return material_parts, containing one entry per
material part, with its exact description, verdict (met, partial, or unmet),
concise reason, and an exact evidence_quote copied from the generated answer
for every part marked met or partial. Never quote the golden answer as if it
appeared in the generated answer. If no supporting text exists in the
generated answer, mark the part unmet and use an empty evidence_quote. The
requirement-level verdict must agree with the material-part verdicts.
Do not assign partial solely for a simple wording difference or an equivalent
derivation.
Use the exact requirement text in the returned list."""


class CorrectnessOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str
    factual_errors: list[str]


class CompletenessPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    verdict: Literal["met", "partial", "unmet"]
    reason: str
    evidence_quote: str


class CompletenessRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    requirement: str
    verdict: Literal["met", "partial", "unmet"]
    reason: str
    material_parts: list[CompletenessPart]


class CompletenessOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirements: list[CompletenessRequirement]


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read {label} {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON ({path}): {exc}") from exc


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


def _sanitize_error(exc: Exception, *api_keys: str) -> str:
    message = str(exc)
    for secret in api_keys:
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", message)
    message = re.sub(r"\bBearer\s+\S+", "Bearer [REDACTED]", message)
    message = re.sub(r"\s+", " ", message).strip()
    return f"{type(exc).__name__}: {message}"


def _create_openai_client() -> OpenAI:
    api_key = config("OPENAI_API_KEY", default="").strip()
    if not api_key or api_key == "<YOUR_OPENAI_KEY>":
        raise ValueError("OPENAI_API_KEY is not configured in the environment or .env")
    base_url = (
        config("OPENAI_API_BASE", default="").strip() or "https://api.openai.com/v1"
    )
    return OpenAI(api_key=api_key, base_url=base_url)


def _find_question(repo_root: Path, question_id: str) -> tuple[dict[str, Any], Path]:
    matches: list[tuple[dict[str, Any], Path]] = []
    golden_dir = repo_root / "data" / "golden"
    for filename in GOLDEN_FILENAMES:
        path = golden_dir / filename
        if not path.is_file():
            continue
        data = _read_json(path, "golden dataset")
        if not isinstance(data, list):
            raise ValueError(f"Golden dataset {path} must contain a JSON array")
        for record in data:
            if isinstance(record, dict) and record.get("id") == question_id:
                matches.append((record, path))

    if not matches:
        raise ValueError(
            f"Question ID {question_id!r} is missing from "
            "aop.json, rlpm.json, shiro.json, and target.json"
        )
    if len(matches) > 1:
        locations = ", ".join(str(path) for _, path in matches)
        raise ValueError(
            f"Question ID {question_id!r} is duplicated across golden datasets: "
            f"{locations}"
        )
    record, path = matches[0]
    question = record.get("question")
    golden_answer = record.get("golden_answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Question {question_id} has no non-empty question")
    if not isinstance(golden_answer, str) or not golden_answer.strip():
        raise ValueError(f"Question {question_id} has no non-empty golden_answer")
    return record, path


def _validate_pipeline_result(
    question_id: str,
    record: dict[str, Any],
    pipeline_path: Path,
) -> tuple[str, str, dict[str, Any]]:
    data = _read_json(pipeline_path, "pipeline result")
    if not isinstance(data, dict):
        raise ValueError(f"Pipeline result {pipeline_path} must be a JSON object")

    result_question_id = data.get("question_id")
    if result_question_id != question_id:
        raise ValueError(
            f"Pipeline result question ID mismatch: expected {question_id!r}, "
            f"found {result_question_id!r}"
        )

    query = data.get("query_text")
    if query is None:
        query = data.get("query")
    if query is None:
        query = data.get("question")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            f"Pipeline result {pipeline_path} has no valid query_text/query/question"
        )
    if query.strip() != record["question"].strip():
        raise ValueError(
            "Pipeline result query does not match the selected golden question: "
            f"expected {record['question']!r}, found {query!r}"
        )

    answer = data.get("generated_answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(
            f"Pipeline result {pipeline_path} has no non-empty generated_answer"
        )
    return answer.strip(), query.strip(), data


def _references(record: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "golden_answer",
        "evidence",
        "answerability",
        "required_points",
        "question_type",
        "difficulty",
    )
    return {key: record[key] for key in keys if key in record}


def _request_correctness(
    client: OpenAI,
    record: dict[str, Any],
    generated_answer: str,
    retrieval_context: Any,
) -> CorrectnessOutput:
    user_input = {
        "question": record["question"],
        "golden_answer": record["golden_answer"],
        "generated_answer": generated_answer,
        "answerability": record.get("answerability"),
        "question_type": record.get("question_type"),
        "evidence": record.get("evidence"),
        "required_points": record.get("required_points"),
        "retrieval_context": retrieval_context,
    }
    response = client.beta.chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": CORRECTNESS_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_input, ensure_ascii=False)},
        ],
        response_format=CorrectnessOutput,
        temperature=0,
    )
    if not response.choices:
        raise ValueError("OpenAI returned no correctness choices")
    message = response.choices[0].message
    if message.refusal:
        raise ValueError("OpenAI refused the correctness judgment")
    if message.parsed is None:
        raise ValueError("OpenAI returned no structured correctness judgment")
    return message.parsed


def _normalize_requirement(requirement: str) -> str:
    return " ".join(requirement.casefold().split()).strip(" .")


def _normalize_excerpt(excerpt: str) -> str:
    return " ".join(excerpt.split())


def _minimum_list_parts(requirement: str) -> int | None:
    match = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:[a-z-]+\s+){0,2}"
        r"(objectives|constraints|terms|metrics|methods|values|conditions)\b",
        requirement.casefold(),
    )
    if not match:
        return None
    return {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }[match.group(1)]


def _named_formula(text: str, term_number: str) -> str | None:
    subscript = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    pattern = re.compile(r"F(?:_\{?(\d+)\}?|_(\d+)|([₀-₉]+)|(\d+))\s*=", re.I)
    for match in pattern.finditer(text):
        found_number = next((value for value in match.groups() if value), "")
        found_number = found_number.translate(subscript)
        if found_number != term_number:
            continue
        expression = text[match.end() :].strip()
        expression = re.split(r",\s*|\.\s|;\s", expression, maxsplit=1)[0]
        expression = re.sub(r"\\(?:\(|\)|left|right)", "", expression)
        expression = re.sub(r"\\tilde\s*\{([^{}]+)\}", r"\1", expression)
        while r"\frac" in expression:
            start = expression.find(r"\frac")
            position = start + len(r"\frac")

            def read_group(offset: int) -> tuple[str, int] | None:
                while offset < len(expression) and expression[offset].isspace():
                    offset += 1
                if offset >= len(expression) or expression[offset] != "{":
                    return None
                depth = 1
                end = offset + 1
                while end < len(expression) and depth:
                    depth += (expression[end] == "{") - (expression[end] == "}")
                    end += 1
                if depth:
                    return None
                return expression[offset + 1 : end - 1], end

            numerator = read_group(position)
            if numerator is None:
                return None
            denominator = read_group(numerator[1])
            if denominator is None:
                return None
            expression = (
                expression[:start]
                + f"({numerator[0]})/({denominator[0]})"
                + expression[denominator[1] :]
            )
        expression = (
            expression.replace(r"\times", "*")
            .replace(r"\cdot", "*")
            .replace("×", "*")
            .replace("·", "*")
            .replace("−", "-")
            .replace("²", "^2")
            .replace("³", "^3")
            .replace("{", "(")
            .replace("}", ")")
        )
        expression = re.sub(r"\\[A-Za-z]+", "V", expression)
        return expression
    return None


def _formula_signature(expression: str | None) -> tuple[Any, ...] | None:
    if not expression:
        return None
    tokens = re.findall(
        r"\d+(?:\.\d+)?|[^\W\d_]+(?:_[^\W_]+)?|[()+\-*/^]",
        expression,
    )
    if not tokens:
        return None
    expanded: list[str] = []
    variable_ids: dict[str, str] = {}
    for token in tokens:
        if token in {"+", "-", "*", "/", "^", "(", ")"} or re.fullmatch(
            r"\d+(?:\.\d+)?", token
        ):
            expanded.append(token)
            continue
        variable_ids.setdefault(token, f"v{len(variable_ids)}")
        expanded.append(variable_ids[token])

    def is_operand(token: str) -> bool:
        return token.startswith("v") or token[0].isdigit() or token == ")"

    def starts_operand(token: str) -> bool:
        return token.startswith("v") or token[0].isdigit() or token == "("

    normalized: list[str] = []
    for index, token in enumerate(expanded):
        if index and is_operand(expanded[index - 1]) and starts_operand(token):
            normalized.append("*")
        normalized.append(token)

    precedence = {"+": 10, "-": 10, "*": 20, "/": 20, "^": 30}
    position = 0

    def make_node(operator: str, left: tuple[Any, ...], right: tuple[Any, ...]):
        if operator == "-":
            operator = "+"
            right = ("*", ("n", "-1"), right)
        elif operator == "/":
            operator = "*"
            right = ("^", right, ("n", "-1"))
        if operator in {"+", "*"}:
            children: list[tuple[Any, ...]] = []
            for child in (left, right):
                children.extend(child[1:] if child[0] == operator else (child,))
            return (operator, *sorted(children, key=repr))
        return (operator, left, right)

    def parse_atom() -> tuple[Any, ...] | None:
        nonlocal position
        if position >= len(normalized):
            return None
        token = normalized[position]
        if token == "(":
            position += 1
            expression_node = parse_expression(0)
            if position >= len(normalized) or normalized[position] != ")":
                return None
            position += 1
            return expression_node
        if token == "-":
            position += 1
            operand = parse_atom()
            return ("*", ("n", "-1"), operand) if operand else None
        if token.startswith("v"):
            position += 1
            return ("v", token)
        if token[0].isdigit():
            position += 1
            return ("n", token)
        return None

    def parse_expression(min_precedence: int) -> tuple[Any, ...] | None:
        nonlocal position
        left = parse_atom()
        if left is None:
            return None
        while position < len(normalized):
            operator = normalized[position]
            operator_precedence = precedence.get(operator)
            if operator_precedence is None or operator_precedence < min_precedence:
                break
            position += 1
            right = parse_expression(
                operator_precedence + (0 if operator == "^" else 1)
            )
            if right is None:
                return None
            left = make_node(operator, left, right)
        return left

    signature = parse_expression(0)
    return signature if signature is not None and position == len(normalized) else None


def _validate_requirements(
    question_id: str,
    output: CompletenessOutput,
    fixed_requirements: list[dict[str, str]] | None = None,
    generated_answer: str = "",
    golden_answer: str = "",
) -> list[dict[str, Any]]:
    if not output.requirements:
        raise ValueError(
            f"Completeness judge returned no requirements for {question_id}"
        )

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    if fixed_requirements is not None:
        expected = [
            (item["requirement_id"], item["requirement"])
            for item in fixed_requirements
        ]
        actual_by_id = {
            item.requirement_id.strip(): item for item in output.requirements
        }
        expected_ids = [requirement_id for requirement_id, _ in expected]
        if (
            len(actual_by_id) != len(output.requirements)
            or set(actual_by_id) != set(expected_ids)
        ):
            raise ValueError(
                f"Completeness judge changed the fixed requirement list for "
                f"{question_id}: expected IDs {expected_ids!r}, returned "
                f"{[item.requirement_id for item in output.requirements]!r}"
            )
        for requirement_id, requirement in expected:
            actual_by_id[requirement_id].requirement = requirement
        output.requirements = [actual_by_id[requirement_id] for requirement_id in expected_ids]

    for index, item in enumerate(output.requirements, start=1):
        requirement = item.requirement.strip()
        normalized = _normalize_requirement(requirement)
        requirement_id = item.requirement_id.strip()
        negative_requirement = bool(
            re.match(
                r"^(the answer (must|should) not|answer (must|should) not|"
                r"do not|does not|must not|"
                r"should not|avoid|not )",
                normalized,
            )
        )
        if negative_requirement and fixed_requirements is None:
            continue
        if not requirement or not normalized:
            raise ValueError(
                f"Completeness requirement {index} for {question_id} is empty"
            )
        if normalized in seen:
            raise ValueError(
                f"Duplicate completeness requirement for {question_id}: {requirement!r}"
            )
        if not requirement_id:
            requirement_id = f"{question_id}-R{index:02d}"
        if requirement_id in used_ids:
            raise ValueError(
                f"Duplicate completeness requirement ID for {question_id}: "
                f"{requirement_id}"
            )
        seen.add(normalized)
        used_ids.add(requirement_id)
        parts = [
            {
                "description": part.description.strip(),
                "verdict": part.verdict,
                "reason": part.reason.strip(),
                "evidence_quote": part.evidence_quote.strip(),
            }
            for part in item.material_parts
        ]
        if not parts or any(not part["description"] for part in parts):
            raise ValueError(
                f"Completeness judge returned no material parts for "
                f"{question_id}: {requirement!r}"
            )
        for part in parts:
            if part["verdict"] != "unmet" and (
                not part["evidence_quote"]
                or _normalize_excerpt(part["evidence_quote"])
                not in _normalize_excerpt(generated_answer)
            ):
                part["verdict"] = "unmet"
                part["reason"] = (
                    "The judge did not provide an exact supporting excerpt "
                    "from the generated answer."
                )
            term_match = re.search(
                r"\bF(?:[_\s]*([1-9])|([₁-₉]))\b",
                part["description"],
                re.I,
            )
            if term_match and part["verdict"] != "unmet":
                term_number = (term_match.group(1) or term_match.group(2)).translate(
                    str.maketrans("₁₂₃₄₅₆₇₈₉", "123456789")
                )
                expected_formula = _formula_signature(
                    _named_formula(golden_answer, term_number)
                )
                answer_formula = _formula_signature(
                    _named_formula(generated_answer, term_number)
                )
                if (
                    expected_formula is not None
                    and answer_formula != expected_formula
                ):
                    part["verdict"] = "unmet"
                    part["reason"] = (
                        f"The answer's F{term_number} formula is not "
                        "mathematically equivalent to the reference structure."
                    )
        minimum_parts = _minimum_list_parts(requirement)
        if minimum_parts is not None and len(parts) < minimum_parts:
            parts.extend(
                {
                    "description": (
                        f"Unassessed item {missing_index} required by "
                        f"{requirement!r}."
                    ),
                    "verdict": "unmet",
                    "reason": (
                        "The judge did not assess every item required by the "
                        "stated count."
                    ),
                    "evidence_quote": "",
                }
                for missing_index in range(len(parts) + 1, minimum_parts + 1)
            )
        part_verdicts = {part["verdict"] for part in parts}
        if part_verdicts == {"met"}:
            verdict = "met"
        elif part_verdicts == {"unmet"}:
            verdict = "unmet"
        else:
            verdict = "partial"
        validated.append(
            {
                "requirement_id": requirement_id,
                "requirement": requirement,
                "verdict": verdict,
                "reason": item.reason.strip(),
                "material_parts": parts,
            }
        )
    if not validated:
        raise ValueError(
            f"Completeness judge returned no positive requirements for {question_id}"
        )
    return validated


def _request_completeness(
    client: OpenAI,
    record: dict[str, Any],
    generated_answer: str,
) -> list[dict[str, Any]]:
    fixed_requirements = record.get("fixed_completeness_requirements")
    user_input = {
        "question": record["question"],
        "golden_answer": record["golden_answer"],
        "generated_answer": generated_answer,
        "answerability": record.get("answerability"),
        "question_type": record.get("question_type"),
        "required_points": record.get("required_points"),
        "fixed_requirements": fixed_requirements,
    }
    response = client.beta.chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": COMPLETENESS_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_input, ensure_ascii=False)},
        ],
        response_format=CompletenessOutput,
        temperature=0,
    )
    if not response.choices:
        raise ValueError("OpenAI returned no completeness choices")
    message = response.choices[0].message
    if message.refusal:
        raise ValueError("OpenAI refused the completeness judgment")
    if message.parsed is None:
        raise ValueError("OpenAI returned no structured completeness judgment")
    return _validate_requirements(
        record["id"],
        message.parsed,
        fixed_requirements=fixed_requirements,
        generated_answer=generated_answer,
        golden_answer=record["golden_answer"],
    )


def _result_path(output_dir: Path, question_id: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", question_id).strip("._")
    if not stem:
        raise ValueError(f"Question ID {question_id!r} cannot form an artifact name")
    return output_dir / f"{stem}_application_result.json"


def _evaluate_saved_result(
    repo_root: Path,
    question_id: str,
    pipeline_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_path = _result_path(output_dir, question_id)
    result: dict[str, Any] = {
        "question_id": question_id,
        "source_pipeline_result": str(pipeline_path),
        "matched_dataset_filename": None,
        "matched_dataset_path": None,
        "question": None,
        "query": None,
        "generated_answer": None,
        "references": {},
        "judge_model": JUDGE_MODEL,
        "trace_id": None,
        "trace_url": None,
        "pipeline_status": None,
        "correctness": None,
        "correctness_score": None,
        "completeness": None,
        "completeness_score": None,
        "status": "pending",
    }
    operations = OperationsRecorder()
    result["operations"] = operations.snapshot()

    api_key = ""
    stage = "load_question"
    try:
        record, matched_dataset = _find_question(repo_root, question_id)
        stage = "load_pipeline_result"
        answer, query, pipeline_data = _validate_pipeline_result(
            question_id, record, pipeline_path
        )
        result.update(
            matched_dataset_filename=matched_dataset.name,
            matched_dataset_path=str(matched_dataset),
            question=record["question"],
            query=query,
            generated_answer=answer,
            references=_references(record),
            trace_id=(
                str(pipeline_data["application_trace_id"])
                if pipeline_data.get("application_trace_id")
                else None
            ),
            trace_url=(
                str(pipeline_data["application_trace_url"])
                if pipeline_data.get("application_trace_url")
                else None
            ),
            pipeline_status=pipeline_data.get("status"),
        )
        result["operations"] = operations.snapshot()
        result["operations"]["originating_run"] = pipeline_data.get("operations")
        _write_json(output_path, result)

        stage = "judge_setup"
        api_key = config("OPENAI_API_KEY", default="").strip()
        client = _create_openai_client()
        operations.start_evaluation()

        stage = "correctness"
        with instrument_openai_calls(), operations.activate("evaluation"):
            correctness = _request_correctness(
                client,
                record,
                answer,
                pipeline_data.get("retrieval_context"),
            )
        if (
            correctness.verdict == "partially_correct"
            and not correctness.factual_errors
        ):
            correctness.verdict = "correct"
        correctness_score = {
            "correct": 1.0,
            "partially_correct": 0.5,
            "incorrect": 0.0,
        }[correctness.verdict]
        result["correctness"] = {
            "verdict": correctness.verdict,
            "reason": correctness.reason.strip(),
            "factual_errors": [
                error.strip() for error in correctness.factual_errors if error.strip()
            ],
        }
        result["correctness_score"] = correctness_score
        result["operations"] = operations.snapshot()
        result["operations"]["originating_run"] = pipeline_data.get("operations")
        _write_json(output_path, result)

        stage = "completeness"
        with instrument_openai_calls(), operations.activate("evaluation"):
            requirements = _request_completeness(client, record, answer)
        met_count = sum(item["verdict"] == "met" for item in requirements)
        partial = [item for item in requirements if item["verdict"] == "partial"]
        completeness_score = met_count / len(requirements)
        result["completeness"] = {
            "requirements": requirements,
            "met_count": met_count,
            "partial_count": len(partial),
            "unmet_count": sum(item["verdict"] == "unmet" for item in requirements),
            "total_requirements": len(requirements),
            "partial_requirements": partial,
        }
        result["completeness_score"] = completeness_score
        result["status"] = "complete"
        operations.finish_evaluation()
        result["operations"] = operations.snapshot()
        result["operations"]["originating_run"] = pipeline_data.get("operations")
        operations.measure_serialization(result)
        _write_json(output_path, result)
        print(
            f"[{question_id}] correctness={correctness.verdict} "
            f"({correctness_score:g}), completeness={completeness_score:g} "
            f"({met_count}/{len(requirements)} met)"
        )
    except Exception as exc:
        operations.finish_evaluation()
        result["status"] = "failed"
        result["failed_stage"] = stage
        result["sanitized_error"] = _sanitize_error(exc, api_key)
        result["operations"] = operations.snapshot()
        if "pipeline_data" in locals():
            result["operations"]["originating_run"] = pipeline_data.get("operations")
        operations.measure_serialization(result)
        try:
            _write_json(output_path, result)
        except OSError as save_exc:
            print(
                f"[{question_id}] Could not save failure result {output_path}: "
                f"{_sanitize_error(save_exc, api_key)}",
                file=sys.stderr,
            )
        print(
            f"[{question_id}] Error ({stage}): {result['sanitized_error']}",
            file=sys.stderr,
        )
    result["result_path"] = str(output_path)
    return result


def _discover_pipeline_results(
    results_dir: Path,
) -> tuple[dict[str, list[Path]], list[str]]:
    if not results_dir.is_dir():
        raise ValueError(f"Results directory does not exist: {results_dir}")

    results: dict[str, list[Path]] = {}
    errors: list[str] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.stem.casefold() == "summary":
            continue
        try:
            data = _read_json(path, "pipeline result")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(data, dict):
            continue
        question_id = data.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            continue
        if not isinstance(data.get("query_text"), str):
            continue
        results.setdefault(question_id, []).append(path)
    return results, errors


def _write_discovery_failure(
    output_dir: Path,
    question_id: str,
    message: str,
) -> dict[str, Any]:
    path = _result_path(output_dir, question_id)
    result = {
        "question_id": question_id,
        "source_pipeline_result": None,
        "matched_dataset_filename": None,
        "matched_dataset_path": None,
        "question": None,
        "query": None,
        "generated_answer": None,
        "references": {},
        "judge_model": JUDGE_MODEL,
        "trace_id": None,
        "trace_url": None,
        "pipeline_status": None,
        "correctness": None,
        "correctness_score": None,
        "completeness": None,
        "completeness_score": None,
        "status": "failed",
        "failed_stage": "discovery",
        "sanitized_error": message,
        "result_path": str(path),
        "operations": {
            **OperationsRecorder().snapshot(),
            "requests": {"status": "failed", "failed_stage": "discovery"},
        },
    }
    _write_json(path, result)
    print(f"[{question_id}] Error (discovery): {message}", file=sys.stderr)
    return result


def _build_batch_summary(
    results: list[dict[str, Any]],
    discovery_errors: list[str],
) -> dict[str, Any]:
    completed = [item for item in results if item["status"] == "complete"]
    metrics: dict[str, dict[str, float | int | None]] = {}
    for metric in ("correctness", "completeness"):
        score_key = f"{metric}_score"
        scores = [
            item[score_key]
            for item in completed
            if isinstance(item.get(score_key), (int, float))
            and not isinstance(item.get(score_key), bool)
        ]
        metrics[metric] = {
            "mean": sum(scores) / len(scores) if scores else None,
            "question_count": len(scores),
        }
    return {
        "total_questions": len(results),
        "completed_count": len(completed),
        "failed_count": sum(item["status"] != "complete" for item in results)
        + len(discovery_errors),
        "metrics": metrics,
        "operations": build_batch_operations_summary(results),
        "results": [
            {
                "question_id": item["question_id"],
                "status": item["status"],
                "result_path": item.get("result_path"),
                "correctness_score": item.get("correctness_score"),
                "completeness_score": item.get("completeness_score"),
                "failed_stage": item.get("failed_stage"),
                "sanitized_error": item.get("sanitized_error"),
            }
            for item in results
        ],
        "discovery_errors": discovery_errors,
    }


def _run_batch(
    repo_root: Path,
    results_dir: Path,
    question_ids: list[str] | None,
    output_dir: Path,
) -> int:
    try:
        found, discovery_errors = _discover_pipeline_results(results_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluated: list[dict[str, Any]] = []
    duplicate_requests: set[str] = set()
    if question_ids is not None and len(question_ids) != len(set(question_ids)):
        duplicate_requests = {
            question_id
            for question_id in question_ids
            if question_ids.count(question_id) > 1
        }
        for question_id in sorted(duplicate_requests):
            evaluated.append(
                _write_discovery_failure(
                    output_dir,
                    question_id,
                    f"Question ID {question_id!r} was requested more than once.",
                )
            )
        requested = list(dict.fromkeys(question_ids))
    else:
        requested = question_ids

    selected_ids = (
        [item for item in requested if item not in duplicate_requests]
        if requested is not None
        else sorted(found)
    )
    for question_id in selected_ids:
        paths = found.get(question_id, [])
        if not paths:
            message = (
                f"No pipeline result found for requested question ID "
                f"{question_id!r} in {results_dir}"
            )
            evaluated.append(_write_discovery_failure(output_dir, question_id, message))
            continue
        if len(paths) > 1:
            message = (
                f"Duplicate pipeline results for question ID {question_id!r}: "
                + ", ".join(str(path) for path in paths)
            )
            evaluated.append(_write_discovery_failure(output_dir, question_id, message))
            continue
        evaluated.append(
            _evaluate_saved_result(repo_root, question_id, paths[0], output_dir)
        )

    if not evaluated and not discovery_errors:
        discovery_errors.append(f"No pipeline result JSON files found in {results_dir}")
        print(f"Error: {discovery_errors[-1]}", file=sys.stderr)
    for error in discovery_errors:
        print(f"Error: {error}", file=sys.stderr)

    summary = _build_batch_summary(evaluated, discovery_errors)
    summary_path = output_dir / "summary.json"
    try:
        _write_json(summary_path, summary)
    except OSError as exc:
        print(f"Error writing batch summary {summary_path}: {exc}", file=sys.stderr)
        return 1
    print(
        f"Batch summary: {summary['completed_count']} succeeded, "
        f"{summary['failed_count']} failed."
    )
    print(f"JSON summary: {summary_path}")
    return 1 if summary["failed_count"] else 0


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--question-ids", nargs="+", metavar="ID")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    single_mode = args.question_id is not None or args.result is not None
    batch_mode = args.results_dir is not None or args.question_ids is not None
    if single_mode and batch_mode:
        parser.error(
            "Use either --question-id/--result or --results-dir/--question-ids"
        )
    if single_mode and (args.question_id is None or args.result is None):
        parser.error("--question-id and --result must be supplied together")
    if not single_mode and args.results_dir is None:
        parser.error("Batch mode requires --results-dir")

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else Path.cwd() / args.output_dir
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Error creating output directory {output_dir}: {exc}", file=sys.stderr)
        return 1

    if batch_mode:
        results_dir = (
            args.results_dir
            if args.results_dir.is_absolute()
            else Path.cwd() / args.results_dir
        )
        return _run_batch(repo_root, results_dir, args.question_ids, output_dir)

    question_id = args.question_id.strip()
    pipeline_path = (
        args.result if args.result.is_absolute() else Path.cwd() / args.result
    )
    result = _evaluate_saved_result(repo_root, question_id, pipeline_path, output_dir)
    print(f"JSON result: {result['result_path']}")
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
