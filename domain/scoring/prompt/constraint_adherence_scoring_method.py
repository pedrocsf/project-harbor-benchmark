from dataclasses import dataclass

from domain.scoring.metric_parameters import (
    InvalidParameterError,
    ParameterKind,
    ParameterSpec,
    ParameterValues,
)
from domain.scoring.prompt.format_compliance_scoring_method import parse_comma_items
from domain.scoring.sample_requirements import MetricGroup
from domain.scoring.scoring_method import ScoreKind, ScoringMethod

DISABLED_LIMIT = 0
MAX_WORD_LIMIT = 10000
MAX_CHARACTER_LIMIT = 100000
INVALID_WORD_RANGE_MESSAGE = "Minimum words cannot be greater than Maximum words."


@dataclass(frozen=True)
class ConstraintCheck:
    rule: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConstraintEvaluation:
    checks: tuple[ConstraintCheck, ...]
    word_count: int
    character_count: int
    score: float


def evaluate_constraints(answer: str, parameters: ParameterValues) -> ConstraintEvaluation:
    stripped = answer.strip()
    words = stripped.split() if stripped else []
    word_count = len(words)
    character_count = len(answer)
    case_sensitive = bool(parameters["case_sensitive"])
    searchable = answer if case_sensitive else answer.lower()

    checks: list[ConstraintCheck] = []
    min_words = int(parameters["min_words"])
    max_words = int(parameters["max_words"])
    max_characters = int(parameters["max_characters"])
    if min_words > DISABLED_LIMIT:
        checks.append(
            ConstraintCheck(
                f"At least {min_words} words",
                word_count >= min_words,
                f"{word_count} words",
            )
        )
    if max_words > DISABLED_LIMIT:
        checks.append(
            ConstraintCheck(
                f"At most {max_words} words",
                word_count <= max_words,
                f"{word_count} words",
            )
        )
    if max_characters > DISABLED_LIMIT:
        checks.append(
            ConstraintCheck(
                f"At most {max_characters} chars",
                character_count <= max_characters,
                f"{character_count} chars",
            )
        )
    for term in parse_comma_items(str(parameters["required_terms"])):
        needle = term if case_sensitive else term.lower()
        found = needle in searchable
        checks.append(
            ConstraintCheck(
                f"Contains '{term}'",
                found,
                "Found" if found else "Missing",
            )
        )
    for term in parse_comma_items(str(parameters["forbidden_terms"])):
        needle = term if case_sensitive else term.lower()
        absent = needle not in searchable
        checks.append(
            ConstraintCheck(
                f"Avoids '{term}'",
                absent,
                "Absent" if absent else "Present",
            )
        )
    if not checks:
        non_empty = bool(stripped)
        checks.append(ConstraintCheck("Non-empty answer", non_empty, "Present" if non_empty else "Empty"))

    passed = sum(1 for check in checks if check.passed)
    return ConstraintEvaluation(tuple(checks), word_count, character_count, passed / len(checks))


class ConstraintAdherenceScoringMethod(ScoringMethod):
    identifier = "constraint_adherence"
    display_name = "Constraint adherence"
    column_header = "Constraints"
    score_kind = ScoreKind.CONTINUOUS
    metric_group = MetricGroup.PROMPT
    parameter_specs = (
        ParameterSpec(
            key="min_words",
            label="Minimum words",
            description="Minimum word count required. Set to 0 to disable.",
            kind=ParameterKind.INTEGER,
            default=DISABLED_LIMIT,
            minimum=DISABLED_LIMIT,
            maximum=MAX_WORD_LIMIT,
        ),
        ParameterSpec(
            key="max_words",
            label="Maximum words",
            description="Maximum word count allowed. Set to 0 to disable.",
            kind=ParameterKind.INTEGER,
            default=DISABLED_LIMIT,
            minimum=DISABLED_LIMIT,
            maximum=MAX_WORD_LIMIT,
        ),
        ParameterSpec(
            key="max_characters",
            label="Maximum characters",
            description="Maximum character length allowed. Set to 0 to disable.",
            kind=ParameterKind.INTEGER,
            default=DISABLED_LIMIT,
            minimum=DISABLED_LIMIT,
            maximum=MAX_CHARACTER_LIMIT,
        ),
        ParameterSpec(
            key="required_terms",
            label="Required terms",
            description="Comma-separated terms or phrases that must appear in the answer.",
            kind=ParameterKind.TEXT,
            default="",
        ),
        ParameterSpec(
            key="forbidden_terms",
            label="Forbidden terms",
            description="Comma-separated terms or phrases that must not appear in the answer.",
            kind=ParameterKind.TEXT,
            default="",
        ),
        ParameterSpec(
            key="case_sensitive",
            label="Case sensitive terms",
            description="Match required and forbidden terms with exact letter casing.",
            kind=ParameterKind.BOOLEAN,
            default=False,
        ),
    )

    def _check_parameters(self, values: ParameterValues) -> None:
        min_words = int(values["min_words"])
        max_words = int(values["max_words"])
        if min_words > DISABLED_LIMIT and max_words > DISABLED_LIMIT and min_words > max_words:
            raise InvalidParameterError(INVALID_WORD_RANGE_MESSAGE)

    def evaluate(self, given_answer: str) -> ConstraintEvaluation:
        return evaluate_constraints(given_answer, self.parameters)

    def score(self, expected_answer: str, given_answer: str) -> float:
        return self.evaluate(given_answer).score
