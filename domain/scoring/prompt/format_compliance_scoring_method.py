import json
import re
from dataclasses import dataclass

from domain.scoring.metric_parameters import (
    InvalidParameterError,
    ParameterChoice,
    ParameterKind,
    ParameterSpec,
    ParameterValues,
)
from domain.scoring.sample_requirements import MetricGroup
from domain.scoring.scoring_method import ScoreKind, ScoringMethod

JSON_VALID_MODE = "json_valid"
JSON_KEYS_MODE = "json_keys"
REGEX_MODE = "regex"
MARKDOWN_LIST_MODE = "markdown_list"
DEFAULT_REGEX_PATTERN = ".+"
CODE_FENCE_PATTERN = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
MARKDOWN_LIST_LINE_PATTERN = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)\S")
INVALID_REGEX_MESSAGE = "Regex pattern is not valid: {reason}."


@dataclass(frozen=True)
class FormatEvaluation:
    mode: str
    cleaned_text: str
    score: float
    passed_checks: int
    total_checks: int
    missing_keys: tuple[str, ...] = ()
    detail: str = ""


def strip_markdown_code_fences(text: str) -> str:
    match = CODE_FENCE_PATTERN.match(text.strip())
    if match is None:
        return text.strip()
    return match.group(1).strip()


def parse_comma_items(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def evaluate_format(
    answer: str,
    check_mode: str,
    required_keys: str = "",
    regex_pattern: str = DEFAULT_REGEX_PATTERN,
    strip_code_fences: bool = True,
) -> FormatEvaluation:
    cleaned = strip_markdown_code_fences(answer) if strip_code_fences else answer.strip()
    if check_mode == JSON_VALID_MODE:
        return _check_json_valid(cleaned)
    if check_mode == JSON_KEYS_MODE:
        return _check_json_keys(cleaned, parse_comma_items(required_keys))
    if check_mode == REGEX_MODE:
        return _check_regex(cleaned, regex_pattern)
    return _check_markdown_list(cleaned)


def _check_json_valid(cleaned: str) -> FormatEvaluation:
    if not cleaned:
        return FormatEvaluation(JSON_VALID_MODE, cleaned, 0.0, 0, 1, detail="Empty response")
    try:
        json.loads(cleaned)
    except ValueError as error:
        return FormatEvaluation(JSON_VALID_MODE, cleaned, 0.0, 0, 1, detail=f"Invalid JSON: {error}")
    return FormatEvaluation(JSON_VALID_MODE, cleaned, 1.0, 1, 1, detail="Valid JSON")


def _check_json_keys(cleaned: str, keys: tuple[str, ...]) -> FormatEvaluation:
    if not cleaned:
        return FormatEvaluation(JSON_KEYS_MODE, cleaned, 0.0, 0, max(1, len(keys)), keys, "Empty response")
    try:
        parsed = json.loads(cleaned)
    except ValueError as error:
        return FormatEvaluation(
            JSON_KEYS_MODE, cleaned, 0.0, 0, max(1, len(keys)), keys, f"Invalid JSON: {error}"
        )
    if not isinstance(parsed, dict):
        return FormatEvaluation(
            JSON_KEYS_MODE, cleaned, 0.0, 0, max(1, len(keys)), keys, "JSON root must be an object"
        )
    if not keys:
        return FormatEvaluation(JSON_KEYS_MODE, cleaned, 1.0, 1, 1, (), "Valid JSON object")
    missing = tuple(key for key in keys if key not in parsed)
    passed = len(keys) - len(missing)
    detail = "All required keys present" if not missing else f"Missing keys: {', '.join(missing)}"
    return FormatEvaluation(JSON_KEYS_MODE, cleaned, passed / len(keys), passed, len(keys), missing, detail)


def _check_regex(cleaned: str, pattern: str) -> FormatEvaluation:
    if not cleaned:
        return FormatEvaluation(REGEX_MODE, cleaned, 0.0, 0, 1, detail="Empty response")
    matched = re.search(pattern, cleaned, re.DOTALL) is not None
    return FormatEvaluation(
        REGEX_MODE,
        cleaned,
        1.0 if matched else 0.0,
        1 if matched else 0,
        1,
        detail="Pattern matched" if matched else "Pattern did not match",
    )


def _check_markdown_list(cleaned: str) -> FormatEvaluation:
    lines = [line for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return FormatEvaluation(MARKDOWN_LIST_MODE, cleaned, 0.0, 0, 1, detail="Empty response")
    list_lines = sum(1 for line in lines if MARKDOWN_LIST_LINE_PATTERN.match(line))
    return FormatEvaluation(
        MARKDOWN_LIST_MODE,
        cleaned,
        list_lines / len(lines),
        list_lines,
        len(lines),
        detail=f"{list_lines} of {len(lines)} lines formatted as list items",
    )


class FormatComplianceScoringMethod(ScoringMethod):
    identifier = "format_compliance"
    display_name = "Format compliance"
    column_header = "Format"
    score_kind = ScoreKind.CONTINUOUS
    metric_group = MetricGroup.PROMPT
    parameter_specs = (
        ParameterSpec(
            key="check_mode",
            label="Format check",
            description="Structural rule checked against the model output.",
            kind=ParameterKind.CHOICE,
            default=JSON_VALID_MODE,
            choices=(
                ParameterChoice(JSON_VALID_MODE, "Valid JSON"),
                ParameterChoice(JSON_KEYS_MODE, "JSON object with required keys"),
                ParameterChoice(REGEX_MODE, "Regular expression match"),
                ParameterChoice(MARKDOWN_LIST_MODE, "Markdown list"),
            ),
        ),
        ParameterSpec(
            key="required_keys",
            label="Required JSON keys",
            description="Comma-separated top-level keys required when Format check is JSON object with required keys.",
            kind=ParameterKind.TEXT,
            default="",
        ),
        ParameterSpec(
            key="regex_pattern",
            label="Regex pattern",
            description="Regular expression matched against the output when Format check is Regular expression match.",
            kind=ParameterKind.TEXT,
            default=DEFAULT_REGEX_PATTERN,
        ),
        ParameterSpec(
            key="strip_code_fences",
            label="Strip Markdown code fences",
            description="Remove surrounding ``` fences before validating the format.",
            kind=ParameterKind.BOOLEAN,
            default=True,
        ),
    )

    def _check_parameters(self, values: ParameterValues) -> None:
        pattern = str(values["regex_pattern"])
        try:
            re.compile(pattern)
        except re.error as error:
            raise InvalidParameterError(INVALID_REGEX_MESSAGE.format(reason=error)) from error

    def evaluate(self, given_answer: str) -> FormatEvaluation:
        params = self.parameters
        return evaluate_format(
            given_answer,
            str(params["check_mode"]),
            str(params["required_keys"]),
            str(params["regex_pattern"]),
            bool(params["strip_code_fences"]),
        )

    def score(self, expected_answer: str, given_answer: str) -> float:
        return self.evaluate(given_answer).score
