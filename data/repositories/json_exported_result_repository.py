import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from data.contexts_payload import ContextsFormatError, parse_contexts
from data.prompt_payload import parse_prompt_payload, parse_token_usage
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.question_score import QuestionScore
from domain.entities.run_history import RunRecord
from domain.errors import InvalidPromptTemplateError, RunImportError
from domain.repositories.exported_result_repository import ExportedResultRepository
from domain.scoring.scoring_method import ScoreKind, ScoringMethod

INVALID_DOCUMENT_MESSAGE = "The file must be a JSON result exported by Project Harbor Benchmark."
EMPTY_SCORES_MESSAGE = "The exported result contains no scores."
RELEVANT_CONTEXT_IDS_KEY = "relevant_context_ids"
RELEVANT_PASSAGES_KEY = "relevant_passages"


class StoredScoringMethod(ScoringMethod):
    def __init__(self, identifier: str, display_name: str):
        self.identifier = identifier
        self.display_name = display_name
        self.column_header = display_name
        self.score_kind = ScoreKind.CONTINUOUS

    def score(self, expected_answer: str, given_answer: str) -> float:
        return 0.0


class JsonExportedResultRepository(ExportedResultRepository):
    def load(self, source: Path, scoring_methods: Sequence[ScoringMethod]) -> RunRecord:
        document = self._read_document(source)
        raw_scores = document.get("scores")
        if not isinstance(raw_scores, list) or not raw_scores:
            raise RunImportError(EMPTY_SCORES_MESSAGE)
        method = self._resolve_method(document, scoring_methods)
        prompt = self._parse_prompt(document)
        evaluated_at = self._parse_timestamp(document.get("evaluated_at"))
        scores = tuple(self._parse_score(position, entry) for position, entry in enumerate(raw_scores, start=1))
        result = EvaluationResult(scores, evaluated_at, method, prompt=prompt)
        label = prompt.label.strip() if prompt is not None and prompt.label.strip() else source.stem
        return RunRecord(
            identifier=f"imported:{source.name}",
            label=label,
            result=result,
            source_description=source.name,
        )

    def _read_document(self, source: Path) -> dict:
        try:
            content = json.loads(source.read_text(encoding="utf-8-sig"))
        except OSError as error:
            raise RunImportError(f"Could not read the result file {source}: {error}") from error
        except ValueError as error:
            raise RunImportError(f"The result file is not valid JSON: {error}") from error
        if not isinstance(content, dict) or "scores" not in content:
            raise RunImportError(INVALID_DOCUMENT_MESSAGE)
        return content

    def _resolve_method(self, document: dict, scoring_methods: Sequence[ScoringMethod]) -> ScoringMethod:
        identifier = str(document.get("method", "unknown"))
        display_name = str(document.get("method_name", identifier))
        for method in scoring_methods:
            if method.identifier == identifier:
                return method
        return StoredScoringMethod(identifier, display_name)

    def _parse_prompt(self, document: dict) -> PromptSettings | None:
        if "prompt" not in document:
            return None
        try:
            return parse_prompt_payload(document.get("prompt"))
        except (InvalidPromptTemplateError, TypeError, ValueError) as error:
            raise RunImportError(f"Invalid prompt metadata in result file: {error}") from error

    def _parse_timestamp(self, value: object) -> datetime:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                pass
        return datetime.now()

    def _parse_score(self, position: int, entry: object) -> QuestionScore:
        if not isinstance(entry, dict):
            raise RunImportError(f"Row {position} of the exported result must be a JSON object.")
        identifier = entry.get("id")
        if identifier is None:
            raise RunImportError(f"Row {position} of the exported result is missing 'id'.")
        question = Question(
            identifier=str(identifier),
            text=str(entry.get("question", "")),
            expected_answer=str(entry.get("expected_answer", "")),
            relevant_context_ids=self._parse_relevant_context_ids(position, entry),
            relevant_passages=self._parse_relevant_passages(position, entry),
        )
        contexts = None
        if entry.get("contexts") is not None:
            try:
                contexts = parse_contexts(entry["contexts"])
            except ContextsFormatError as error:
                raise RunImportError(f"Row {position}: {error}") from error
        attempt_answers = None
        if isinstance(entry.get("attempt_answers"), list):
            attempt_answers = tuple(str(item) for item in entry["attempt_answers"])
        attempt_scores = None
        if isinstance(entry.get("attempt_scores"), list):
            attempt_scores = tuple(float(item) for item in entry["attempt_scores"])
        return QuestionScore(
            question=question,
            given_answer=str(entry.get("given_answer", "")),
            score=float(entry.get("score", 0.0)),
            response_seconds=float(entry.get("response_seconds", 0.0)),
            contexts=contexts,
            token_usage=parse_token_usage(entry.get("input_tokens"), entry.get("output_tokens")),
            attempt_answers=attempt_answers,
            attempt_scores=attempt_scores,
        )

    def _parse_relevant_context_ids(self, position: int, entry: dict) -> tuple[str, ...]:
        values = self._read_optional_list(position, entry, RELEVANT_CONTEXT_IDS_KEY)
        if any(isinstance(value, (bool, dict, list)) or value is None for value in values):
            raise RunImportError(
                f"Row {position}: '{RELEVANT_CONTEXT_IDS_KEY}' must be a list of text or numbers."
            )
        return tuple(str(value) for value in values)

    def _parse_relevant_passages(self, position: int, entry: dict) -> tuple[str, ...]:
        values = self._read_optional_list(position, entry, RELEVANT_PASSAGES_KEY)
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise RunImportError(
                f"Row {position}: '{RELEVANT_PASSAGES_KEY}' must be a list of non-empty text."
            )
        return tuple(values)

    def _read_optional_list(self, position: int, entry: dict, key: str) -> list:
        values = entry.get(key)
        if values is None:
            return []
        if not isinstance(values, list):
            raise RunImportError(f"Row {position}: '{key}' must be a list.")
        return values
