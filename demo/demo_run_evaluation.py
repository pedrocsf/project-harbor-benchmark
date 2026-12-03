from collections.abc import Mapping, Sequence
from datetime import datetime
from time import sleep

from demo.demo_data import DemoEntry
from demo.demo_rag_data import DemoRagEntry
from domain.entities.evaluation_request import EvaluationRequest
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.prompt_settings import MINIMUM_RUNS_PER_QUESTION, PromptSettings
from domain.entities.question_score import QuestionScore
from domain.entities.token_usage import TokenUsage
from domain.errors import EvaluationCancelledError
from domain.usecases.attempt_scoring import score_attempts
from domain.usecases.progress import CancellationCheck, ProgressListener, ignore_progress, never_cancelled

DEFAULT_STEP_SECONDS = 0.3


class DemoRunEvaluation:
    def __init__(
        self,
        entries: Sequence[DemoEntry],
        step_seconds: float = DEFAULT_STEP_SECONDS,
        rag_entries: Mapping[str, DemoRagEntry] | None = None,
        prompt_attempts: Mapping[str, tuple[str, ...]] | None = None,
        token_usages: Mapping[str, TokenUsage] | None = None,
    ):
        self._entries_by_identifier = {entry.identifier: entry for entry in entries}
        self._step_seconds = step_seconds
        self._rag_entries = rag_entries or {}
        self._prompt_attempts = prompt_attempts or {}
        self._token_usages = token_usages or {}

    def execute(
        self,
        request: EvaluationRequest,
        on_progress: ProgressListener | None = None,
        is_cancelled: CancellationCheck | None = None,
    ) -> EvaluationResult:
        notify_progress = on_progress or ignore_progress
        was_cancelled = is_cancelled or never_cancelled
        prompt = self._active_prompt(request)
        runs = prompt.runs_per_question if prompt is not None else MINIMUM_RUNS_PER_QUESTION

        scores = []
        for position, question in enumerate(request.questions, start=1):
            if was_cancelled():
                raise EvaluationCancelledError()
            sleep(self._step_seconds)
            entry = self._entries_by_identifier[question.identifier]
            contexts = self._contexts_for(request, question.identifier)
            attempt_answers = self._attempts_for(question.identifier, entry.given_answer, runs)
            score, attempt_scores = score_attempts(
                request.method, question, entry.given_answer, contexts, attempt_answers
            )
            token_usage = self._scaled_tokens(question.identifier, runs)
            scores.append(
                QuestionScore(
                    question=question,
                    given_answer=entry.given_answer,
                    score=score,
                    response_seconds=entry.response_seconds * runs,
                    contexts=contexts,
                    token_usage=token_usage,
                    attempt_answers=attempt_answers,
                    attempt_scores=attempt_scores,
                )
            )
            notify_progress(position, len(request.questions))

        return EvaluationResult(tuple(scores), datetime.now(), request.method, prompt=prompt)

    def _active_prompt(self, request: EvaluationRequest) -> PromptSettings | None:
        if request.rag_settings is not None:
            return request.rag_settings.prompt
        if request.settings is not None:
            return request.settings.prompt
        return None

    def _attempts_for(self, identifier: str, default_answer: str, runs: int) -> tuple[str, ...] | None:
        if runs <= MINIMUM_RUNS_PER_QUESTION:
            return None
        pool = self._prompt_attempts.get(identifier) or (default_answer,)
        return tuple(pool[index % len(pool)] for index in range(runs))

    def _scaled_tokens(self, identifier: str, runs: int) -> TokenUsage | None:
        base = self._token_usages.get(identifier)
        if base is None:
            return None
        return TokenUsage(
            input_tokens=None if base.input_tokens is None else base.input_tokens * runs,
            output_tokens=None if base.output_tokens is None else base.output_tokens * runs,
        )

    def _contexts_for(self, request: EvaluationRequest, identifier: str):
        if request.rag_settings is None:
            return None
        rag_entry = self._rag_entries.get(identifier)
        return rag_entry.contexts if rag_entry is not None else ()
