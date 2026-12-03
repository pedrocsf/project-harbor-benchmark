from datetime import datetime
from time import perf_counter

from domain.entities.evaluation_request import EvaluationRequest
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.prompt_settings import MINIMUM_RUNS_PER_QUESTION, PromptSettings
from domain.entities.question import Question
from domain.entities.question_score import QuestionScore
from domain.entities.rag_answer import RagAnswer
from domain.entities.token_usage import combine_token_usages
from domain.errors import DomainError, EvaluationCancelledError
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.gateways.rag_gateway import RagGateway
from domain.usecases.attempt_scoring import score_attempts
from domain.usecases.progress import CancellationCheck, ProgressListener, ignore_progress, never_cancelled

MISSING_RAG_GATEWAY_MESSAGE = "This build cannot call RAG endpoints."
MISSING_SETTINGS_MESSAGE = "The evaluation needs a model endpoint or a RAG endpoint."


class RunEvaluation:
    def __init__(self, language_model_gateway: LanguageModelGateway, rag_gateway: RagGateway | None = None):
        self._language_model_gateway = language_model_gateway
        self._rag_gateway = rag_gateway

    def execute(
        self,
        request: EvaluationRequest,
        on_progress: ProgressListener | None = None,
        is_cancelled: CancellationCheck | None = None,
    ) -> EvaluationResult:
        notify_progress = on_progress or ignore_progress
        was_cancelled = is_cancelled or never_cancelled
        self._check_request(request)
        prompt = self._active_prompt(request)

        scores = []
        for position, question in enumerate(request.questions, start=1):
            question_score = self._evaluate_question(request, question, prompt, was_cancelled)
            scores.append(question_score)
            notify_progress(position, len(request.questions))

        return EvaluationResult(tuple(scores), datetime.now(), request.method, prompt=prompt)

    def _evaluate_question(
        self,
        request: EvaluationRequest,
        question: Question,
        prompt: PromptSettings | None,
        was_cancelled: CancellationCheck,
    ) -> QuestionScore:
        runs = prompt.runs_per_question if prompt is not None else MINIMUM_RUNS_PER_QUESTION
        prompt_text = prompt.render_user_prompt(question.text) if prompt is not None else question.text
        attempts: list[RagAnswer] = []
        total_seconds = 0.0
        for _ in range(runs):
            if was_cancelled():
                raise EvaluationCancelledError()
            started_at = perf_counter()
            attempts.append(self._ask(request, prompt_text))
            total_seconds += perf_counter() - started_at
        first = attempts[0]
        attempt_answers = tuple(attempt.answer for attempt in attempts) if runs > MINIMUM_RUNS_PER_QUESTION else None
        score, attempt_scores = score_attempts(
            request.method, question, first.answer, first.contexts, attempt_answers
        )
        token_usage = combine_token_usages([attempt.token_usage for attempt in attempts])
        return QuestionScore(
            question=question,
            given_answer=first.answer,
            score=score,
            response_seconds=total_seconds,
            contexts=first.contexts,
            token_usage=token_usage,
            attempt_answers=attempt_answers,
            attempt_scores=attempt_scores,
        )

    def _active_prompt(self, request: EvaluationRequest) -> PromptSettings | None:
        if request.rag_settings is not None:
            return request.rag_settings.prompt
        if request.settings is not None:
            return request.settings.prompt
        return None

    def _check_request(self, request: EvaluationRequest) -> None:
        if request.rag_settings is not None and self._rag_gateway is None:
            raise DomainError(MISSING_RAG_GATEWAY_MESSAGE)
        if request.rag_settings is None and request.settings is None:
            raise DomainError(MISSING_SETTINGS_MESSAGE)

    def _ask(self, request: EvaluationRequest, prompt_text: str) -> RagAnswer:
        if request.rag_settings is not None:
            return self._rag_gateway.ask(request.rag_settings, prompt_text)
        ask_with_metadata = getattr(self._language_model_gateway, "ask_with_metadata", None)
        if callable(ask_with_metadata):
            response = ask_with_metadata(request.settings, prompt_text)
            return RagAnswer(response.text, None, response.token_usage)
        answer = self._language_model_gateway.ask(request.settings, prompt_text)
        return RagAnswer(answer, None)
