from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.core.result import GEPAResult

from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_optimization import (
    OptimizationCandidate,
    PromptOptimizationRequest,
    PromptOptimizationResult,
    build_optimized_label,
)
from domain.entities.prompt_settings import MINIMUM_RUNS_PER_QUESTION, PromptSettings
from domain.entities.question import Question
from domain.entities.rag_answer import RagAnswer
from domain.entities.rag_endpoint_settings import RagEndpointSettings
from domain.errors import EvaluationCancelledError, InvalidPromptTemplateError, PromptOptimizationError
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.gateways.prompt_optimizer import PromptOptimizer
from domain.gateways.rag_gateway import RagGateway
from domain.usecases.attempt_scoring import score_attempts
from domain.usecases.progress import CancellationCheck, ProgressListener

SYSTEM_PROMPT_KEY = "system_prompt"
USER_TEMPLATE_KEY = "user_prompt_template"
MISSING_RAG_GATEWAY_MESSAGE = "This build cannot optimize prompts against RAG endpoints."
MISSING_REFLECTION_SETTINGS_MESSAGE = "Reflection model settings are required for GEPA optimization."
NO_VALID_CANDIDATES_MESSAGE = "GEPA finished without producing any valid prompt candidate."
CONTEXT_SNIPPET_LIMIT = 240
MAX_FEEDBACK_CONTEXTS = 3
PERFECT_SCORE_THRESHOLD = 0.999


@dataclass(frozen=True)
class _QuestionTrace:
    question: Question
    given_answer: str
    score: float
    feedback: str


class _SilentLogger:
    def log(self, message: str) -> None:
        return None


class _CancellationStopper:
    def __init__(self, is_cancelled: CancellationCheck):
        self._is_cancelled = is_cancelled

    def __call__(self, gepa_state: Any) -> bool:
        return self._is_cancelled()


class _HarborGepaAdapter:
    propose_new_texts = None

    def __init__(
        self,
        request: PromptOptimizationRequest,
        language_model_gateway: LanguageModelGateway,
        rag_gateway: RagGateway | None,
        on_progress: ProgressListener,
        is_cancelled: CancellationCheck,
    ):
        self._request = request
        self._language_model_gateway = language_model_gateway
        self._rag_gateway = rag_gateway
        self._on_progress = on_progress
        self._is_cancelled = is_cancelled
        self._completed_calls = 0

    def evaluate(
        self,
        batch: list[Question],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[_QuestionTrace, str]:
        prompt_or_error = _candidate_to_prompt_or_error(self._request, candidate)
        if isinstance(prompt_or_error, str):
            return self._invalid_candidate_batch(batch, prompt_or_error, capture_traces)
        return self._evaluate_valid_batch(batch, prompt_or_error, capture_traces)

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[_QuestionTrace, str],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        traces = eval_batch.trajectories or []
        records = [
            {
                "Inputs": {
                    "question": trace.question.text,
                    "expected_answer": trace.question.expected_answer,
                },
                "Generated Outputs": trace.given_answer,
                "Feedback": trace.feedback,
            }
            for trace in traces
        ]
        return {component: records for component in components_to_update}

    def _invalid_candidate_batch(
        self,
        batch: list[Question],
        error_message: str,
        capture_traces: bool,
    ) -> EvaluationBatch[_QuestionTrace, str]:
        outputs = ["" for _ in batch]
        scores = [0.0 for _ in batch]
        self._advance_progress(len(batch))
        trajectories = (
            [
                _QuestionTrace(question, "", 0.0, f"Invalid prompt candidate: {error_message}")
                for question in batch
            ]
            if capture_traces
            else None
        )
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def _evaluate_valid_batch(
        self,
        batch: list[Question],
        prompt: PromptSettings,
        capture_traces: bool,
    ) -> EvaluationBatch[_QuestionTrace, str]:
        outputs: list[str] = []
        scores: list[float] = []
        trajectories: list[_QuestionTrace] | None = [] if capture_traces else None
        for question in batch:
            if self._is_cancelled():
                raise EvaluationCancelledError()
            answer, score = self._evaluate_question(question, prompt)
            outputs.append(answer.answer)
            scores.append(score)
            self._advance_progress(1)
            if trajectories is not None:
                feedback = _build_feedback(self._request.method.display_name, question, answer, score)
                trajectories.append(_QuestionTrace(question, answer.answer, score, feedback))
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def _evaluate_question(self, question: Question, prompt: PromptSettings) -> tuple[RagAnswer, float]:
        runs = prompt.runs_per_question
        rendered_question = prompt.render_user_prompt(question.text)
        attempts: list[RagAnswer] = []
        for _ in range(runs):
            if self._is_cancelled():
                raise EvaluationCancelledError()
            attempts.append(self._ask(prompt, rendered_question))
        first = attempts[0]
        attempt_answers = tuple(item.answer for item in attempts) if runs > MINIMUM_RUNS_PER_QUESTION else None
        score, _ = score_attempts(self._request.method, question, first.answer, first.contexts, attempt_answers)
        return first, float(score)

    def _ask(self, prompt: PromptSettings, prompt_text: str) -> RagAnswer:
        if self._request.rag_settings is not None:
            rag_settings = replace(self._request.rag_settings, prompt=prompt)
            return self._rag_gateway.ask(rag_settings, prompt_text)
        settings = replace(self._request.target_settings, prompt=prompt)
        ask_with_metadata = getattr(self._language_model_gateway, "ask_with_metadata", None)
        if callable(ask_with_metadata):
            response = ask_with_metadata(settings, prompt_text)
            return RagAnswer(response.text, None, response.token_usage)
        return RagAnswer(self._language_model_gateway.ask(settings, prompt_text), None)

    def _advance_progress(self, count: int) -> None:
        self._completed_calls += count
        total = max(self._request.max_metric_calls, 1)
        self._on_progress(min(self._completed_calls, total), total)


class GepaPromptOptimizer(PromptOptimizer):
    def __init__(
        self,
        language_model_gateway: LanguageModelGateway,
        rag_gateway: RagGateway | None = None,
    ):
        self._language_model_gateway = language_model_gateway
        self._rag_gateway = rag_gateway

    def optimize(
        self,
        request: PromptOptimizationRequest,
        train_questions: tuple[Question, ...],
        validation_questions: tuple[Question, ...],
        on_progress: ProgressListener,
        is_cancelled: CancellationCheck,
    ) -> PromptOptimizationResult:
        if request.rag_settings is not None and self._rag_gateway is None:
            raise PromptOptimizationError(MISSING_RAG_GATEWAY_MESSAGE)
        if request.reflection_settings is None:
            raise PromptOptimizationError(MISSING_REFLECTION_SETTINGS_MESSAGE)
        seed_candidate = _build_seed_candidate(request)
        adapter = _HarborGepaAdapter(
            request, self._language_model_gateway, self._rag_gateway, on_progress, is_cancelled
        )
        reflection_lm = self._build_reflection_callable(request.reflection_settings, is_cancelled)
        gepa_result = gepa.optimize(
            seed_candidate=seed_candidate,
            trainset=list(train_questions),
            valset=list(validation_questions),
            adapter=adapter,
            reflection_lm=reflection_lm,
            max_metric_calls=request.max_metric_calls,
            reflection_minibatch_size=request.reflection_minibatch_size,
            stop_callbacks=_CancellationStopper(is_cancelled),
            logger=_SilentLogger(),
            display_progress_bar=False,
            seed=request.seed,
            raise_on_exception=True,
        )
        if is_cancelled():
            raise EvaluationCancelledError()
        return _build_optimization_result(request, gepa_result, len(train_questions), len(validation_questions))

    def _build_reflection_callable(
        self,
        reflection_settings: LanguageModelSettings,
        is_cancelled: CancellationCheck,
    ):
        clean_settings = reflection_settings.without_prompt()

        def call_reflection(prompt: str | list[dict[str, Any]]) -> str:
            if is_cancelled():
                raise EvaluationCancelledError()
            prompt_text = _coerce_reflection_prompt(prompt)
            return self._language_model_gateway.ask(clean_settings, prompt_text)

        return call_reflection


def _build_seed_candidate(request: PromptOptimizationRequest) -> dict[str, str]:
    candidate: dict[str, str] = {}
    if request.optimize_system_prompt:
        candidate[SYSTEM_PROMPT_KEY] = request.seed_prompt.system_prompt
    if request.optimize_user_template:
        candidate[USER_TEMPLATE_KEY] = request.seed_prompt.user_prompt_template
    return candidate


def _candidate_to_prompt_or_error(
    request: PromptOptimizationRequest, candidate: Mapping[str, str]
) -> PromptSettings | str:
    system_prompt = (
        candidate[SYSTEM_PROMPT_KEY].strip()
        if request.optimize_system_prompt and SYSTEM_PROMPT_KEY in candidate
        else request.seed_prompt.system_prompt
    )
    user_template = (
        candidate[USER_TEMPLATE_KEY]
        if request.optimize_user_template and USER_TEMPLATE_KEY in candidate
        else request.seed_prompt.user_prompt_template
    )
    try:
        return PromptSettings(
            label=request.seed_prompt.label,
            system_prompt=system_prompt,
            user_prompt_template=user_template,
            set_temperature=request.seed_prompt.set_temperature,
            temperature=request.seed_prompt.temperature,
            runs_per_question=request.seed_prompt.runs_per_question,
        )
    except InvalidPromptTemplateError as error:
        return str(error)


def _coerce_reflection_prompt(prompt: str | list[dict[str, Any]]) -> str:
    if isinstance(prompt, str):
        return prompt
    parts = [str(message.get("content", "")) for message in prompt if isinstance(message, Mapping)]
    return "\n\n".join(part for part in parts if part)


def _build_feedback(method_name: str, question: Question, answer: RagAnswer, score: float) -> str:
    lines = [f"Metric ({method_name}) score: {score:.3f} (scale 0.0 to 1.0)."]
    if not answer.answer.strip():
        lines.append("The model returned an empty answer.")
    elif score >= PERFECT_SCORE_THRESHOLD:
        lines.append("The answer achieved a top score for this example.")
    else:
        lines.append(f"Expected answer: {question.expected_answer}")
        lines.append("Improve the prompt so the answer matches the expected content and formatting more closely.")
    if answer.contexts:
        snippets = [
            context.text[:CONTEXT_SNIPPET_LIMIT] for context in answer.contexts[:MAX_FEEDBACK_CONTEXTS]
        ]
        lines.append("Retrieved contexts: " + " | ".join(snippets))
    return " ".join(lines)


def _build_optimization_result(
    request: PromptOptimizationRequest,
    gepa_result: GEPAResult[Any, Any],
    train_count: int,
    validation_count: int,
) -> PromptOptimizationResult:
    candidates: list[OptimizationCandidate] = []
    for index, raw_candidate in enumerate(gepa_result.candidates):
        prompt_or_error = _candidate_to_prompt_or_error(request, raw_candidate)
        if isinstance(prompt_or_error, str):
            continue
        score = float(gepa_result.val_aggregate_scores[index])
        discovery = int(gepa_result.discovery_eval_counts[index])
        candidates.append(OptimizationCandidate(index, prompt_or_error, score, discovery))
    if not candidates:
        raise PromptOptimizationError(NO_VALID_CANDIDATES_MESSAGE)
    seed_score = candidates[0].validation_score
    best = max(candidates, key=lambda item: item.validation_score)
    best_prompt = replace(best.prompt, label=build_optimized_label(request.seed_prompt.label))
    total_calls = int(gepa_result.total_metric_calls or 0)
    return PromptOptimizationResult(
        seed_prompt=request.seed_prompt,
        best_prompt=best_prompt,
        seed_validation_score=seed_score,
        best_validation_score=best.validation_score,
        candidates=tuple(candidates),
        total_metric_calls=total_calls,
        train_count=train_count,
        validation_count=validation_count,
        method_name=request.method.display_name,
    )
