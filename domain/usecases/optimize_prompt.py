from dataclasses import replace

from domain.entities.prompt_optimization import (
    MAXIMUM_MAX_METRIC_CALLS,
    MAXIMUM_MINIBATCH_SIZE,
    MAXIMUM_TRAIN_RATIO,
    MINIMUM_MAX_METRIC_CALLS,
    MINIMUM_MINIBATCH_SIZE,
    MINIMUM_OPTIMIZATION_QUESTIONS,
    MINIMUM_TRAIN_RATIO,
    PromptOptimizationRequest,
    PromptOptimizationResult,
    split_optimization_questions,
)
from domain.errors import PromptOptimizationError
from domain.gateways.prompt_optimizer import PromptOptimizer
from domain.usecases.progress import CancellationCheck, ProgressListener, ignore_progress, never_cancelled

TOO_FEW_QUESTIONS_MESSAGE = (
    f"Prompt optimization needs at least {MINIMUM_OPTIMIZATION_QUESTIONS} questions to split train and validation sets."
)
NO_COMPONENT_SELECTED_MESSAGE = "Select at least one prompt component to optimize."
MISSING_TARGET_MESSAGE = "Prompt optimization needs a model endpoint or a RAG endpoint."
MISSING_REFLECTION_MODEL_MESSAGE = (
    "Prompt optimization needs a reflection model URL (fill in the model/judge URL or the reflection model URL)."
)
INVALID_MAX_CALLS_MESSAGE = (
    f"Max metric calls must be between {MINIMUM_MAX_METRIC_CALLS} and {MAXIMUM_MAX_METRIC_CALLS}."
)
INVALID_TRAIN_RATIO_MESSAGE = (
    f"Train split must be between {int(MINIMUM_TRAIN_RATIO * 100)}% and {int(MAXIMUM_TRAIN_RATIO * 100)}%."
)
INVALID_MINIBATCH_MESSAGE = (
    f"Minibatch size must be between {MINIMUM_MINIBATCH_SIZE} and {MAXIMUM_MINIBATCH_SIZE}."
)


class OptimizePrompt:
    def __init__(self, optimizer: PromptOptimizer):
        self._optimizer = optimizer

    def execute(
        self,
        request: PromptOptimizationRequest,
        on_progress: ProgressListener | None = None,
        is_cancelled: CancellationCheck | None = None,
    ) -> PromptOptimizationResult:
        notify_progress = on_progress or ignore_progress
        was_cancelled = is_cancelled or never_cancelled
        validated_request = self._validate_and_normalize(request)
        train_questions, validation_questions = split_optimization_questions(
            validated_request.questions, validated_request.train_ratio, validated_request.seed
        )
        effective_minibatch = min(validated_request.reflection_minibatch_size, len(train_questions))
        normalized = replace(validated_request, reflection_minibatch_size=effective_minibatch)
        return self._optimizer.optimize(
            normalized, train_questions, validation_questions, notify_progress, was_cancelled
        )

    def _validate_and_normalize(self, request: PromptOptimizationRequest) -> PromptOptimizationRequest:
        if len(request.questions) < MINIMUM_OPTIMIZATION_QUESTIONS:
            raise PromptOptimizationError(TOO_FEW_QUESTIONS_MESSAGE)
        if not request.optimize_system_prompt and not request.optimize_user_template:
            raise PromptOptimizationError(NO_COMPONENT_SELECTED_MESSAGE)
        if request.target_settings is None and request.rag_settings is None:
            raise PromptOptimizationError(MISSING_TARGET_MESSAGE)
        reflection = request.reflection_settings or request.target_settings
        if reflection is None:
            raise PromptOptimizationError(MISSING_REFLECTION_MODEL_MESSAGE)
        if not (MINIMUM_MAX_METRIC_CALLS <= request.max_metric_calls <= MAXIMUM_MAX_METRIC_CALLS):
            raise PromptOptimizationError(INVALID_MAX_CALLS_MESSAGE)
        if not (MINIMUM_TRAIN_RATIO <= request.train_ratio <= MAXIMUM_TRAIN_RATIO):
            raise PromptOptimizationError(INVALID_TRAIN_RATIO_MESSAGE)
        if not (MINIMUM_MINIBATCH_SIZE <= request.reflection_minibatch_size <= MAXIMUM_MINIBATCH_SIZE):
            raise PromptOptimizationError(INVALID_MINIBATCH_MESSAGE)
        return replace(request, reflection_settings=reflection.without_prompt())
