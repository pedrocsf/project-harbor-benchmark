from dataclasses import replace
import time

from domain.entities.prompt_optimization import (
    OptimizationCandidate,
    PromptOptimizationRequest,
    PromptOptimizationResult,
    build_optimized_label,
)
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.errors import EvaluationCancelledError
from domain.gateways.prompt_optimizer import PromptOptimizer
from domain.usecases.progress import CancellationCheck, ProgressListener

DEMO_STEP_DELAY_SECONDS = 0.08
DEMO_SEED_SCORE = 0.712
DEMO_CANDIDATE_STEPS = (
    (
        "Answer the question concisely using only verified facts. Avoid filler words and match the requested format.",
        "Question: {question}\nProvide a direct, concise answer.",
        0.818,
    ),
    (
        "You are a precise assistant. Answer directly in the same language as the question, citing exact values and avoiding unnecessary preamble.",
        "Question: {question}\nAnswer concisely with exact facts only.",
        0.894,
    ),
)


class DemoPromptOptimizer(PromptOptimizer):
    def __init__(self, step_delay_seconds: float = DEMO_STEP_DELAY_SECONDS):
        self._step_delay_seconds = step_delay_seconds

    def optimize(
        self,
        request: PromptOptimizationRequest,
        train_questions: tuple[Question, ...],
        validation_questions: tuple[Question, ...],
        on_progress: ProgressListener,
        is_cancelled: CancellationCheck,
    ) -> PromptOptimizationResult:
        total_calls = request.max_metric_calls
        candidates = [
            OptimizationCandidate(0, request.seed_prompt, DEMO_SEED_SCORE, 0),
        ]
        step_checkpoints = (
            max(1, total_calls // 3),
            max(2, (2 * total_calls) // 3),
            total_calls,
        )
        self._pause(is_cancelled)
        on_progress(step_checkpoints[0], total_calls)

        for offset, (system_text, template_text, score) in enumerate(DEMO_CANDIDATE_STEPS, start=1):
            self._pause(is_cancelled)
            prompt = PromptSettings(
                label=request.seed_prompt.label,
                system_prompt=system_text if request.optimize_system_prompt else request.seed_prompt.system_prompt,
                user_prompt_template=(
                    template_text if request.optimize_user_template else request.seed_prompt.user_prompt_template
                ),
                set_temperature=request.seed_prompt.set_temperature,
                temperature=request.seed_prompt.temperature,
                runs_per_question=request.seed_prompt.runs_per_question,
            )
            checkpoint = step_checkpoints[offset]
            candidates.append(OptimizationCandidate(offset, prompt, score, checkpoint))
            on_progress(checkpoint, total_calls)

        best = candidates[-1]
        best_prompt = replace(best.prompt, label=build_optimized_label(request.seed_prompt.label))
        return PromptOptimizationResult(
            seed_prompt=request.seed_prompt,
            best_prompt=best_prompt,
            seed_validation_score=candidates[0].validation_score,
            best_validation_score=best.validation_score,
            candidates=tuple(candidates),
            total_metric_calls=total_calls,
            train_count=len(train_questions),
            validation_count=len(validation_questions),
            method_name=request.method.display_name,
        )

    def _pause(self, is_cancelled: CancellationCheck) -> None:
        if is_cancelled():
            raise EvaluationCancelledError()
        if self._step_delay_seconds > 0:
            time.sleep(self._step_delay_seconds)
        if is_cancelled():
            raise EvaluationCancelledError()
