from abc import ABC, abstractmethod

from domain.entities.prompt_optimization import PromptOptimizationRequest, PromptOptimizationResult
from domain.entities.question import Question
from domain.usecases.progress import CancellationCheck, ProgressListener


class PromptOptimizer(ABC):
    @abstractmethod
    def optimize(
        self,
        request: PromptOptimizationRequest,
        train_questions: tuple[Question, ...],
        validation_questions: tuple[Question, ...],
        on_progress: ProgressListener,
        is_cancelled: CancellationCheck,
    ) -> PromptOptimizationResult:
        raise NotImplementedError
