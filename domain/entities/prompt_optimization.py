from collections.abc import Sequence
from dataclasses import dataclass
import random

from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.rag_endpoint_settings import RagEndpointSettings
from domain.scoring.scoring_method import ScoringMethod

MINIMUM_OPTIMIZATION_QUESTIONS = 2
DEFAULT_MAX_METRIC_CALLS = 24
MINIMUM_MAX_METRIC_CALLS = 4
MAXIMUM_MAX_METRIC_CALLS = 500
DEFAULT_TRAIN_RATIO = 0.6
MINIMUM_TRAIN_RATIO = 0.2
MAXIMUM_TRAIN_RATIO = 0.9
DEFAULT_MINIBATCH_SIZE = 3
MINIMUM_MINIBATCH_SIZE = 1
MAXIMUM_MINIBATCH_SIZE = 20
IMPROVEMENT_TOLERANCE = 1e-6
OPTIMIZED_PROMPT_SUFFIX = " (GEPA)"
DEFAULT_OPTIMIZED_PROMPT_LABEL = "GEPA optimized"


@dataclass(frozen=True)
class PromptOptimizationRequest:
    questions: tuple[Question, ...]
    seed_prompt: PromptSettings
    method: ScoringMethod
    target_settings: LanguageModelSettings | None = None
    rag_settings: RagEndpointSettings | None = None
    reflection_settings: LanguageModelSettings | None = None
    optimize_system_prompt: bool = True
    optimize_user_template: bool = False
    max_metric_calls: int = DEFAULT_MAX_METRIC_CALLS
    train_ratio: float = DEFAULT_TRAIN_RATIO
    reflection_minibatch_size: int = DEFAULT_MINIBATCH_SIZE
    seed: int = 0


@dataclass(frozen=True)
class OptimizationCandidate:
    index: int
    prompt: PromptSettings
    validation_score: float
    discovery_eval_count: int


@dataclass(frozen=True)
class PromptOptimizationResult:
    seed_prompt: PromptSettings
    best_prompt: PromptSettings
    seed_validation_score: float
    best_validation_score: float
    candidates: tuple[OptimizationCandidate, ...]
    total_metric_calls: int
    train_count: int
    validation_count: int
    method_name: str

    @property
    def score_delta(self) -> float:
        return self.best_validation_score - self.seed_validation_score

    @property
    def improved(self) -> bool:
        return self.score_delta > IMPROVEMENT_TOLERANCE

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


def build_optimized_label(seed_label: str) -> str:
    cleaned = seed_label.strip()
    if not cleaned:
        return DEFAULT_OPTIMIZED_PROMPT_LABEL
    if cleaned.endswith(OPTIMIZED_PROMPT_SUFFIX):
        return cleaned
    return f"{cleaned}{OPTIMIZED_PROMPT_SUFFIX}"


def split_optimization_questions(
    questions: Sequence[Question], train_ratio: float, seed: int
) -> tuple[tuple[Question, ...], tuple[Question, ...]]:
    ordered = list(questions)
    random.Random(seed).shuffle(ordered)
    train_size = int(round(len(ordered) * train_ratio))
    train_size = max(1, min(len(ordered) - 1, train_size))
    return tuple(ordered[:train_size]), tuple(ordered[train_size:])
