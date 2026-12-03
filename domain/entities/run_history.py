from dataclasses import dataclass
from enum import Enum

from domain.entities.evaluation_result import EvaluationResult
from domain.entities.question import Question
from domain.scoring.scoring_method import ScoringMethod


class ComparisonStatus(Enum):
    IMPROVED = "improved"
    REGRESSED = "regressed"
    TIED = "tied"


@dataclass(frozen=True)
class RunRecord:
    identifier: str
    label: str
    result: EvaluationResult
    source_description: str = ""


@dataclass(frozen=True)
class QuestionComparisonRow:
    question: Question
    baseline_answer: str
    candidate_answer: str
    baseline_score: float
    candidate_score: float
    score_delta: float
    status: ComparisonStatus
    baseline_seconds: float
    candidate_seconds: float


@dataclass(frozen=True)
class RunComparison:
    baseline: RunRecord
    candidate: RunRecord
    method: ScoringMethod
    rows: tuple[QuestionComparisonRow, ...]
    baseline_average: float
    candidate_average: float
    average_delta: float
    baseline_median: float
    candidate_median: float
    median_delta: float
    improved_count: int
    regressed_count: int
    tied_count: int
    latency_delta_seconds: float
    token_delta: float | None
    unmatched_baseline_ids: tuple[str, ...] = ()
    unmatched_candidate_ids: tuple[str, ...] = ()
