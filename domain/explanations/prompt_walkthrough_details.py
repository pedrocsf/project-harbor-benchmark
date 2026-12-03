from dataclasses import dataclass

from domain.scoring.prompt.constraint_adherence_scoring_method import ConstraintEvaluation
from domain.scoring.prompt.format_compliance_scoring_method import FormatEvaluation
from domain.scoring.prompt.output_consistency_scoring_method import ConsistencyEvaluation


@dataclass(frozen=True)
class FormatComplianceDetails:
    evaluation: FormatEvaluation
    score: float


@dataclass(frozen=True)
class ConstraintAdherenceDetails:
    evaluation: ConstraintEvaluation
    score: float


@dataclass(frozen=True)
class OutputConsistencyDetails:
    evaluation: ConsistencyEvaluation
    score: float


@dataclass(frozen=True)
class InstructionFollowingDetails:
    question: str
    given_answer: str
    criteria: tuple[str, ...]
    ratings: tuple[int, ...]
    maximum_rating: int
    score: float
