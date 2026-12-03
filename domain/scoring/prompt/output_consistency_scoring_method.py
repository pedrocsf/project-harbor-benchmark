from dataclasses import dataclass
from itertools import combinations
from statistics import fmean

from domain.entities.evaluation_sample import EvaluationSample
from domain.errors import DomainError
from domain.gateways.text_encoder import TextEncoder
from domain.scoring.embedding_scoring_method import EmbeddingScoringMethod
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.metric_parameters import ParameterChoice, ParameterKind, ParameterSpec
from domain.scoring.sample_requirements import MetricGroup, SampleRequirement
from domain.scoring.scoring_method import SampleScoringMethod, ScoreKind
from domain.scoring.token_f1_scoring_method import TokenF1ScoringMethod

TOKEN_F1_MODE = "token_f1"
EMBEDDING_MODE = "embedding"
EXACT_MATCH_MODE = "exact_match"
MISSING_RUNS_MESSAGE = (
    "Output consistency needs at least 2 runs per question for question {identifier}."
)
MISSING_ENCODER_MESSAGE = "Embedding comparison mode requires a text encoder."


@dataclass(frozen=True)
class PairwiseComparison:
    first_index: int
    second_index: int
    similarity: float


@dataclass(frozen=True)
class ConsistencyEvaluation:
    mode: str
    answers: tuple[str, ...]
    pairs: tuple[PairwiseComparison, ...]
    score: float


def evaluate_consistency(
    attempt_answers: tuple[str, ...], comparison_mode: str, text_encoder: TextEncoder | None = None
) -> ConsistencyEvaluation:
    scorer = _build_pair_scorer(comparison_mode, text_encoder)
    pairs = tuple(
        PairwiseComparison(first_index + 1, second_index + 1, scorer(first, second))
        for (first_index, first), (second_index, second) in combinations(enumerate(attempt_answers), 2)
    )
    score = fmean(pair.similarity for pair in pairs) if pairs else 1.0
    return ConsistencyEvaluation(comparison_mode, attempt_answers, pairs, score)


def _build_pair_scorer(comparison_mode: str, text_encoder: TextEncoder | None):
    if comparison_mode == EXACT_MATCH_MODE:
        method = ExactMatchScoringMethod()
        return method.score
    if comparison_mode == EMBEDDING_MODE:
        if text_encoder is None:
            raise DomainError(MISSING_ENCODER_MESSAGE)
        method = EmbeddingScoringMethod(text_encoder)
        return method.score
    method = TokenF1ScoringMethod()
    return method.score


class OutputConsistencyScoringMethod(SampleScoringMethod):
    identifier = "output_consistency"
    display_name = "Output consistency"
    column_header = "Consistency"
    score_kind = ScoreKind.CONTINUOUS
    metric_group = MetricGroup.PROMPT
    requirements = frozenset({SampleRequirement.MULTIPLE_RUNS})
    parameter_specs = (
        ParameterSpec(
            key="comparison_mode",
            label="Pairwise similarity",
            description="How each pair of repeated answers is compared for stability.",
            kind=ParameterKind.CHOICE,
            default=TOKEN_F1_MODE,
            choices=(
                ParameterChoice(TOKEN_F1_MODE, "Token F1"),
                ParameterChoice(EMBEDDING_MODE, "Embedding similarity"),
                ParameterChoice(EXACT_MATCH_MODE, "Exact match"),
            ),
        ),
    )

    def __init__(self, text_encoder: TextEncoder | None = None):
        self._text_encoder = text_encoder

    def prepare(self) -> None:
        if self._text_encoder is not None:
            self._text_encoder.prepare()

    def evaluate(self, sample: EvaluationSample) -> ConsistencyEvaluation:
        if not sample.attempt_answers or len(sample.attempt_answers) < 2:
            raise DomainError(MISSING_RUNS_MESSAGE.format(identifier=sample.question.identifier))
        return evaluate_consistency(
            sample.attempt_answers, str(self.parameter("comparison_mode")), self._text_encoder
        )

    def score_sample(self, sample: EvaluationSample) -> float:
        return self.evaluate(sample).score
