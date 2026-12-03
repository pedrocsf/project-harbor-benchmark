from dataclasses import dataclass
from datetime import datetime

from domain.entities.evaluation_metrics import EvaluationMetrics
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question_score import QuestionScore
from domain.scoring.scoring_method import ScoringMethod


@dataclass(frozen=True)
class EvaluationResult:
    scores: tuple[QuestionScore, ...]
    evaluated_at: datetime
    method: ScoringMethod
    prompt: PromptSettings | None = None

    @property
    def average_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(score.score for score in self.scores) / len(self.scores)

    @property
    def has_contexts(self) -> bool:
        return bool(self.scores) and all(score.contexts is not None for score in self.scores)

    @property
    def has_multiple_runs(self) -> bool:
        return bool(self.scores) and all(
            score.attempt_answers is not None and len(score.attempt_answers) > 1 for score in self.scores
        )

    @property
    def has_token_usage(self) -> bool:
        return any(score.token_usage is not None and score.token_usage.has_counts for score in self.scores)

    @property
    def metrics(self) -> EvaluationMetrics:
        answer_pairs = [(score.question.expected_answer, score.given_answer) for score in self.scores]
        return EvaluationMetrics.from_scores(self.scores, self.method.corpus_score(answer_pairs))
