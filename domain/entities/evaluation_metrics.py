from dataclasses import dataclass
from statistics import fmean, median

from domain.entities.question_score import QuestionScore

PERFECT_SCORE = 1.0
PERFECT_SCORE_TOLERANCE = 1e-9
SINGLE_RUN_COUNT = 1


def _token_totals(scores: tuple[QuestionScore, ...]) -> tuple[int | None, int | None, float | None]:
    usages = [score.token_usage for score in scores if score.token_usage is not None and score.token_usage.has_counts]
    if not usages:
        return None, None, None
    input_counts = [usage.input_tokens for usage in usages if usage.input_tokens is not None]
    output_counts = [usage.output_tokens for usage in usages if usage.output_tokens is not None]
    total_input = sum(input_counts) if input_counts else None
    total_output = sum(output_counts) if output_counts else None
    total_counts = [usage.total_tokens for usage in usages if usage.total_tokens is not None]
    average_total = fmean(total_counts) if total_counts else None
    return total_input, total_output, average_total


def _runs_per_question(scores: tuple[QuestionScore, ...]) -> int:
    attempt_counts = [len(score.attempt_answers) for score in scores if score.attempt_answers]
    if not attempt_counts:
        return SINGLE_RUN_COUNT
    return max(attempt_counts)


@dataclass(frozen=True)
class EvaluationMetrics:
    question_count: int
    average_score: float
    median_score: float
    highest: QuestionScore
    lowest: QuestionScore
    correct_count: int
    corpus_score: float | None
    average_response_seconds: float
    fastest_response_seconds: float
    slowest_response_seconds: float
    total_response_seconds: float
    empty_answer_count: int
    average_answer_length: float
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    average_total_tokens: float | None = None
    runs_per_question: int = SINGLE_RUN_COUNT

    @classmethod
    def from_scores(cls, scores: tuple[QuestionScore, ...], corpus_score: float | None = None) -> "EvaluationMetrics":
        if not scores:
            raise ValueError("Metrics require at least one score.")
        response_times = [score.response_seconds for score in scores]
        total_input, total_output, average_total = _token_totals(scores)
        return cls(
            question_count=len(scores),
            average_score=fmean(score.score for score in scores),
            median_score=median(score.score for score in scores),
            highest=max(scores, key=lambda score: score.score),
            lowest=min(scores, key=lambda score: score.score),
            correct_count=sum(1 for score in scores if score.score >= PERFECT_SCORE - PERFECT_SCORE_TOLERANCE),
            corpus_score=corpus_score,
            average_response_seconds=fmean(response_times),
            fastest_response_seconds=min(response_times),
            slowest_response_seconds=max(response_times),
            total_response_seconds=sum(response_times),
            empty_answer_count=sum(1 for score in scores if not score.given_answer.strip()),
            average_answer_length=fmean(len(score.given_answer) for score in scores),
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            average_total_tokens=average_total,
            runs_per_question=_runs_per_question(scores),
        )
