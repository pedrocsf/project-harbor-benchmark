from statistics import fmean, median

from domain.entities.evaluation_result import EvaluationResult
from domain.entities.question_score import QuestionScore
from domain.entities.run_history import (
    ComparisonStatus,
    QuestionComparisonRow,
    RunComparison,
    RunRecord,
)
from domain.errors import ComparisonError
from domain.scoring.sample_requirements import (
    REQUIREMENT_DESCRIPTIONS,
    available_requirements,
    missing_requirements,
)
from domain.scoring.scoring_method import ScoringMethod
from domain.usecases.attempt_scoring import score_attempts

TIE_TOLERANCE = 1e-6
NO_COMMON_QUESTIONS_MESSAGE = "The two runs have no question IDs in common to compare."
MISSING_REQUIREMENT_MESSAGE = "{name} cannot compare '{label}': {reason}"


class CompareRuns:
    def execute(
        self,
        baseline: RunRecord,
        candidate: RunRecord,
        method: ScoringMethod | None = None,
    ) -> RunComparison:
        chosen_method = method or candidate.result.method
        self._check_requirements(baseline, chosen_method)
        self._check_requirements(candidate, chosen_method)

        baseline_by_id = {score.question.identifier: score for score in baseline.result.scores}
        candidate_by_id = {score.question.identifier: score for score in candidate.result.scores}
        common_ids = [identifier for identifier in baseline_by_id if identifier in candidate_by_id]
        if not common_ids:
            raise ComparisonError(NO_COMMON_QUESTIONS_MESSAGE)

        rows = tuple(
            self._build_row(
                baseline_by_id[identifier],
                candidate_by_id[identifier],
                baseline.result,
                candidate.result,
                chosen_method,
            )
            for identifier in common_ids
        )
        baseline_scores = [row.baseline_score for row in rows]
        candidate_scores = [row.candidate_score for row in rows]
        baseline_avg = fmean(baseline_scores)
        candidate_avg = fmean(candidate_scores)
        baseline_med = median(baseline_scores)
        candidate_med = median(candidate_scores)
        latency_delta = fmean(row.candidate_seconds for row in rows) - fmean(row.baseline_seconds for row in rows)
        token_delta = self._token_delta(
            [baseline_by_id[identifier] for identifier in common_ids],
            [candidate_by_id[identifier] for identifier in common_ids],
        )
        unmatched_baseline = tuple(identifier for identifier in baseline_by_id if identifier not in candidate_by_id)
        unmatched_candidate = tuple(identifier for identifier in candidate_by_id if identifier not in baseline_by_id)

        return RunComparison(
            baseline=baseline,
            candidate=candidate,
            method=chosen_method,
            rows=rows,
            baseline_average=baseline_avg,
            candidate_average=candidate_avg,
            average_delta=candidate_avg - baseline_avg,
            baseline_median=baseline_med,
            candidate_median=candidate_med,
            median_delta=candidate_med - baseline_med,
            improved_count=sum(1 for row in rows if row.status is ComparisonStatus.IMPROVED),
            regressed_count=sum(1 for row in rows if row.status is ComparisonStatus.REGRESSED),
            tied_count=sum(1 for row in rows if row.status is ComparisonStatus.TIED),
            latency_delta_seconds=latency_delta,
            token_delta=token_delta,
            unmatched_baseline_ids=unmatched_baseline,
            unmatched_candidate_ids=unmatched_candidate,
        )

    def _check_requirements(self, record: RunRecord, method: ScoringMethod) -> None:
        if method.uses_language_model and record.result.method.identifier == method.identifier:
            return
        available = available_requirements(
            (score.question for score in record.result.scores),
            record.result.has_contexts,
            record.result.has_multiple_runs,
        )
        missing = missing_requirements(method.requirements, available)
        if missing:
            raise ComparisonError(
                MISSING_REQUIREMENT_MESSAGE.format(
                    name=method.display_name,
                    label=record.label,
                    reason=REQUIREMENT_DESCRIPTIONS[missing[0]],
                )
            )

    def _build_row(
        self,
        baseline_score: QuestionScore,
        candidate_score: QuestionScore,
        baseline_result: EvaluationResult,
        candidate_result: EvaluationResult,
        method: ScoringMethod,
    ) -> QuestionComparisonRow:
        score_a = self._score_for(baseline_score, baseline_result, method)
        score_b = self._score_for(candidate_score, candidate_result, method)
        delta = score_b - score_a
        return QuestionComparisonRow(
            question=baseline_score.question,
            baseline_answer=baseline_score.given_answer,
            candidate_answer=candidate_score.given_answer,
            baseline_score=score_a,
            candidate_score=score_b,
            score_delta=delta,
            status=_status_from_delta(delta),
            baseline_seconds=baseline_score.response_seconds,
            candidate_seconds=candidate_score.response_seconds,
        )

    def _score_for(self, entry: QuestionScore, result: EvaluationResult, method: ScoringMethod) -> float:
        if method.uses_language_model and result.method.identifier == method.identifier:
            return entry.score
        return score_attempts(
            method, entry.question, entry.given_answer, entry.contexts, entry.attempt_answers
        )[0]

    def _token_delta(
        self, baseline_scores: list[QuestionScore], candidate_scores: list[QuestionScore]
    ) -> float | None:
        baseline_totals = [
            score.token_usage.total_tokens
            for score in baseline_scores
            if score.token_usage is not None and score.token_usage.total_tokens is not None
        ]
        candidate_totals = [
            score.token_usage.total_tokens
            for score in candidate_scores
            if score.token_usage is not None and score.token_usage.total_tokens is not None
        ]
        if not baseline_totals or not candidate_totals:
            return None
        return fmean(candidate_totals) - fmean(baseline_totals)


def _status_from_delta(delta: float) -> ComparisonStatus:
    if delta > TIE_TOLERANCE:
        return ComparisonStatus.IMPROVED
    if delta < -TIE_TOLERANCE:
        return ComparisonStatus.REGRESSED
    return ComparisonStatus.TIED
