from dataclasses import replace

from domain.entities.evaluation_result import EvaluationResult
from domain.scoring.scoring_method import ScoringMethod
from domain.usecases.attempt_scoring import score_attempts
from domain.usecases.progress import ProgressListener, ignore_progress


class RescoreResult:
    def execute(
        self,
        result: EvaluationResult,
        method: ScoringMethod,
        on_progress: ProgressListener | None = None,
    ) -> EvaluationResult:
        notify_progress = on_progress or ignore_progress
        rescored = []
        for position, score in enumerate(result.scores, start=1):
            new_value, attempt_scores = score_attempts(
                method, score.question, score.given_answer, score.contexts, score.attempt_answers
            )
            rescored.append(replace(score, score=new_value, attempt_scores=attempt_scores))
            notify_progress(position, len(result.scores))
        return EvaluationResult(tuple(rescored), result.evaluated_at, method, prompt=result.prompt)
