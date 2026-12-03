from statistics import fmean

from domain.entities.evaluation_sample import EvaluationSample
from domain.entities.question import Question
from domain.entities.retrieved_context import RetrievedContext
from domain.scoring.sample_requirements import SampleRequirement
from domain.scoring.scoring_method import ScoringMethod


def score_attempts(
    method: ScoringMethod,
    question: Question,
    given_answer: str,
    contexts: tuple[RetrievedContext, ...] | None = None,
    attempt_answers: tuple[str, ...] | None = None,
) -> tuple[float, tuple[float, ...] | None]:
    if not attempt_answers or len(attempt_answers) <= 1:
        sample = EvaluationSample(question, given_answer, contexts, attempt_answers)
        return method.score_sample(sample), None
    if SampleRequirement.MULTIPLE_RUNS in method.requirements:
        sample = EvaluationSample(question, given_answer, contexts, attempt_answers)
        return method.score_sample(sample), None
    attempt_scores = tuple(
        method.score_sample(EvaluationSample(question, answer, contexts, attempt_answers))
        for answer in attempt_answers
    )
    return fmean(attempt_scores), attempt_scores
