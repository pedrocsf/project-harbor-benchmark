from statistics import fmean

from domain.entities.evaluation_sample import EvaluationSample
from domain.errors import DomainError
from domain.explanations.metric_walkthrough import MetricWalkthrough
from domain.explanations.prompt_walkthrough_details import (
    ConstraintAdherenceDetails,
    FormatComplianceDetails,
    InstructionFollowingDetails,
    OutputConsistencyDetails,
)
from domain.scoring.prompt.constraint_adherence_scoring_method import ConstraintAdherenceScoringMethod
from domain.scoring.prompt.format_compliance_scoring_method import FormatComplianceScoringMethod
from domain.scoring.prompt.instruction_following_scoring_method import InstructionFollowingScoringMethod
from domain.scoring.prompt.output_consistency_scoring_method import OutputConsistencyScoringMethod
from domain.scoring.scoring_method import ScoringMethod

UNSUPPORTED_PROMPT_WALKTHROUGH_MESSAGE = "There is no prompt walkthrough for the metric {identifier!r}."


class UnsupportedPromptWalkthroughError(DomainError):
    pass


class BuildPromptWalkthrough:
    def supports(self, method: ScoringMethod) -> bool:
        return isinstance(
            method,
            (
                FormatComplianceScoringMethod,
                ConstraintAdherenceScoringMethod,
                OutputConsistencyScoringMethod,
                InstructionFollowingScoringMethod,
            ),
        )

    def execute(self, method: ScoringMethod, sample: EvaluationSample) -> MetricWalkthrough:
        details = self._details(method, sample)
        return MetricWalkthrough(
            method.identifier,
            sample.expected_answer,
            sample.given_answer,
            details.score,
            details,
            dict(method.parameters),
        )

    def _details(self, method: ScoringMethod, sample: EvaluationSample):
        if isinstance(method, FormatComplianceScoringMethod):
            evaluation = method.evaluate(sample.given_answer)
            return FormatComplianceDetails(evaluation, evaluation.score)
        if isinstance(method, ConstraintAdherenceScoringMethod):
            evaluation = method.evaluate(sample.given_answer)
            return ConstraintAdherenceDetails(evaluation, evaluation.score)
        if isinstance(method, OutputConsistencyScoringMethod):
            evaluation = method.evaluate(sample)
            return OutputConsistencyDetails(evaluation, evaluation.score)
        if isinstance(method, InstructionFollowingScoringMethod):
            return self._instruction_following(method, sample)
        raise UnsupportedPromptWalkthroughError(
            UNSUPPORTED_PROMPT_WALKTHROUGH_MESSAGE.format(identifier=method.identifier)
        )

    def _instruction_following(
        self, method: InstructionFollowingScoringMethod, sample: EvaluationSample
    ) -> InstructionFollowingDetails:
        criteria = method.criteria_list()
        maximum_rating = int(method.parameter("rating_scale_max"))
        if not sample.given_answer.strip():
            return InstructionFollowingDetails(
                sample.question_text,
                sample.given_answer,
                criteria,
                tuple(0 for _ in criteria),
                maximum_rating,
                0.0,
            )
        ratings = tuple(
            method.rate_criterion(sample.question_text, sample.given_answer, criterion)
            for criterion in criteria
        )
        score = fmean(rating / maximum_rating for rating in ratings) if ratings else 0.0
        return InstructionFollowingDetails(
            sample.question_text, sample.given_answer, criteria, ratings, maximum_rating, score
        )
