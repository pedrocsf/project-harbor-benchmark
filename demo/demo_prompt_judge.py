from collections.abc import Mapping

from domain.scoring.prompt.instruction_following_scoring_method import InstructionFollowingScoringMethod


class DemoInstructionFollowingScoringMethod(InstructionFollowingScoringMethod):
    uses_language_model = False

    def __init__(self, pass_rates_by_answer: Mapping[str, tuple[float, ...]]):
        super().__init__(language_model_gateway=None)
        self._pass_rates_by_answer = dict(pass_rates_by_answer)

    def rate_criterion(self, question_text: str, given_answer: str, criterion: str) -> int:
        maximum_rating = int(self.parameter("rating_scale_max"))
        criteria = self.criteria_list()
        index = criteria.index(criterion) if criterion in criteria else 0
        rates = self._pass_rates_by_answer.get(given_answer, (1.0,))
        fraction = rates[index % len(rates)]
        return round(fraction * maximum_rating)
