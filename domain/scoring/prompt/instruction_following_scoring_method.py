from statistics import fmean

from domain.entities.evaluation_sample import EvaluationSample
from domain.errors import JudgeResponseError
from domain.scoring.llm_judge_scoring_method import (
    SET_TEMPERATURE_SPEC,
    TEMPERATURE_SPEC,
    find_rating,
)
from domain.scoring.metric_parameters import (
    InvalidParameterError,
    ParameterKind,
    ParameterSpec,
    ParameterValues,
)
from domain.scoring.rag.language_model_metric import LanguageModelSampleMethod, parse_listed_lines
from domain.scoring.sample_requirements import MetricGroup
from domain.scoring.scoring_method import ScoreKind

DEFAULT_CRITERIA = (
    "Directly answers the question\n"
    "Is concise and clear\n"
    "Avoids unsupported filler or hedging"
)
DEFAULT_RATING_SCALE = 1
MINIMUM_RATING_SCALE = 1
MAXIMUM_RATING_SCALE = 10
EMPTY_CRITERIA_MESSAGE = "Provide at least one instruction criterion (one per line)."
UNREADABLE_CRITERION_RATING_MESSAGE = (
    "The instruction-following judge did not return a rating from 0 to {maximum_rating}: {reply!r}"
)

INSTRUCTION_FOLLOWING_PROMPT_TEMPLATE = """Rate how well the answer follows the instruction criterion below.
Use an integer from 0 (does not follow) to {maximum_rating} (fully follows).

Question:
{question}

Answer:
{given_answer}

Criterion:
{criterion}

Reply with the integer only."""


def parse_criteria(raw: str) -> tuple[str, ...]:
    return parse_listed_lines(raw)


class InstructionFollowingScoringMethod(LanguageModelSampleMethod):
    identifier = "instruction_following"
    display_name = "Instruction following"
    column_header = "Instructions"
    score_kind = ScoreKind.CONTINUOUS
    metric_group = MetricGroup.PROMPT
    template_placeholders = {
        "prompt_template": ("question", "given_answer", "criterion", "maximum_rating"),
    }
    parameter_specs = (
        ParameterSpec(
            key="criteria",
            label="Instruction criteria",
            description="Rubric rules to check, one per line. Each criterion is graded independently and averaged.",
            kind=ParameterKind.TEXT,
            default=DEFAULT_CRITERIA,
        ),
        ParameterSpec(
            key="rating_scale_max",
            label="Rating scale maximum",
            description="Highest integer the judge can give per criterion (1 = pass/fail).",
            kind=ParameterKind.INTEGER,
            default=DEFAULT_RATING_SCALE,
            minimum=MINIMUM_RATING_SCALE,
            maximum=MAXIMUM_RATING_SCALE,
        ),
        ParameterSpec(
            key="prompt_template",
            label="Judge prompt",
            description="Prompt sent to the judge for each criterion. Must contain {question}, {given_answer}, {criterion} and {maximum_rating}.",
            kind=ParameterKind.TEXT,
            default=INSTRUCTION_FOLLOWING_PROMPT_TEMPLATE,
        ),
        SET_TEMPERATURE_SPEC,
        TEMPERATURE_SPEC,
    )

    def _check_parameters(self, values: ParameterValues) -> None:
        super()._check_parameters(values)
        if not parse_criteria(str(values["criteria"])):
            raise InvalidParameterError(EMPTY_CRITERIA_MESSAGE)

    def criteria_list(self) -> tuple[str, ...]:
        return parse_criteria(str(self.parameter("criteria")))

    def judge_calls_per_question(self) -> int | None:
        return len(self.criteria_list())

    def rate_criterion(self, question_text: str, given_answer: str, criterion: str) -> int:
        maximum_rating = int(self.parameter("rating_scale_max"))
        prompt = str(self.parameter("prompt_template")).format(
            question=question_text,
            given_answer=given_answer,
            criterion=criterion,
            maximum_rating=maximum_rating,
        )
        reply = self.ask_judge(prompt)
        match = find_rating(reply, maximum_rating)
        if match is None:
            raise JudgeResponseError(
                UNREADABLE_CRITERION_RATING_MESSAGE.format(maximum_rating=maximum_rating, reply=reply)
            )
        return int(match.group())

    def score_sample(self, sample: EvaluationSample) -> float:
        if not sample.given_answer.strip():
            return 0.0
        maximum_rating = int(self.parameter("rating_scale_max"))
        criteria = self.criteria_list()
        ratings = [
            self.rate_criterion(sample.question_text, sample.given_answer, criterion)
            for criterion in criteria
        ]
        return fmean(rating / maximum_rating for rating in ratings)
