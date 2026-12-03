from dataclasses import dataclass
from string import Formatter

from domain.errors import InvalidPromptTemplateError

DEFAULT_USER_PROMPT_TEMPLATE = "{question}"
QUESTION_PLACEHOLDER = "question"
MINIMUM_TEMPERATURE = 0.0
MAXIMUM_TEMPERATURE = 2.0
MINIMUM_RUNS_PER_QUESTION = 1
MAXIMUM_RUNS_PER_QUESTION = 10
SAMPLE_QUESTION_TEXT = "What is the capital of France?"

MISSING_QUESTION_PLACEHOLDER_MESSAGE = "The user prompt template must contain {question}."
UNFORMATTABLE_USER_TEMPLATE_MESSAGE = "The user prompt template cannot be filled in: {reason}."
TEMPERATURE_OUT_OF_RANGE_MESSAGE = (
    f"Temperature must be between {MINIMUM_TEMPERATURE:.1f} and {MAXIMUM_TEMPERATURE:.1f}."
)
RUNS_OUT_OF_RANGE_MESSAGE = (
    f"Runs per question must be between {MINIMUM_RUNS_PER_QUESTION} and {MAXIMUM_RUNS_PER_QUESTION}."
)


@dataclass(frozen=True)
class PromptSettings:
    label: str = ""
    system_prompt: str = ""
    user_prompt_template: str = DEFAULT_USER_PROMPT_TEMPLATE
    set_temperature: bool = False
    temperature: float = MINIMUM_TEMPERATURE
    runs_per_question: int = MINIMUM_RUNS_PER_QUESTION

    def __post_init__(self) -> None:
        validate_prompt_settings(self)

    @property
    def has_system_prompt(self) -> bool:
        return bool(self.system_prompt.strip())

    @property
    def has_custom_template(self) -> bool:
        return self.user_prompt_template != DEFAULT_USER_PROMPT_TEMPLATE

    @property
    def is_default(self) -> bool:
        return (
            not self.label.strip()
            and not self.has_system_prompt
            and not self.has_custom_template
            and not self.set_temperature
            and self.runs_per_question == MINIMUM_RUNS_PER_QUESTION
        )

    @property
    def effective_temperature(self) -> float | None:
        if not self.set_temperature:
            return None
        return float(self.temperature)

    def render_user_prompt(self, question_text: str) -> str:
        return self.user_prompt_template.format(question=question_text)


def validate_prompt_settings(settings: PromptSettings) -> None:
    _validate_user_template(settings.user_prompt_template)
    if not (MINIMUM_TEMPERATURE <= settings.temperature <= MAXIMUM_TEMPERATURE):
        raise InvalidPromptTemplateError(TEMPERATURE_OUT_OF_RANGE_MESSAGE)
    if not (MINIMUM_RUNS_PER_QUESTION <= settings.runs_per_question <= MAXIMUM_RUNS_PER_QUESTION):
        raise InvalidPromptTemplateError(RUNS_OUT_OF_RANGE_MESSAGE)


def _validate_user_template(template: str) -> None:
    try:
        fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }
    except ValueError as error:
        raise InvalidPromptTemplateError(UNFORMATTABLE_USER_TEMPLATE_MESSAGE.format(reason=error)) from error
    if QUESTION_PLACEHOLDER not in fields:
        raise InvalidPromptTemplateError(MISSING_QUESTION_PLACEHOLDER_MESSAGE)
    try:
        template.format(question=SAMPLE_QUESTION_TEXT)
    except (KeyError, ValueError, IndexError) as error:
        raise InvalidPromptTemplateError(UNFORMATTABLE_USER_TEMPLATE_MESSAGE.format(reason=error)) from error
