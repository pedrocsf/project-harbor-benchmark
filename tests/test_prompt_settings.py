import pytest

from domain.entities.evaluation_metrics import EvaluationMetrics
from domain.entities.evaluation_request import EvaluationRequest
from domain.entities.evaluation_sample import EvaluationSample
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.question_score import QuestionScore
from domain.entities.token_usage import ModelResponse, TokenUsage
from domain.errors import InvalidPromptTemplateError
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.sample_requirements import SampleRequirement, available_requirements
from domain.scoring.scoring_method import SampleScoringMethod, ScoreKind
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.run_evaluation import RunEvaluation


class StubGateway(LanguageModelGateway):
    def __init__(self, responses: list[ModelResponse]):
        self._responses = list(responses)
        self.received_prompts: list[str] = []

    def ask(self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        self.received_prompts.append(question_text)
        return self._responses.pop(0)


class StubMultiRunMetric(SampleScoringMethod):
    identifier = "stub_multi"
    display_name = "Stub multi"
    column_header = "Multi"
    score_kind = ScoreKind.CONTINUOUS
    requirements = frozenset({SampleRequirement.MULTIPLE_RUNS})

    def score_sample(self, sample: EvaluationSample) -> float:
        return 1.0 if len(set(sample.attempt_answers or ())) == 1 else 0.5


def test_default_prompt_settings_are_valid_and_render_question():
    prompt = PromptSettings()

    assert prompt.is_default
    assert prompt.effective_temperature is None
    assert prompt.render_user_prompt("Hello?") == "Hello?"


def test_prompt_settings_reject_missing_question_placeholder():
    with pytest.raises(InvalidPromptTemplateError):
        PromptSettings(user_prompt_template="Answer briefly.")


def test_prompt_settings_reject_unknown_placeholder():
    with pytest.raises(InvalidPromptTemplateError):
        PromptSettings(user_prompt_template="Answer {question} in {language}.")


def test_prompt_settings_reject_out_of_range_temperature_and_runs():
    with pytest.raises(InvalidPromptTemplateError):
        PromptSettings(set_temperature=True, temperature=2.5)
    with pytest.raises(InvalidPromptTemplateError):
        PromptSettings(runs_per_question=0)
    with pytest.raises(InvalidPromptTemplateError):
        PromptSettings(runs_per_question=11)


def test_without_prompt_strips_prompt_from_language_model_settings():
    prompt = PromptSettings(label="v1", system_prompt="Be brief.")
    settings = LanguageModelSettings("http://localhost/v1/chat/completions", "key", "model", prompt)

    stripped = settings.without_prompt()

    assert stripped.prompt is None
    assert stripped.endpoint_url == settings.endpoint_url
    assert stripped.api_key == settings.api_key
    assert stripped.model_name == settings.model_name


def test_run_evaluation_renders_template_collects_tokens_and_averages_multiple_runs():
    prompt = PromptSettings(
        label="v1",
        system_prompt="Reply with one word.",
        user_prompt_template="Question: {question}\nAnswer:",
        runs_per_question=2,
    )
    gateway = StubGateway(
        [
            ModelResponse("Paris", TokenUsage(10, 2)),
            ModelResponse("Lyon", TokenUsage(10, 3)),
        ]
    )
    settings = LanguageModelSettings("http://localhost/v1/chat/completions", prompt=prompt)
    question = Question("1", "Capital of France?", "Paris")

    result = RunEvaluation(gateway).execute(EvaluationRequest(settings, (question,), ExactMatchScoringMethod()))

    assert gateway.received_prompts == [
        "Question: Capital of France?\nAnswer:",
        "Question: Capital of France?\nAnswer:",
    ]
    assert result.prompt == prompt
    assert result.has_multiple_runs
    assert result.has_token_usage
    assert result.scores[0].attempt_answers == ("Paris", "Lyon")
    assert result.scores[0].attempt_scores == (1.0, 0.0)
    assert result.scores[0].score == pytest.approx(0.5)
    assert result.scores[0].token_usage == TokenUsage(20, 5)
    metrics = result.metrics
    assert metrics.total_input_tokens == 20
    assert metrics.total_output_tokens == 5
    assert metrics.average_total_tokens == pytest.approx(25.0)
    assert metrics.runs_per_question == 2


def test_rescore_preserves_prompt_and_supports_multiple_runs_metric():
    prompt = PromptSettings(label="v2", runs_per_question=2)
    question = Question("1", "Capital?", "Paris")
    gateway = StubGateway([ModelResponse("Paris"), ModelResponse("Paris")])
    settings = LanguageModelSettings("http://localhost/v1/chat/completions", prompt=prompt)
    result = RunEvaluation(gateway).execute(EvaluationRequest(settings, (question,), ExactMatchScoringMethod()))

    rescored = RescoreResult().execute(result, StubMultiRunMetric())

    assert rescored.prompt == prompt
    assert rescored.scores[0].score == pytest.approx(1.0)
    assert rescored.scores[0].attempt_answers == ("Paris", "Paris")
    assert rescored.scores[0].attempt_scores is None


def test_available_requirements_reports_multiple_runs():
    question = Question("1", "Q", "A")
    available = available_requirements((question,), has_contexts=False, has_multiple_runs=True)

    assert SampleRequirement.MULTIPLE_RUNS in available


def test_evaluation_metrics_handles_missing_token_usage():
    score = QuestionScore(Question("1", "Q", "A"), "A", 1.0, 0.2)
    metrics = EvaluationMetrics.from_scores((score,))

    assert metrics.total_input_tokens is None
    assert metrics.total_output_tokens is None
    assert metrics.average_total_tokens is None
    assert metrics.runs_per_question == 1
