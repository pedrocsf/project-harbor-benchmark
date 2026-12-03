import pytest

from domain.entities.evaluation_sample import EvaluationSample
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.question import Question
from domain.errors import DomainError, JudgeResponseError
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.gateways.text_encoder import TextEncoder
from domain.scoring.metric_parameters import InvalidParameterError
from domain.scoring.prompt.constraint_adherence_scoring_method import ConstraintAdherenceScoringMethod
from domain.scoring.prompt.format_compliance_scoring_method import FormatComplianceScoringMethod
from domain.scoring.prompt.instruction_following_scoring_method import InstructionFollowingScoringMethod
from domain.scoring.prompt.output_consistency_scoring_method import OutputConsistencyScoringMethod
from domain.scoring.sample_requirements import MetricGroup, SampleRequirement


class FakeTextEncoder(TextEncoder):
    def __init__(self, vectors: dict[str, tuple[float, ...]]):
        self._vectors = vectors

    def prepare(self) -> None:
        return None

    def encode(self, texts):
        return [self._vectors[text] for text in texts]


class FakeJudgeGateway(LanguageModelGateway):
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.prompts: list[str] = []

    def ask(self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None) -> str:
        self.prompts.append(question_text)
        return self._replies.pop(0)


def test_format_compliance_validates_json_and_strips_code_fences():
    method = FormatComplianceScoringMethod()

    assert method.metric_group is MetricGroup.PROMPT
    assert method.score("", '{"answer": "Paris"}') == 1.0
    assert method.score("", '```json\n{"answer": "Paris"}\n```') == 1.0
    assert method.score("", "Paris") == 0.0

    method.update_parameters({"strip_code_fences": False})
    assert method.score("", '```json\n{"answer": "Paris"}\n```') == 0.0


def test_format_compliance_scores_json_keys_fraction():
    method = FormatComplianceScoringMethod()
    method.update_parameters({"check_mode": "json_keys", "required_keys": "city, country, population"})

    assert method.score("", '{"city": "Paris", "country": "France"}') == pytest.approx(2 / 3)
    assert method.score("", '["not", "an", "object"]') == 0.0


def test_format_compliance_regex_and_markdown_list():
    method = FormatComplianceScoringMethod()
    method.update_parameters({"check_mode": "regex", "regex_pattern": r"^Answer:\s+\d+$"})

    assert method.score("", "Answer: 42") == 1.0
    assert method.score("", "Forty two") == 0.0

    with pytest.raises(InvalidParameterError):
        method.update_parameters({"regex_pattern": "[unclosed"})

    method.update_parameters({"check_mode": "markdown_list", "regex_pattern": ".+"})
    assert method.score("", "- First\n- Second\nPlain line") == pytest.approx(2 / 3)


def test_constraint_adherence_checks_length_and_terms():
    method = ConstraintAdherenceScoringMethod()
    method.update_parameters(
        {
            "min_words": 2,
            "max_words": 6,
            "max_characters": 40,
            "required_terms": "Paris, France",
            "forbidden_terms": "sorry, AI",
        }
    )

    assert method.score("", "Paris is in France.") == 1.0
    assert method.score("", "Sorry, Paris is in France.") == pytest.approx(6 / 7)
    assert method.score("", "Lyon") == pytest.approx(4 / 7)


def test_constraint_adherence_rejects_inverted_word_range():
    method = ConstraintAdherenceScoringMethod()

    with pytest.raises(InvalidParameterError):
        method.update_parameters({"min_words": 10, "max_words": 5})


def test_constraint_adherence_defaults_to_non_empty_check():
    method = ConstraintAdherenceScoringMethod()

    assert method.score("", "Hello") == 1.0
    assert method.score("", "   ") == 0.0


def test_output_consistency_scores_pairwise_similarity():
    question = Question("1", "Capital?", "Paris")
    method = OutputConsistencyScoringMethod()

    assert SampleRequirement.MULTIPLE_RUNS in method.requirements
    identical = EvaluationSample(question, "Paris", attempt_answers=("Paris", "Paris", "Paris"))
    mixed = EvaluationSample(question, "Paris", attempt_answers=("Paris", "Paris", "Lyon"))

    assert method.score_sample(identical) == pytest.approx(1.0)
    assert method.score_sample(mixed) == pytest.approx(1 / 3)

    method.update_parameters({"comparison_mode": "exact_match"})
    assert method.score_sample(mixed) == pytest.approx(1 / 3)


def test_output_consistency_supports_embedding_mode_and_requires_multiple_runs():
    question = Question("1", "Capital?", "Paris")
    encoder = FakeTextEncoder({"Paris": (1.0, 0.0), "Paris city": (0.8, 0.6)})
    method = OutputConsistencyScoringMethod(encoder)
    method.update_parameters({"comparison_mode": "embedding"})

    sample = EvaluationSample(question, "Paris", attempt_answers=("Paris", "Paris city"))
    assert method.score_sample(sample) == pytest.approx(0.8)

    with pytest.raises(DomainError):
        method.score_sample(EvaluationSample(question, "Paris"))


def test_instruction_following_grades_each_criterion_and_averages():
    gateway = FakeJudgeGateway(["1", "0", "1"])
    method = InstructionFollowingScoringMethod(gateway)
    method.configure(LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions"))
    sample = EvaluationSample(Question("1", "Capital?", "Paris"), "Paris is the capital.")

    score = method.score_sample(sample)

    assert score == pytest.approx(2 / 3)
    assert len(gateway.prompts) == 3
    assert method.judge_calls_per_question() == 3


def test_instruction_following_handles_empty_answer_and_invalid_reply():
    gateway = FakeJudgeGateway(["not a number"])
    method = InstructionFollowingScoringMethod(gateway)
    method.configure(LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions"))

    assert method.score_sample(EvaluationSample(Question("1", "Q", "A"), "   ")) == 0.0
    assert gateway.prompts == []

    with pytest.raises(JudgeResponseError):
        method.score_sample(EvaluationSample(Question("1", "Q", "A"), "Some answer"))

    with pytest.raises(InvalidParameterError):
        method.update_parameters({"criteria": "   \n  "})
