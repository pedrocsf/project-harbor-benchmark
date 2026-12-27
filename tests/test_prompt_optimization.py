import pytest

from data.optimization.gepa_prompt_optimizer import GepaPromptOptimizer
from demo.demo_prompt_optimizer import DemoPromptOptimizer
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_optimization import (
    PromptOptimizationRequest,
    build_optimized_label,
    split_optimization_questions,
)
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.rag_answer import RagAnswer
from domain.entities.rag_endpoint_settings import RagEndpointSettings
from domain.entities.retrieved_context import RetrievedContext
from domain.entities.token_usage import ModelResponse, TokenUsage
from domain.errors import EvaluationCancelledError, PromptOptimizationError
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.gateways.rag_gateway import RagGateway
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.rag.context_overlap_scoring_methods import KPrecisionScoringMethod
from domain.usecases.optimize_prompt import OptimizePrompt


class _FakeLanguageModelGateway(LanguageModelGateway):
    def __init__(self, reflection_responses: list[str]):
        self._reflection_responses = list(reflection_responses)
        self.reflection_settings_seen: list[LanguageModelSettings] = []
        self.target_calls = 0

    def ask(self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None) -> str:
        self.reflection_settings_seen.append(settings)
        if self._reflection_responses:
            return self._reflection_responses.pop(0)
        return "```\nAnswer strictly with the exact short answer.\n```"

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        self.target_calls += 1
        system_prompt = settings.prompt.system_prompt.lower() if settings.prompt is not None else ""
        if "exact" in system_prompt or "strict" in system_prompt:
            answer = _expected_for(question_text)
        else:
            answer = "I think the answer might be something else entirely"
        return ModelResponse(answer, TokenUsage(10, 5))


class _FakeRagGateway(RagGateway):
    def __init__(self):
        self.calls = 0

    def ask(self, settings: RagEndpointSettings, question_text: str) -> RagAnswer:
        self.calls += 1
        system_prompt = settings.prompt.system_prompt.lower() if settings.prompt is not None else ""
        expected = _expected_for(question_text)
        contexts = (RetrievedContext("c1", f"Document states: {expected}."),)
        if "grounded" in system_prompt:
            return RagAnswer(expected, contexts, TokenUsage(12, 4))
        return RagAnswer("unrelated fabricated words", contexts, TokenUsage(12, 4))


def _expected_for(question_text: str) -> str:
    lowered = question_text.lower()
    if "brazil" in lowered:
        return "Brasilia"
    if "france" in lowered:
        return "Paris"
    if "japan" in lowered:
        return "Tokyo"
    if "italy" in lowered:
        return "Rome"
    return "Madrid"


def _sample_questions() -> tuple[Question, ...]:
    return (
        Question("1", "Capital of Brazil?", "Brasilia"),
        Question("2", "Capital of France?", "Paris"),
        Question("3", "Capital of Japan?", "Tokyo"),
        Question("4", "Capital of Italy?", "Rome"),
        Question("5", "Capital of Spain?", "Madrid"),
    )


def test_split_optimization_questions_is_deterministic_and_non_empty():
    questions = _sample_questions()
    first_train, first_val = split_optimization_questions(questions, 0.6, seed=7)
    second_train, second_val = split_optimization_questions(questions, 0.6, seed=7)

    assert first_train == second_train
    assert first_val == second_val
    assert len(first_train) == 3
    assert len(first_val) == 2

    tiny_train, tiny_val = split_optimization_questions(questions[:2], 0.9, seed=0)
    assert len(tiny_train) == 1
    assert len(tiny_val) == 1


def test_build_optimized_label():
    assert build_optimized_label("") == "GEPA optimized"
    assert build_optimized_label("v1") == "v1 (GEPA)"
    assert build_optimized_label("v1 (GEPA)") == "v1 (GEPA)"


def test_optimize_prompt_validates_request():
    gateway = _FakeLanguageModelGateway([])
    use_case = OptimizePrompt(GepaPromptOptimizer(gateway))
    settings = LanguageModelSettings("http://localhost:11434")
    questions = _sample_questions()

    with pytest.raises(PromptOptimizationError):
        use_case.execute(
            PromptOptimizationRequest(questions[:1], PromptSettings(), ExactMatchScoringMethod(), settings)
        )

    with pytest.raises(PromptOptimizationError):
        use_case.execute(
            PromptOptimizationRequest(
                questions,
                PromptSettings(),
                ExactMatchScoringMethod(),
                settings,
                optimize_system_prompt=False,
                optimize_user_template=False,
            )
        )

    with pytest.raises(PromptOptimizationError):
        use_case.execute(
            PromptOptimizationRequest(questions, PromptSettings(), ExactMatchScoringMethod(), None, None)
        )

    with pytest.raises(PromptOptimizationError):
        use_case.execute(
            PromptOptimizationRequest(
                questions,
                PromptSettings(),
                ExactMatchScoringMethod(),
                None,
                RagEndpointSettings("http://localhost:8000/rag"),
                reflection_settings=None,
            )
        )


def test_gepa_optimizer_improves_system_prompt_and_isolates_reflection_model():
    gateway = _FakeLanguageModelGateway(["```\nReturn only the exact short answer.\n```"])
    use_case = OptimizePrompt(GepaPromptOptimizer(gateway))
    seed_prompt = PromptSettings(label="baseline", system_prompt="Be verbose.")
    settings = LanguageModelSettings("http://localhost:11434", prompt=seed_prompt)
    progress_events: list[tuple[int, int]] = []

    result = use_case.execute(
        PromptOptimizationRequest(
            questions=_sample_questions(),
            seed_prompt=seed_prompt,
            method=ExactMatchScoringMethod(),
            target_settings=settings,
            max_metric_calls=12,
            train_ratio=0.6,
            reflection_minibatch_size=2,
            seed=0,
        ),
        on_progress=lambda done, total: progress_events.append((done, total)),
    )

    assert result.seed_validation_score == 0.0
    assert result.best_validation_score == 1.0
    assert result.improved is True
    assert result.best_prompt.label == "baseline (GEPA)"
    assert "exact" in result.best_prompt.system_prompt.lower()
    assert result.train_count == 3
    assert result.validation_count == 2
    assert len(progress_events) > 0
    assert gateway.reflection_settings_seen
    assert all(seen.prompt is None for seen in gateway.reflection_settings_seen)


def test_gepa_optimizer_handles_invalid_user_template_mutation_gracefully():
    gateway = _FakeLanguageModelGateway(
        [
            "```\nMissing placeholder template\n```",
            "```\nAnswer strictly with the exact short answer: {question}\n```",
        ]
    )
    use_case = OptimizePrompt(GepaPromptOptimizer(gateway))
    seed_prompt = PromptSettings(system_prompt="Exact mode", user_prompt_template="{question}")
    settings = LanguageModelSettings("http://localhost:11434")

    result = use_case.execute(
        PromptOptimizationRequest(
            questions=_sample_questions(),
            seed_prompt=seed_prompt,
            method=ExactMatchScoringMethod(),
            target_settings=settings,
            optimize_system_prompt=False,
            optimize_user_template=True,
            max_metric_calls=10,
            train_ratio=0.6,
            reflection_minibatch_size=2,
            seed=0,
        )
    )

    assert "{question}" in result.best_prompt.user_prompt_template
    assert result.best_validation_score == 1.0


def test_gepa_optimizer_supports_rag_endpoint():
    lm_gateway = _FakeLanguageModelGateway(["```\nStay grounded in the retrieved context only.\n```"])
    rag_gateway = _FakeRagGateway()
    use_case = OptimizePrompt(GepaPromptOptimizer(lm_gateway, rag_gateway))
    seed_prompt = PromptSettings(system_prompt="Answer freely.")

    result = use_case.execute(
        PromptOptimizationRequest(
            questions=_sample_questions(),
            seed_prompt=seed_prompt,
            method=KPrecisionScoringMethod(),
            rag_settings=RagEndpointSettings("http://localhost:8000/rag"),
            reflection_settings=LanguageModelSettings("http://localhost:11434"),
            max_metric_calls=12,
            train_ratio=0.6,
            reflection_minibatch_size=2,
            seed=0,
        )
    )

    assert rag_gateway.calls > 0
    assert result.best_validation_score > result.seed_validation_score
    assert "grounded" in result.best_prompt.system_prompt.lower()


def test_gepa_optimizer_respects_cancellation():
    gateway = _FakeLanguageModelGateway(["```\nReturn only the exact short answer.\n```"])
    use_case = OptimizePrompt(GepaPromptOptimizer(gateway))
    settings = LanguageModelSettings("http://localhost:11434")
    checks = 0

    def cancel_after_one() -> bool:
        nonlocal checks
        checks += 1
        return checks > 1

    with pytest.raises(EvaluationCancelledError):
        use_case.execute(
            PromptOptimizationRequest(
                questions=_sample_questions(),
                seed_prompt=PromptSettings(),
                method=ExactMatchScoringMethod(),
                target_settings=settings,
                max_metric_calls=12,
            ),
            is_cancelled=cancel_after_one,
        )


def test_demo_prompt_optimizer_improves_and_cancels():
    optimizer = DemoPromptOptimizer(step_delay_seconds=0.0)
    use_case = OptimizePrompt(optimizer)
    settings = LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions")

    result = use_case.execute(
        PromptOptimizationRequest(
            questions=_sample_questions(),
            seed_prompt=PromptSettings(label="demo-seed"),
            method=ExactMatchScoringMethod(),
            target_settings=settings,
            optimize_system_prompt=True,
            optimize_user_template=True,
            max_metric_calls=12,
        )
    )

    assert result.improved is True
    assert result.candidate_count == 3
    assert result.best_prompt.label == "demo-seed (GEPA)"
    assert "{question}" in result.best_prompt.user_prompt_template

    with pytest.raises(EvaluationCancelledError):
        use_case.execute(
            PromptOptimizationRequest(
                questions=_sample_questions(),
                seed_prompt=PromptSettings(),
                method=ExactMatchScoringMethod(),
                target_settings=settings,
                max_metric_calls=12,
            ),
            is_cancelled=lambda: True,
        )
