import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.token_usage import ModelResponse, TokenUsage
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.repositories.question_repository import QuestionRepository
from domain.repositories.result_repository import ResultRepository
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.llm_judge_scoring_method import LlmJudgeScoringMethod
from domain.scoring.prompt.format_compliance_scoring_method import FormatComplianceScoringMethod
from domain.scoring.prompt.output_consistency_scoring_method import OutputConsistencyScoringMethod
from domain.scoring.sample_requirements import SampleRequirement
from domain.usecases.build_metric_overview import BuildMetricOverview
from domain.usecases.compare_runs import CompareRuns
from domain.usecases.export_result import ExportResult
from domain.usecases.load_questions import LoadQuestions
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.run_evaluation import RunEvaluation
from presentation.controllers.evaluation_controller import EvaluationController, EvaluationUseCases
from presentation.views import branding
from presentation.views.main_window import MainWindow
from presentation.views.metrics_panel import MetricsPanel
from presentation.views.prompt_config_dialog import PromptConfigDialog


class StubQuestionRepository(QuestionRepository):
    def load(self, source: Path) -> list[Question]:
        return [Question("1", "Capital of France?", "Paris")]


class RecordingGateway(LanguageModelGateway):
    def __init__(self):
        self.received_settings: list[LanguageModelSettings] = []
        self.received_prompts: list[str] = []

    def ask(self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        self.received_settings.append(settings)
        self.received_prompts.append(question_text)
        return ModelResponse("Paris", TokenUsage(12, 3))


class RecordingJudge(LlmJudgeScoringMethod):
    def __init__(self, gateway: LanguageModelGateway):
        super().__init__(gateway)
        self.configured_settings: LanguageModelSettings | None = None

    def configure(self, settings: LanguageModelSettings | None) -> None:
        self.configured_settings = settings
        super().configure(settings)


class DummyResultRepository(ResultRepository):
    def save(self, result, destination: Path, companion_scores=None) -> None:
        return None


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def test_prompt_config_dialog_validates_applies_and_carries_theme(application):
    dialog = PromptConfigDialog(PromptSettings(), "What is 2+2?")
    assert dialog.parentWidget() is None
    assert branding.BACKGROUND_COLOR in dialog.styleSheet()

    captured = []
    dialog.applied.connect(captured.append)

    dialog._user_template_input.setPlainText("No placeholder here")
    dialog.apply()
    assert not captured
    assert dialog._error_label.isVisibleTo(dialog)

    dialog._label_input.setText("v1-brief")
    dialog._system_input.setPlainText("Be brief.")
    dialog._user_template_input.setPlainText("Q: {question}")
    dialog._set_temperature_checkbox.setChecked(True)
    dialog._temperature_spin.setValue(0.3)
    dialog._runs_spin.setValue(3)
    dialog.apply()

    assert len(captured) == 1
    assert captured[0].label == "v1-brief"
    assert captured[0].system_prompt == "Be brief."
    assert captured[0].runs_per_question == 3
    assert captured[0].effective_temperature == pytest.approx(0.3)


def test_controller_isolates_judge_from_prompt_and_tracks_run_history(application):
    gateway = RecordingGateway()
    judge = RecordingJudge(gateway)
    methods = [
        ExactMatchScoringMethod(),
        FormatComplianceScoringMethod(),
        OutputConsistencyScoringMethod(),
        judge,
    ]
    use_cases = EvaluationUseCases(
        load_questions=LoadQuestions(StubQuestionRepository()),
        run_evaluation=RunEvaluation(gateway),
        rescore_result=RescoreResult(),
        build_overview=BuildMetricOverview(),
        export_result=ExportResult(DummyResultRepository(), methods),
        compare_runs=CompareRuns(),
    )
    controller = EvaluationController(use_cases, methods)
    controller.load_dataset(Path("dataset.json"))

    assert SampleRequirement.MULTIPLE_RUNS not in controller.available_requirements
    prompt = PromptSettings(label="v1-concise", system_prompt="One word.", runs_per_question=2)
    controller.update_prompt_settings(prompt)
    assert SampleRequirement.MULTIPLE_RUNS in controller.available_requirements

    results = []
    controller.completed.connect(results.append)
    controller.start_evaluation("http://127.0.0.1:1234/v1/chat/completions", "", "model-a")
    assert controller._worker is not None
    controller._worker.wait(5000)
    application.processEvents()

    assert len(results) == 1
    assert gateway.received_settings[0].prompt == prompt
    assert judge.configured_settings is not None
    assert judge.configured_settings.prompt is None
    assert len(controller.run_history) == 1
    assert controller.run_history[0].label == "v1-concise"


def test_main_window_shows_prompt_summary_and_metrics_panel_shows_tokens(application):
    gateway = RecordingGateway()
    methods = [ExactMatchScoringMethod(), FormatComplianceScoringMethod(), OutputConsistencyScoringMethod()]
    use_cases = EvaluationUseCases(
        load_questions=LoadQuestions(StubQuestionRepository()),
        run_evaluation=RunEvaluation(gateway),
        rescore_result=RescoreResult(),
        build_overview=BuildMetricOverview(),
        export_result=ExportResult(DummyResultRepository(), methods),
    )
    controller = EvaluationController(use_cases, methods)
    window = MainWindow(controller)

    prompt_button = window.findChild(QPushButton, "configurePromptButton")
    assert prompt_button is not None
    assert not prompt_button.isEnabled()

    controller.load_dataset(Path("dataset.json"))
    assert prompt_button.isEnabled()

    controller.update_prompt_settings(PromptSettings(label="v2-json", system_prompt="Return JSON.", runs_per_question=3))
    label_texts = [label.text() for label in window.findChildren(QLabel)]
    assert "v2-json" in label_texts
    assert any("3 runs" in text for text in label_texts)

    result = RunEvaluation(gateway).execute(
        __import__("domain.entities.evaluation_request", fromlist=["EvaluationRequest"]).EvaluationRequest(
            LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions", prompt=controller.prompt_settings),
            tuple(controller.questions),
            ExactMatchScoringMethod(),
        )
    )
    panel = MetricsPanel()
    panel.show_metrics(result.metrics, result.method, result.average_score)
    visible_captions = [
        label.text() for label in panel.findChildren(QLabel) if label.objectName() == "metricCaption" and not label.isHidden()
    ]
    assert "Input tokens" in visible_captions
    assert "Output tokens" in visible_captions
    assert "Runs / question" in visible_captions
