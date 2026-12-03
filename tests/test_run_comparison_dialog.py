import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QPushButton, QTableWidget

from data.repositories.file_comparison_repository import FileComparisonRepository
from data.repositories.file_result_repository import FileResultRepository
from data.repositories.json_exported_result_repository import JsonExportedResultRepository
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.token_usage import ModelResponse, TokenUsage
from domain.gateways.language_model_gateway import LanguageModelGateway
from domain.repositories.question_repository import QuestionRepository
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.token_f1_scoring_method import TokenF1ScoringMethod
from domain.usecases.build_metric_overview import BuildMetricOverview
from domain.usecases.compare_runs import CompareRuns
from domain.usecases.export_comparison import ExportComparison
from domain.usecases.export_result import ExportResult
from domain.usecases.load_exported_result import LoadExportedResult
from domain.usecases.load_questions import LoadQuestions
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.run_evaluation import RunEvaluation
from presentation.controllers.evaluation_controller import EvaluationController, EvaluationUseCases
from presentation.views import branding
from presentation.views.main_window import MainWindow
from presentation.views.run_comparison_dialog import RunComparisonDialog


class StubQuestions(QuestionRepository):
    def load(self, source: Path) -> list[Question]:
        return [
            Question("1", "Capital of France?", "Paris"),
            Question("2", "Capital of Japan?", "Tokyo"),
        ]


class SequencedGateway(LanguageModelGateway):
    def __init__(self, batches: list[list[ModelResponse]]):
        self._batches = list(batches)
        self._current: list[ModelResponse] = []

    def ask(self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        if not self._current:
            self._current = list(self._batches.pop(0))
        return self._current.pop(0)


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def build_controller(batches):
    methods = [ExactMatchScoringMethod(), TokenF1ScoringMethod()]
    use_cases = EvaluationUseCases(
        load_questions=LoadQuestions(StubQuestions()),
        run_evaluation=RunEvaluation(SequencedGateway(batches)),
        rescore_result=RescoreResult(),
        build_overview=BuildMetricOverview(),
        export_result=ExportResult(FileResultRepository(), methods),
        compare_runs=CompareRuns(),
        load_exported_result=LoadExportedResult(JsonExportedResultRepository()),
        export_comparison=ExportComparison(FileComparisonRepository()),
    )
    return EvaluationController(use_cases, methods)


def run_sync(controller: EvaluationController, application: QApplication):
    controller.start_evaluation("http://127.0.0.1:1234/v1/chat/completions", "", "local")
    assert controller._worker is not None
    controller._worker.wait(5000)
    application.processEvents()


def test_run_comparison_dialog_displays_deltas_filters_and_swaps(application):
    controller = build_controller(
        [
            [ModelResponse("Paris city", TokenUsage(20, 4)), ModelResponse("Tokyo", TokenUsage(20, 2))],
            [ModelResponse("Paris", TokenUsage(15, 2)), ModelResponse("Tokyo", TokenUsage(15, 2))],
        ]
    )
    window = MainWindow(controller)
    controller.load_dataset(Path("dataset.json"))

    controller.update_prompt_settings(PromptSettings(label="prompt-a", system_prompt="Verbose."))
    run_sync(controller, application)
    controller.update_prompt_settings(PromptSettings(label="prompt-b", system_prompt="One word."))
    run_sync(controller, application)

    compare_button = window.findChild(QPushButton, "compareButton")
    assert compare_button is not None
    assert compare_button.text() == "Compare (2)…"

    dialog = RunComparisonDialog(controller)
    assert dialog.parentWidget() is None
    assert branding.BACKGROUND_COLOR in dialog.styleSheet()
    assert dialog.current_comparison is not None
    assert dialog.current_comparison.improved_count == 1
    assert dialog.current_comparison.tied_count == 1

    table = dialog.findChild(QTableWidget)
    assert table.rowCount() == 2

    improved_index = dialog._filter_combo.findData("improved")
    dialog._filter_combo.setCurrentIndex(improved_index)
    assert table.rowCount() == 1

    dialog._on_swap_clicked()
    assert dialog.current_comparison.regressed_count == 1
    assert dialog.current_comparison.average_delta < 0


def test_run_comparison_dialog_imports_exported_json_into_history(application, tmp_path):
    controller = build_controller(
        [
            [ModelResponse("Lyon", TokenUsage(10, 2)), ModelResponse("Tokyo", TokenUsage(10, 2))],
        ]
    )
    controller.load_dataset(Path("dataset.json"))
    controller.update_prompt_settings(PromptSettings(label="saved-baseline"))
    run_sync(controller, application)
    exported = tmp_path / "saved.json"
    controller.export_last_result(exported)

    fresh_controller = build_controller(
        [
            [ModelResponse("Paris", TokenUsage(10, 2)), ModelResponse("Tokyo", TokenUsage(10, 2))],
        ]
    )
    fresh_controller.load_dataset(Path("dataset.json"))
    fresh_controller.update_prompt_settings(PromptSettings(label="new-candidate"))
    run_sync(fresh_controller, application)

    dialog = RunComparisonDialog(fresh_controller)
    assert dialog.current_comparison is None

    fresh_controller.import_history_result(exported)
    assert len(fresh_controller.run_history) == 2
    assert dialog.current_comparison is not None
    assert dialog.current_comparison.baseline.label == "new-candidate"
    assert dialog.current_comparison.candidate.label == "saved-baseline"
