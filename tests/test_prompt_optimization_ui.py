from pathlib import Path
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from data.repositories.file_result_repository import FileResultRepository
from demo.demo_data import DEMO_DATASET_NAME, DEMO_ENDPOINT, DEMO_ENTRIES
from demo.demo_prompt_optimizer import DemoPromptOptimizer
from demo.demo_question_repository import DemoQuestionRepository
from demo.demo_rag_data import DEMO_RAG_ENTRIES
from demo.demo_run_evaluation import DemoRunEvaluation
from demo.demo_run_import_repository import DemoRunImportRepository
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.usecases.build_metric_overview import BuildMetricOverview
from domain.usecases.export_result import ExportResult
from domain.usecases.load_imported_run import LoadImportedRun
from domain.usecases.load_questions import LoadQuestions
from domain.usecases.optimize_prompt import OptimizePrompt
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.score_imported_run import ScoreImportedRun
from presentation.controllers.answer_source import AnswerSource, PromptOptimizationInput
from presentation.controllers.evaluation_controller import EvaluationController, EvaluationUseCases
from presentation.views.main_window import MainWindow, MainWindowOptions
from presentation.views.prompt_optimization_dialog import PromptOptimizationDialog


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _build_controller() -> EvaluationController:
    methods = [ExactMatchScoringMethod()]
    use_cases = EvaluationUseCases(
        load_questions=LoadQuestions(DemoQuestionRepository(DEMO_ENTRIES, DEMO_RAG_ENTRIES)),
        run_evaluation=DemoRunEvaluation(DEMO_ENTRIES, rag_entries=DEMO_RAG_ENTRIES),
        rescore_result=RescoreResult(),
        build_overview=BuildMetricOverview(),
        export_result=ExportResult(FileResultRepository(), methods),
        load_imported_run=LoadImportedRun(DemoRunImportRepository(DEMO_ENTRIES, DEMO_RAG_ENTRIES)),
        score_imported_run=ScoreImportedRun(),
        optimize_prompt=OptimizePrompt(DemoPromptOptimizer(step_delay_seconds=0.0)),
    )
    return EvaluationController(use_cases, methods)


def test_controller_runs_prompt_optimization_and_emits_signals():
    app = _app()
    controller = _build_controller()
    controller.load_dataset(Path(DEMO_DATASET_NAME))
    results = []
    progress_events = []

    controller.optimization_progressed.connect(lambda done, total: progress_events.append((done, total)))
    controller.optimization_completed.connect(results.append)

    controller.start_prompt_optimization(
        DEMO_ENDPOINT, "", "", PromptOptimizationInput(max_metric_calls=12)
    )
    assert controller._worker is not None
    controller._worker.wait(5000)
    app.processEvents()
    app.processEvents()
    controller.shutdown()

    assert len(results) == 1
    assert results[0].improved is True
    assert len(progress_events) > 0


def test_controller_rejects_optimization_for_imported_run():
    _app()
    controller = _build_controller()
    controller.load_dataset(Path(DEMO_DATASET_NAME))
    controller.set_answer_source(AnswerSource.IMPORTED_RUN)
    errors = []
    controller.optimization_failed.connect(errors.append)

    controller.start_prompt_optimization(DEMO_ENDPOINT, "", "", PromptOptimizationInput())

    assert len(errors) == 1
    assert "live model endpoint" in errors[0].lower()


def test_prompt_optimization_dialog_runs_and_applies_prompt():
    app = _app()
    controller = _build_controller()
    controller.load_dataset(Path(DEMO_DATASET_NAME))
    dialog = PromptOptimizationDialog(controller, lambda: (DEMO_ENDPOINT, "", "", None))

    dialog._on_optimize_clicked()
    assert controller._worker is not None
    controller._worker.wait(5000)
    app.processEvents()
    app.processEvents()

    assert dialog.last_result is not None
    assert dialog._apply_button.isEnabled()
    assert dialog._candidates_table.rowCount() == 3

    dialog._on_apply_clicked()

    assert controller.prompt_settings == dialog.last_result.best_prompt
    dialog.close()
    app.processEvents()
    controller.shutdown()


def test_main_window_shows_and_toggles_optimize_prompt_button():
    app = _app()
    controller = _build_controller()
    window = MainWindow(controller, MainWindowOptions(initial_endpoint=DEMO_ENDPOINT))

    assert window._optimize_prompt_button.isHidden() is False
    assert window._optimize_prompt_button.isEnabled() is False

    controller.load_dataset(Path(DEMO_DATASET_NAME))
    assert window._optimize_prompt_button.isEnabled() is True

    window._on_source_changed(AnswerSource.IMPORTED_RUN)
    assert window._optimize_prompt_button.isEnabled() is False

    window._on_source_changed(AnswerSource.MODEL_ENDPOINT)
    assert window._optimize_prompt_button.isEnabled() is True

    window._on_optimize_prompt_clicked()
    assert window._optimization_dialog is not None
    window.close()
    app.processEvents()
    controller.shutdown()
