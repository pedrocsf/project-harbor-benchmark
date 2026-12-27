import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from data.resource_locator import resolve_resource_path
from data.repositories.file_comparison_repository import FileComparisonRepository
from data.repositories.file_result_repository import FileResultRepository
from data.repositories.json_exported_result_repository import JsonExportedResultRepository
from data.scoring.sacrebleu_statistics_provider import SacrebleuStatisticsProvider
from demo.demo_data import (
    DEMO_BADGE_TEXT,
    DEMO_DATASET_NAME,
    DEMO_ENDPOINT,
    DEMO_ENTRIES,
)
from demo.demo_prompt_data import DEMO_INSTRUCTION_PASS_RATES, DEMO_PROMPT_ATTEMPTS, DEMO_TOKEN_USAGE
from demo.demo_prompt_judge import DemoInstructionFollowingScoringMethod
from demo.demo_prompt_optimizer import DemoPromptOptimizer
from demo.demo_question_repository import DemoQuestionRepository
from demo.demo_rag_data import DEMO_RAG_ENDPOINT, DEMO_RAG_ENTRIES, DEMO_RUN_NAME
from demo.demo_rag_judges import (
    DemoAnswerRelevancyScoringMethod,
    DemoContextRelevanceScoringMethod,
    DemoFaithfulnessScoringMethod,
    entries_by_answer,
    relevance_by_context,
)
from demo.demo_run_evaluation import DemoRunEvaluation
from demo.demo_run_import_repository import DemoRunImportRepository
from demo.demo_llm_judge import DemoLlmJudgeScoringMethod
from demo.demo_text_encoder import DemoTextEncoder, load_demo_vectors
from data.scoring.bleu_scoring_method import BleuScoringMethod
from data.scoring.chrf_scoring_method import ChrfScoringMethod
from domain.scoring.contains_answer_scoring_method import ContainsAnswerScoringMethod
from domain.scoring.embedding_scoring_method import EmbeddingScoringMethod
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.prompt.constraint_adherence_scoring_method import ConstraintAdherenceScoringMethod
from domain.scoring.prompt.format_compliance_scoring_method import FormatComplianceScoringMethod
from domain.scoring.prompt.output_consistency_scoring_method import OutputConsistencyScoringMethod
from domain.scoring.rag.context_overlap_scoring_methods import (
    ContextCoverageScoringMethod,
    KPrecisionScoringMethod,
)
from domain.scoring.rag.retrieval_scoring_methods import (
    ContextPrecisionScoringMethod,
    ContextRecallScoringMethod,
    HitRateScoringMethod,
    MrrScoringMethod,
    NdcgScoringMethod,
)
from domain.scoring.rouge_scoring_methods import RougeLScoringMethod, RougeNScoringMethod
from domain.scoring.scoring_method import ScoringMethod
from domain.scoring.token_f1_scoring_method import TokenF1ScoringMethod
from domain.scoring.token_recall_scoring_method import TokenRecallScoringMethod
from domain.usecases.build_metric_overview import BuildMetricOverview
from domain.usecases.build_metric_walkthrough import BuildMetricWalkthrough
from domain.usecases.build_prompt_walkthrough import BuildPromptWalkthrough
from domain.usecases.compare_runs import CompareRuns
from domain.usecases.export_comparison import ExportComparison
from domain.usecases.export_result import ExportResult
from domain.usecases.build_rag_walkthrough import BuildRagWalkthrough
from domain.usecases.load_exported_result import LoadExportedResult
from domain.usecases.load_imported_run import LoadImportedRun
from domain.usecases.load_questions import LoadQuestions
from domain.usecases.optimize_prompt import OptimizePrompt
from domain.usecases.prepare_scoring_methods import PrepareScoringMethods
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.score_imported_run import ScoreImportedRun
from presentation.controllers.evaluation_controller import EvaluationController, EvaluationUseCases
from presentation.controllers.metric_explorer_controller import ExplorerExample, MetricExplorerController
from presentation.controllers.startup_controller import StartupController
from presentation.views.animations import motion_enabled
from presentation.views.main_window import MainWindow, MainWindowOptions
from presentation.views.metric_explorer.metric_explorer_window import MetricExplorerWindow
from presentation.views.metric_explorer.scenes.scene_registry import SceneRegistry, build_scene_registry
from presentation.views.splash_screen import SplashScreen

DEMO_DATASET_PATH = Path(DEMO_DATASET_NAME)
DEMO_RUN_PATH = Path(DEMO_RUN_NAME)
SPLASH_STATUS = "Loading demo data…"
DEMO_EMBEDDINGS_PATH = "demo/demo_embeddings.json"
JUDGE_IDENTIFIER = "llm_judge"
STARTUP_FAILURE_EXIT_CODE = 1


def build_demo_text_encoder() -> DemoTextEncoder:
    return DemoTextEncoder(load_demo_vectors(resolve_resource_path(DEMO_EMBEDDINGS_PATH)))


def build_demo_methods(text_encoder: DemoTextEncoder | None = None) -> list[ScoringMethod]:
    encoder = text_encoder or build_demo_text_encoder()
    return [
        *build_demo_answer_methods(encoder),
        *build_demo_rag_methods(),
        *build_demo_prompt_methods(encoder),
    ]


def build_demo_answer_methods(text_encoder: DemoTextEncoder) -> list[ScoringMethod]:
    judge_fractions = {
        (entry.expected_answer, entry.given_answer): entry.scores[JUDGE_IDENTIFIER] for entry in DEMO_ENTRIES
    }
    rag_entries_by_answer = entries_by_answer(DEMO_RAG_ENTRIES, demo_answers())
    return [
        EmbeddingScoringMethod(text_encoder),
        ExactMatchScoringMethod(),
        TokenF1ScoringMethod(),
        TokenRecallScoringMethod(),
        ContainsAnswerScoringMethod(),
        RougeNScoringMethod(1),
        RougeNScoringMethod(2),
        RougeLScoringMethod(),
        BleuScoringMethod(),
        ChrfScoringMethod(),
        DemoLlmJudgeScoringMethod(judge_fractions),
        DemoAnswerRelevancyScoringMethod(rag_entries_by_answer, text_encoder),
    ]


def build_demo_rag_methods() -> list[ScoringMethod]:
    questions = {entry.identifier: entry.question for entry in DEMO_ENTRIES}
    return [
        HitRateScoringMethod(),
        ContextPrecisionScoringMethod(),
        ContextRecallScoringMethod(),
        MrrScoringMethod(),
        NdcgScoringMethod(),
        DemoContextRelevanceScoringMethod(relevance_by_context(DEMO_RAG_ENTRIES, questions)),
        KPrecisionScoringMethod(),
        ContextCoverageScoringMethod(),
        DemoFaithfulnessScoringMethod(entries_by_answer(DEMO_RAG_ENTRIES, demo_answers())),
    ]


def build_demo_prompt_methods(text_encoder: DemoTextEncoder) -> list[ScoringMethod]:
    pass_rates = {
        entry.given_answer: DEMO_INSTRUCTION_PASS_RATES[entry.identifier] for entry in DEMO_ENTRIES
    }
    return [
        FormatComplianceScoringMethod(),
        ConstraintAdherenceScoringMethod(),
        OutputConsistencyScoringMethod(text_encoder),
        DemoInstructionFollowingScoringMethod(pass_rates),
    ]


def demo_answers() -> dict[str, str]:
    return {entry.identifier: entry.given_answer for entry in DEMO_ENTRIES}


def build_controllers(
    text_encoder: DemoTextEncoder | None = None,
) -> tuple[StartupController, EvaluationController]:
    demo_methods = build_demo_methods(text_encoder)
    use_cases = EvaluationUseCases(
        load_questions=LoadQuestions(DemoQuestionRepository(DEMO_ENTRIES, DEMO_RAG_ENTRIES)),
        run_evaluation=DemoRunEvaluation(
            DEMO_ENTRIES,
            rag_entries=DEMO_RAG_ENTRIES,
            prompt_attempts=DEMO_PROMPT_ATTEMPTS,
            token_usages=DEMO_TOKEN_USAGE,
        ),
        rescore_result=RescoreResult(),
        build_overview=BuildMetricOverview(),
        export_result=ExportResult(FileResultRepository(), demo_methods),
        load_imported_run=LoadImportedRun(DemoRunImportRepository(DEMO_ENTRIES, DEMO_RAG_ENTRIES)),
        score_imported_run=ScoreImportedRun(),
        compare_runs=CompareRuns(),
        load_exported_result=LoadExportedResult(JsonExportedResultRepository()),
        export_comparison=ExportComparison(FileComparisonRepository()),
        optimize_prompt=OptimizePrompt(DemoPromptOptimizer()),
    )
    startup_controller = StartupController(PrepareScoringMethods(demo_methods))
    return startup_controller, EvaluationController(use_cases, demo_methods)


def build_explorer_examples() -> list[ExplorerExample]:
    return [
        ExplorerExample(
            entry.identifier,
            entry.question,
            entry.expected_answer,
            entry.given_answer,
            entry.scores,
            contexts=DEMO_RAG_ENTRIES[entry.identifier].contexts,
            relevant_context_ids=DEMO_RAG_ENTRIES[entry.identifier].relevant_context_ids,
            relevant_passages=DEMO_RAG_ENTRIES[entry.identifier].relevant_passages,
            attempt_answers=DEMO_PROMPT_ATTEMPTS[entry.identifier],
        )
        for entry in DEMO_ENTRIES
    ]


def build_metric_explorer_controller(
    scene_registry: SceneRegistry, evaluation_controller: EvaluationController, text_encoder: DemoTextEncoder
) -> MetricExplorerController:
    controller = MetricExplorerController(
        evaluation_controller.scoring_methods,
        build_explorer_examples(),
        BuildMetricWalkthrough(SacrebleuStatisticsProvider(), text_encoder=text_encoder),
        scene_registry.step_durations,
        motion_enabled(),
        build_rag_walkthrough=BuildRagWalkthrough(),
        build_prompt_walkthrough=BuildPromptWalkthrough(),
    )
    evaluation_controller.parameters_changed.connect(controller.refresh_parameters)
    return controller


def build_metric_explorer(
    evaluation_controller: EvaluationController, text_encoder: DemoTextEncoder
) -> MetricExplorerWindow:
    scene_registry = build_scene_registry()
    controller = build_metric_explorer_controller(scene_registry, evaluation_controller, text_encoder)
    window = MetricExplorerWindow(controller, scene_registry, DEMO_BADGE_TEXT)
    controller.setParent(window)
    return window


def main() -> int:
    application = QApplication(sys.argv)
    text_encoder = build_demo_text_encoder()
    startup_controller, evaluation_controller = build_controllers(text_encoder)
    splash = SplashScreen(SPLASH_STATUS)
    options = MainWindowOptions(
        dataset_picker=lambda: DEMO_DATASET_PATH,
        run_picker=lambda: DEMO_RUN_PATH,
        initial_endpoint=DEMO_ENDPOINT,
        initial_rag_endpoint=DEMO_RAG_ENDPOINT,
        badge_text=DEMO_BADGE_TEXT,
        metric_explorer_factory=lambda: build_metric_explorer(evaluation_controller, text_encoder),
    )
    window = MainWindow(evaluation_controller, options)

    def open_main_window() -> None:
        window.show()
        splash.close()
        evaluation_controller.load_dataset(DEMO_DATASET_PATH)
        evaluation_controller.start_evaluation(DEMO_ENDPOINT, "", "")

    def abort_startup(message: str) -> None:
        splash.show_failure(message)
        application.exit(STARTUP_FAILURE_EXIT_CODE)

    startup_controller.ready.connect(open_main_window)
    startup_controller.failed.connect(abort_startup)
    application.aboutToQuit.connect(evaluation_controller.shutdown)
    splash.show()
    startup_controller.start()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
