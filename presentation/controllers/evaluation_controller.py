import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from domain.entities.evaluation_request import EvaluationRequest
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.imported_run import ImportedRun
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_optimization import PromptOptimizationRequest, PromptOptimizationResult
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.rag_endpoint_settings import (
    DEFAULT_ANSWER_FIELD,
    DEFAULT_CONTEXTS_FIELD,
    RagEndpointSettings,
)
from domain.entities.run_history import RunComparison, RunRecord
from domain.errors import ComparisonError, DomainError, EvaluationCancelledError, InvalidPromptTemplateError
from domain.scoring.metric_parameters import InvalidParameterError, ParameterValues
from domain.scoring.sample_requirements import (
    REQUIREMENT_DESCRIPTIONS,
    MetricGroup,
    SampleRequirement,
    available_requirements,
    missing_requirements,
)
from domain.scoring.scoring_method import ScoringMethod
from domain.usecases.build_metric_overview import BuildMetricOverview
from domain.usecases.compare_runs import CompareRuns
from domain.usecases.export_comparison import ExportComparison
from domain.usecases.export_result import ExportResult
from domain.usecases.load_exported_result import LoadExportedResult
from domain.usecases.load_imported_run import LoadImportedRun
from domain.usecases.load_questions import LoadQuestions
from domain.usecases.optimize_prompt import OptimizePrompt
from domain.usecases.progress import CancellationCheck, ProgressListener
from domain.usecases.rescore_result import RescoreResult
from domain.usecases.run_evaluation import RunEvaluation
from domain.usecases.score_imported_run import ScoreImportedRun, ScoreImportedRunRequest
from presentation.controllers.answer_source import (
    AnswerSource,
    EndpointInput,
    PromptOptimizationInput,
    RagEndpointInput,
)

MISSING_ENDPOINT_MESSAGE = "Enter the LLM URL."
MISSING_RAG_ENDPOINT_MESSAGE = "Enter the RAG endpoint URL."
MISSING_IMPORTED_RUN_MESSAGE = "Load a run file first."
MISSING_DATASET_MESSAGE = "Load a dataset first."
JUDGE_REQUIRED_MESSAGE = "{name} uses a judge model. Fill in the judge model URL."
UNAVAILABLE_METRIC_MESSAGE = "{name} is not available. {reason}"
IMPORT_NOT_SUPPORTED_MESSAGE = "This build cannot import runs."
HISTORY_IMPORT_NOT_SUPPORTED_MESSAGE = "This build cannot import exported results for comparison."
COMPARISON_EXPORT_NOT_SUPPORTED_MESSAGE = "This build cannot export comparisons."
UNKNOWN_RUN_MESSAGE = "Could not find the selected run in history."
NO_OFFLINE_METRICS_MESSAGE = "This category only has metrics that call the judge model."
OPTIMIZATION_NOT_SUPPORTED_MESSAGE = "This build cannot optimize prompts."
OPTIMIZATION_IMPORTED_RUN_MESSAGE = "Prompt optimization requires a live model endpoint or RAG endpoint."
OPTIMIZATION_BUSY_MESSAGE = "Wait for the current task to finish before optimizing prompts."
RUNNING_STATUS = "Running…"
SCORING_STATUS = "Scoring…"
SHUTDOWN_WAIT_MILLISECONDS = 3000

BackgroundTask = Callable[[ProgressListener, CancellationCheck], object]
CompletionHandler = Callable[[object], None]
FailureHandler = Callable[[str], None]


@dataclass(frozen=True)
class EvaluationUseCases:
    load_questions: LoadQuestions
    run_evaluation: RunEvaluation
    rescore_result: RescoreResult
    build_overview: BuildMetricOverview
    export_result: ExportResult
    load_imported_run: LoadImportedRun | None = None
    score_imported_run: ScoreImportedRun | None = None
    compare_runs: CompareRuns | None = None
    load_exported_result: LoadExportedResult | None = None
    export_comparison: ExportComparison | None = None
    optimize_prompt: OptimizePrompt | None = None


class BackgroundWorker(QThread):
    progressed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, task: BackgroundTask, parent: QObject | None = None):
        super().__init__(parent)
        self._task = task
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            outcome = self._task(self.progressed.emit, self._cancel_event.is_set)
        except EvaluationCancelledError:
            self.cancelled.emit()
        except DomainError as error:
            self.failed.emit(str(error))
        except Exception as error:
            self.failed.emit(f"Unexpected error: {error}")
        else:
            self.completed.emit(outcome)


class EvaluationController(QObject):
    dataset_loaded = Signal(str, int)
    dataset_failed = Signal(str)
    started = Signal(str, bool)
    progressed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    exported = Signal(str)
    export_failed = Signal(str)
    overview_ready = Signal(object)
    overview_failed = Signal(str)
    parameters_changed = Signal(str)
    parameters_failed = Signal(str)
    run_import_loaded = Signal(str, int, bool)
    run_import_failed = Signal(str)
    availability_changed = Signal()
    prompt_changed = Signal(object)
    prompt_failed = Signal(str)
    history_changed = Signal()
    optimization_started = Signal(int)
    optimization_progressed = Signal(int, int)
    optimization_completed = Signal(object)
    optimization_failed = Signal(str)
    optimization_cancelled = Signal()

    def __init__(self, use_cases: EvaluationUseCases, scoring_methods: Sequence[ScoringMethod]):
        super().__init__()
        self._use_cases = use_cases
        self._scoring_methods = list(scoring_methods)
        self._selected_method = self._scoring_methods[0]
        self._questions: list[Question] = []
        self._worker: BackgroundWorker | None = None
        self._last_result: EvaluationResult | None = None
        self._is_rescoring = False
        self._parameter_snapshot: tuple[ScoringMethod, dict] | None = None
        self._answer_source = AnswerSource.MODEL_ENDPOINT
        self._imported_run: ImportedRun | None = None
        self._prompt_settings = PromptSettings()
        self._run_history: list[RunRecord] = []
        self._run_counter = 0
        self._pending_source_description = ""

    @property
    def scoring_methods(self) -> list[ScoringMethod]:
        return list(self._scoring_methods)

    @property
    def selected_method(self) -> ScoringMethod:
        return self._selected_method

    @property
    def questions(self) -> list[Question]:
        return list(self._questions)

    @property
    def answer_source(self) -> AnswerSource:
        return self._answer_source

    @property
    def imported_run(self) -> ImportedRun | None:
        return self._imported_run

    @property
    def supports_run_import(self) -> bool:
        return self._use_cases.load_imported_run is not None and self._use_cases.score_imported_run is not None

    @property
    def prompt_settings(self) -> PromptSettings:
        return self._prompt_settings

    @property
    def run_history(self) -> list[RunRecord]:
        return list(self._run_history)

    @property
    def supports_history_import(self) -> bool:
        return self._use_cases.load_exported_result is not None

    @property
    def supports_comparison_export(self) -> bool:
        return self._use_cases.export_comparison is not None

    @property
    def supports_prompt_optimization(self) -> bool:
        return self._use_cases.optimize_prompt is not None

    @property
    def available_requirements(self) -> frozenset[SampleRequirement]:
        if self._last_result is not None:
            return available_requirements(
                self._questions, self._last_result.has_contexts, self._last_result.has_multiple_runs
            )
        return self._planned_requirements()

    def update_prompt_settings(self, prompt_settings: PromptSettings) -> None:
        if self._worker is not None:
            return
        self._prompt_settings = prompt_settings
        self.prompt_changed.emit(prompt_settings)
        self.availability_changed.emit()

    def reset_prompt_settings(self) -> None:
        self.update_prompt_settings(PromptSettings())

    def import_history_result(self, source: Path) -> RunRecord:
        if self._use_cases.load_exported_result is None:
            raise DomainError(HISTORY_IMPORT_NOT_SUPPORTED_MESSAGE)
        record = self._use_cases.load_exported_result.execute(source, self._scoring_methods)
        self._run_counter += 1
        unique_record = RunRecord(
            identifier=f"imported-{self._run_counter}",
            label=record.label,
            result=record.result,
            source_description=record.source_description,
        )
        self._run_history.append(unique_record)
        self.history_changed.emit()
        return unique_record

    def compare_runs(
        self, baseline_id: str, candidate_id: str, method_identifier: str | None = None
    ) -> RunComparison:
        baseline = self._find_run_record(baseline_id)
        candidate = self._find_run_record(candidate_id)
        if baseline is None or candidate is None:
            raise ComparisonError(UNKNOWN_RUN_MESSAGE)
        method = self.method_by_identifier(method_identifier) if method_identifier else None
        comparator = self._use_cases.compare_runs or CompareRuns()
        return comparator.execute(baseline, candidate, method)

    def export_comparison(self, comparison: RunComparison, destination: Path) -> None:
        if self._use_cases.export_comparison is None:
            raise DomainError(COMPARISON_EXPORT_NOT_SUPPORTED_MESSAGE)
        self._use_cases.export_comparison.execute(comparison, destination)

    def _find_run_record(self, identifier: str) -> RunRecord | None:
        return next((record for record in self._run_history if record.identifier == identifier), None)

    def missing_requirements_for(self, method: ScoringMethod) -> tuple[SampleRequirement, ...]:
        return missing_requirements(method.requirements, self.available_requirements)

    def load_dataset(self, source: Path) -> None:
        try:
            questions = self._use_cases.load_questions.execute(source)
        except DomainError as error:
            self.dataset_failed.emit(str(error))
            return
        self._questions = questions
        self._last_result = None
        self.dataset_loaded.emit(str(source), len(questions))
        self.availability_changed.emit()

    def set_answer_source(self, source: AnswerSource) -> None:
        if source is self._answer_source or self._worker is not None:
            return
        self._answer_source = source
        self._last_result = None
        self.availability_changed.emit()

    def load_imported_run(self, source: Path) -> None:
        if not self.supports_run_import:
            self.run_import_failed.emit(IMPORT_NOT_SUPPORTED_MESSAGE)
            return
        try:
            imported_run = self._use_cases.load_imported_run.execute(source)
        except DomainError as error:
            self.run_import_failed.emit(str(error))
            return
        self._imported_run = imported_run
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            self._last_result = None
        self.run_import_loaded.emit(imported_run.source_name, len(imported_run.answers), imported_run.has_contexts)
        self.availability_changed.emit()

    def method_by_identifier(self, identifier: str) -> ScoringMethod | None:
        return next((candidate for candidate in self._scoring_methods if candidate.identifier == identifier), None)

    def update_method_parameters(self, identifier: str, values: ParameterValues) -> None:
        self._change_parameters(identifier, lambda method: method.update_parameters(values))

    def reset_method_parameters(self, identifier: str) -> None:
        self._change_parameters(identifier, lambda method: method.reset_parameters())

    def select_method(self, identifier: str) -> None:
        method = self.method_by_identifier(identifier)
        if method is None or method is self._selected_method or self._worker is not None:
            return
        if self.missing_requirements_for(method):
            return
        self._selected_method = method
        if self._last_result is not None:
            self._launch_rescoring(self._last_result, method)

    def start_evaluation(
        self,
        endpoint_url: str,
        api_key: str,
        model_name: str,
        rag_input: RagEndpointInput | None = None,
    ) -> None:
        if self._worker is not None:
            return
        model_input = EndpointInput(endpoint_url, api_key, model_name)
        problem = self._find_start_problem(model_input, rag_input)
        if problem is not None:
            self.failed.emit(problem)
            return
        active_prompt = self._active_prompt_for_run()
        settings = self._model_settings(model_input, active_prompt)
        judge_settings = settings.without_prompt() if settings is not None else None
        for scoring_method in self._scoring_methods:
            scoring_method.configure(judge_settings)
        self._pending_source_description = self._describe_source(model_input, rag_input)
        task, status_text = self._build_run_task(settings, rag_input, active_prompt)
        self._last_result = None
        self._is_rescoring = False
        self._launch_worker(
            task,
            self._handle_completed,
            self._handle_failed,
            status_text=status_text,
            is_cancellable=True,
        )

    def _find_start_problem(self, model_input: EndpointInput, rag_input: RagEndpointInput | None) -> str | None:
        if not self._questions:
            return MISSING_DATASET_MESSAGE
        source_problem = self._find_source_problem(model_input, rag_input)
        if source_problem is not None:
            return source_problem
        method = self._selected_method
        missing = missing_requirements(method.requirements, self._planned_requirements())
        if missing:
            return UNAVAILABLE_METRIC_MESSAGE.format(
                name=method.display_name, reason=REQUIREMENT_DESCRIPTIONS[missing[0]]
            )
        if method.uses_language_model and not model_input.url.strip():
            return JUDGE_REQUIRED_MESSAGE.format(name=method.display_name)
        return None

    def _find_source_problem(self, model_input: EndpointInput, rag_input: RagEndpointInput | None) -> str | None:
        if self._answer_source is AnswerSource.MODEL_ENDPOINT and not model_input.url.strip():
            return MISSING_ENDPOINT_MESSAGE
        if self._answer_source is AnswerSource.RAG_ENDPOINT and (rag_input is None or not rag_input.url.strip()):
            return MISSING_RAG_ENDPOINT_MESSAGE
        if self._answer_source is AnswerSource.IMPORTED_RUN and self._imported_run is None:
            return MISSING_IMPORTED_RUN_MESSAGE
        return None

    def _active_prompt_for_run(self) -> PromptSettings | None:
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            return None
        return None if self._prompt_settings.is_default else self._prompt_settings

    def _describe_source(self, model_input: EndpointInput, rag_input: RagEndpointInput | None) -> str:
        if self._answer_source is AnswerSource.IMPORTED_RUN and self._imported_run is not None:
            return self._imported_run.source_name
        if self._answer_source is AnswerSource.RAG_ENDPOINT and rag_input is not None:
            return rag_input.url.strip()
        return model_input.model_name.strip() or model_input.url.strip()

    def _model_settings(
        self, model_input: EndpointInput, prompt: PromptSettings | None = None
    ) -> LanguageModelSettings | None:
        if not model_input.url.strip():
            return None
        return LanguageModelSettings(
            endpoint_url=model_input.url.strip(),
            api_key=model_input.api_key.strip() or None,
            model_name=model_input.model_name.strip() or None,
            prompt=prompt if self._answer_source is AnswerSource.MODEL_ENDPOINT else None,
        )

    def _build_run_task(
        self,
        settings: LanguageModelSettings | None,
        rag_input: RagEndpointInput | None,
        prompt: PromptSettings | None = None,
    ) -> tuple[BackgroundTask, str]:
        questions = tuple(self._questions)
        method = self._selected_method
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            request = ScoreImportedRunRequest(self._imported_run, questions, method)
            score_imported_run = self._use_cases.score_imported_run
            return (
                lambda on_progress, is_cancelled: score_imported_run.execute(request, on_progress, is_cancelled),
                SCORING_STATUS,
            )
        rag_settings = (
            self._rag_settings(rag_input, prompt) if self._answer_source is AnswerSource.RAG_ENDPOINT else None
        )
        request = EvaluationRequest(settings, questions, method, rag_settings)
        run_evaluation = self._use_cases.run_evaluation
        return (
            lambda on_progress, is_cancelled: run_evaluation.execute(request, on_progress, is_cancelled),
            RUNNING_STATUS,
        )

    def _rag_settings(self, rag_input: RagEndpointInput, prompt: PromptSettings | None = None) -> RagEndpointSettings:
        return RagEndpointSettings(
            endpoint_url=rag_input.url.strip(),
            api_key=rag_input.api_key.strip() or None,
            answer_field=rag_input.answer_field.strip() or DEFAULT_ANSWER_FIELD,
            contexts_field=rag_input.contexts_field.strip() or DEFAULT_CONTEXTS_FIELD,
            prompt=prompt,
        )

    def _planned_requirements(self) -> frozenset[SampleRequirement]:
        return available_requirements(
            self._questions, self._planned_contexts(), self._planned_multiple_runs()
        )

    def _planned_contexts(self) -> bool:
        if self._answer_source is AnswerSource.RAG_ENDPOINT:
            return True
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            return self._imported_run is not None and self._imported_run.has_contexts
        return False

    def _planned_multiple_runs(self) -> bool:
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            return self._imported_run is not None and self._imported_run.has_multiple_runs
        return self._prompt_settings.runs_per_question > 1

    def cancel_evaluation(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def shutdown(self) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.cancel()
        if not worker.wait(SHUTDOWN_WAIT_MILLISECONDS):
            worker.terminate()
            worker.wait()

    def available_chart_groups(self) -> tuple[MetricGroup, ...]:
        if self._last_result is None:
            return ()
        return self._use_cases.build_overview.available_groups(self._last_result, self._scoring_methods)

    def chart_group_unavailable_reason(self, group: MetricGroup) -> str:
        offline_methods = [
            method for method in self._scoring_methods if method.metric_group is group and not method.uses_language_model
        ]
        if not offline_methods:
            return NO_OFFLINE_METRICS_MESSAGE
        closest = min(offline_methods, key=lambda method: len(self.missing_requirements_for(method)))
        return " ".join(
            REQUIREMENT_DESCRIPTIONS[requirement] for requirement in self.missing_requirements_for(closest)
        )

    def build_overview(self, group: MetricGroup | None = None) -> None:
        if self._worker is not None or self._last_result is None:
            return
        result = self._last_result
        self._launch_worker(
            lambda on_progress, is_cancelled: self._use_cases.build_overview.execute(
                result, self._scoring_methods, group
            ),
            self._handle_overview_ready,
            self._handle_overview_failed,
        )

    def export_last_result(self, destination: Path) -> None:
        if self._last_result is None:
            return
        try:
            self._use_cases.export_result.execute(self._last_result, destination)
        except DomainError as error:
            self.export_failed.emit(str(error))
            return
        self.exported.emit(str(destination))

    def start_prompt_optimization(
        self,
        endpoint_url: str,
        api_key: str,
        model_name: str,
        options: PromptOptimizationInput,
        rag_input: RagEndpointInput | None = None,
    ) -> None:
        if self._use_cases.optimize_prompt is None:
            self.optimization_failed.emit(OPTIMIZATION_NOT_SUPPORTED_MESSAGE)
            return
        if self._worker is not None:
            self.optimization_failed.emit(OPTIMIZATION_BUSY_MESSAGE)
            return
        model_input = EndpointInput(endpoint_url, api_key, model_name)
        problem = self._find_optimization_problem(model_input, rag_input)
        if problem is not None:
            self.optimization_failed.emit(problem)
            return
        target_settings = self._model_settings(model_input, self._prompt_settings)
        rag_settings = (
            self._rag_settings(rag_input, self._prompt_settings)
            if self._answer_source is AnswerSource.RAG_ENDPOINT and rag_input is not None
            else None
        )
        reflection_settings = self._reflection_settings(model_input, options.reflection_endpoint)
        judge_settings = (
            target_settings.without_prompt()
            if target_settings is not None
            else (reflection_settings.without_prompt() if reflection_settings is not None else None)
        )
        for scoring_method in self._scoring_methods:
            scoring_method.configure(judge_settings)
        request = PromptOptimizationRequest(
            questions=tuple(self._questions),
            seed_prompt=self._prompt_settings,
            method=self._selected_method,
            target_settings=target_settings if self._answer_source is AnswerSource.MODEL_ENDPOINT else None,
            rag_settings=rag_settings,
            reflection_settings=reflection_settings,
            optimize_system_prompt=options.optimize_system_prompt,
            optimize_user_template=options.optimize_user_template,
            max_metric_calls=options.max_metric_calls,
            train_ratio=options.train_ratio,
            reflection_minibatch_size=options.reflection_minibatch_size,
        )
        optimize_use_case = self._use_cases.optimize_prompt
        self._launch_optimization_worker(
            lambda on_progress, is_cancelled: optimize_use_case.execute(request, on_progress, is_cancelled),
            options.max_metric_calls,
        )

    def _find_optimization_problem(
        self, model_input: EndpointInput, rag_input: RagEndpointInput | None
    ) -> str | None:
        if not self._questions:
            return MISSING_DATASET_MESSAGE
        if self._answer_source is AnswerSource.IMPORTED_RUN:
            return OPTIMIZATION_IMPORTED_RUN_MESSAGE
        return self._find_start_problem(model_input, rag_input)

    def _reflection_settings(
        self, model_input: EndpointInput, reflection_input: EndpointInput | None
    ) -> LanguageModelSettings | None:
        if reflection_input is not None and reflection_input.url.strip():
            return LanguageModelSettings(
                endpoint_url=reflection_input.url.strip(),
                api_key=reflection_input.api_key.strip() or None,
                model_name=reflection_input.model_name.strip() or None,
            )
        if model_input.url.strip():
            return LanguageModelSettings(
                endpoint_url=model_input.url.strip(),
                api_key=model_input.api_key.strip() or None,
                model_name=model_input.model_name.strip() or None,
            )
        return None

    def _launch_optimization_worker(self, task: BackgroundTask, max_metric_calls: int) -> None:
        worker = BackgroundWorker(task, parent=self)
        worker.progressed.connect(self.optimization_progressed)
        worker.completed.connect(self._handle_optimization_completed)
        worker.failed.connect(self._handle_optimization_failed)
        worker.cancelled.connect(self._handle_optimization_cancelled)
        worker.finished.connect(self._release_worker)
        self._worker = worker
        self.optimization_started.emit(max_metric_calls)
        worker.start()

    def _handle_optimization_completed(self, result: object) -> None:
        if isinstance(result, PromptOptimizationResult):
            self.optimization_completed.emit(result)

    def _handle_optimization_failed(self, message: str) -> None:
        self.optimization_failed.emit(message)

    def _handle_optimization_cancelled(self) -> None:
        self.optimization_cancelled.emit()

    def _change_parameters(self, identifier: str, apply_change: Callable[[ScoringMethod], None]) -> None:
        method = self.method_by_identifier(identifier)
        if method is None or self._worker is not None:
            return
        snapshot = method.parameters
        try:
            apply_change(method)
        except InvalidParameterError as error:
            self.parameters_failed.emit(str(error))
            return
        self.parameters_changed.emit(identifier)
        if self._last_result is not None and method is self._selected_method:
            self._parameter_snapshot = (method, snapshot)
            self._launch_rescoring(self._last_result, method)

    def _restore_parameter_snapshot(self) -> None:
        if self._parameter_snapshot is None:
            return
        method, snapshot = self._parameter_snapshot
        self._parameter_snapshot = None
        method.update_parameters(snapshot)
        self.parameters_changed.emit(method.identifier)

    def _launch_rescoring(self, result: EvaluationResult, method: ScoringMethod) -> None:
        self._is_rescoring = True
        self._launch_worker(
            lambda on_progress, is_cancelled: self._use_cases.rescore_result.execute(result, method, on_progress),
            self._handle_completed,
            self._handle_failed,
            status_text=SCORING_STATUS,
        )

    def _launch_worker(
        self,
        task: BackgroundTask,
        on_completed: CompletionHandler,
        on_failed: FailureHandler,
        status_text: str | None = None,
        is_cancellable: bool = False,
    ) -> None:
        worker = BackgroundWorker(task, parent=self)
        worker.progressed.connect(self.progressed)
        worker.completed.connect(on_completed)
        worker.failed.connect(on_failed)
        worker.cancelled.connect(self.cancelled)
        worker.finished.connect(self._release_worker)
        self._worker = worker
        if status_text is not None:
            self.started.emit(status_text, is_cancellable)
        worker.start()

    def _handle_completed(self, result: EvaluationResult) -> None:
        was_rescoring = self._is_rescoring
        self._last_result = result
        self._is_rescoring = False
        self._parameter_snapshot = None
        self._record_history(result, was_rescoring)
        self.completed.emit(result)

    def _record_history(self, result: EvaluationResult, was_rescoring: bool) -> None:
        if was_rescoring and self._run_history:
            latest = self._run_history[-1]
            self._run_history[-1] = RunRecord(
                latest.identifier, latest.label, result, latest.source_description
            )
            self.history_changed.emit()
            return
        self._run_counter += 1
        prompt_label = result.prompt.label.strip() if result.prompt is not None else ""
        label = prompt_label or f"Run #{self._run_counter}"
        self._run_history.append(
            RunRecord(
                identifier=f"run-{self._run_counter}",
                label=label,
                result=result,
                source_description=self._pending_source_description,
            )
        )
        self.history_changed.emit()

    def _handle_failed(self, message: str) -> None:
        self._restore_parameter_snapshot()
        self.failed.emit(message)
        if self._is_rescoring and self._last_result is not None:
            self._is_rescoring = False
            self._selected_method = self._last_result.method
            self.completed.emit(self._last_result)

    def _handle_overview_ready(self, overview: object) -> None:
        self.overview_ready.emit(overview)

    def _handle_overview_failed(self, message: str) -> None:
        self.overview_failed.emit(message)

    def _release_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
        self._worker = None
