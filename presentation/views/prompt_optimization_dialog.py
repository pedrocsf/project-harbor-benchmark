from collections.abc import Callable

from PySide6.QtCore import QLocale, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from domain.entities.prompt_optimization import (
    DEFAULT_MAX_METRIC_CALLS,
    DEFAULT_MINIBATCH_SIZE,
    DEFAULT_TRAIN_RATIO,
    MAXIMUM_MAX_METRIC_CALLS,
    MAXIMUM_MINIBATCH_SIZE,
    MAXIMUM_TRAIN_RATIO,
    MINIMUM_MAX_METRIC_CALLS,
    MINIMUM_MINIBATCH_SIZE,
    MINIMUM_TRAIN_RATIO,
    OptimizationCandidate,
    PromptOptimizationResult,
)
from presentation.controllers.answer_source import EndpointInput, PromptOptimizationInput, RagEndpointInput
from presentation.controllers.evaluation_controller import EvaluationController
from presentation.views.branding import ERROR_COLOR, SECONDARY_TEXT_COLOR, SUCCESS_COLOR
from presentation.views.theme import MAIN_WINDOW_STYLE

WINDOW_TITLE = "Optimize prompt (GEPA)"
DIALOG_WIDTH = 860
DIALOG_HEIGHT = 760
DIALOG_MIN_WIDTH = 720
DIALOG_MIN_HEIGHT = 600
CONTENT_MARGIN = 20
SECTION_SPACING = 14
FIELD_SPACING = 6
CARD_PADDING = 12
SPINBOX_TEXT_MARGINS = (12, 0, 12, 0)
PROMPT_PREVIEW_HEIGHT = 88
TABLE_MIN_HEIGHT = 150
CANDIDATE_TABLE_HEADERS = ("#", "Val score", "Eval calls", "System prompt")
CANDIDATE_PROMPT_SNIPPET_LIMIT = 140
INTRO_TEXT = (
    "GEPA (Genetic-Pareto Reflective Prompt Evolution) splits your dataset into train and validation sets, "
    "reflects on evaluation errors, and evolves your prompt against the selected metric."
)
REFLECTION_HINT = "Optional. Leave blank to reuse the main model/judge endpoint for reflection."
REFLECTION_URL_PLACEHOLDER = "Same as main model endpoint"
OPTIONAL_PLACEHOLDER = "Optional"
OPTIMIZE_BUTTON_TEXT = "Optimize with GEPA"
STOP_BUTTON_TEXT = "Stop optimization"
APPLY_BUTTON_TEXT = "Apply optimized prompt"
CLOSE_BUTTON_TEXT = "Close"
DEFAULT_STATUS_TEXT = "Ready to optimize the current prompt."
RUNNING_STATUS_TEMPLATE = "Optimizing · {completed} of {total} metric calls…"
COMPLETED_STATUS_TEMPLATE = (
    "Done ({method}) · train {train} / val {val} · {calls} calls · {delta}"
)
CANCELLED_STATUS_TEXT = "Optimization cancelled."


def _format_signed_delta(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.3f}"


def _delta_color(value: float) -> str:
    if value > 1e-6:
        return SUCCESS_COLOR
    if value < -1e-6:
        return ERROR_COLOR
    return SECONDARY_TEXT_COLOR


def _snippet(text: str, limit: int = CANDIDATE_PROMPT_SNIPPET_LIMIT) -> str:
    normalized = " ".join(text.split())
    if not normalized:
        return "(empty)"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1] + "…"


class PromptOptimizationDialog(QDialog):
    def __init__(
        self,
        controller: EvaluationController,
        endpoint_provider: Callable[[], tuple[str, str, str, RagEndpointInput | None]],
    ):
        super().__init__()
        self._controller = controller
        self._endpoint_provider = endpoint_provider
        self._last_result: PromptOptimizationResult | None = None
        self.setObjectName("promptOptimizationDialog")
        self.setStyleSheet(MAIN_WINDOW_STYLE)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(DIALOG_WIDTH, DIALOG_HEIGHT)
        self.setMinimumSize(DIALOG_MIN_WIDTH, DIALOG_MIN_HEIGHT)
        self._build_interface()
        self._connect_controller()

    @property
    def last_result(self) -> PromptOptimizationResult | None:
        return self._last_result

    def optimization_input(self) -> PromptOptimizationInput:
        reflection_url = self._reflection_url_input.text().strip()
        reflection_endpoint = (
            EndpointInput(
                url=reflection_url,
                api_key=self._reflection_api_key_input.text().strip(),
                model_name=self._reflection_model_input.text().strip(),
            )
            if reflection_url
            else None
        )
        return PromptOptimizationInput(
            optimize_system_prompt=self._optimize_system_checkbox.isChecked(),
            optimize_user_template=self._optimize_template_checkbox.isChecked(),
            max_metric_calls=int(self._max_calls_spin.value()),
            train_ratio=float(self._train_percent_spin.value()) / 100.0,
            reflection_minibatch_size=int(self._minibatch_spin.value()),
            reflection_endpoint=reflection_endpoint,
        )

    def _build_interface(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_scroll_area(), stretch=1)
        layout.addWidget(self._build_footer())
        self.setLayout(layout)

    def _build_scroll_area(self) -> QScrollArea:
        content = QWidget()
        content.setObjectName("parametersContent")
        layout = QVBoxLayout()
        layout.setContentsMargins(CONTENT_MARGIN, CONTENT_MARGIN, CONTENT_MARGIN, CONTENT_MARGIN)
        layout.setSpacing(SECTION_SPACING)
        intro = QLabel(INTRO_TEXT)
        intro.setObjectName("hintLabel")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        layout.addLayout(self._build_options_section())
        layout.addLayout(self._build_reflection_section())
        layout.addLayout(self._build_progress_section())
        layout.addWidget(self._build_error_label())
        layout.addWidget(self._build_results_section())
        layout.addStretch(1)
        content.setLayout(layout)
        scroll = QScrollArea()
        scroll.setObjectName("parametersScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_options_section(self) -> QVBoxLayout:
        self._optimize_system_checkbox = QCheckBox("Optimize system prompt")
        self._optimize_system_checkbox.setObjectName("parameterCheckbox")
        self._optimize_system_checkbox.setChecked(True)
        self._optimize_template_checkbox = QCheckBox("Optimize user prompt template (keeps {question})")
        self._optimize_template_checkbox.setObjectName("parameterCheckbox")
        self._optimize_template_checkbox.setChecked(False)

        checks_row = QHBoxLayout()
        checks_row.setSpacing(18)
        checks_row.addWidget(self._optimize_system_checkbox)
        checks_row.addWidget(self._optimize_template_checkbox)
        checks_row.addStretch(1)

        self._max_calls_spin = self._build_spinbox(
            MINIMUM_MAX_METRIC_CALLS, MAXIMUM_MAX_METRIC_CALLS, DEFAULT_MAX_METRIC_CALLS
        )
        self._train_percent_spin = self._build_spinbox(
            int(MINIMUM_TRAIN_RATIO * 100),
            int(MAXIMUM_TRAIN_RATIO * 100),
            int(DEFAULT_TRAIN_RATIO * 100),
            suffix="%",
        )
        self._minibatch_spin = self._build_spinbox(
            MINIMUM_MINIBATCH_SIZE, MAXIMUM_MINIBATCH_SIZE, DEFAULT_MINIBATCH_SIZE
        )

        params_row = QHBoxLayout()
        params_row.setSpacing(12)
        params_row.addLayout(self._labeled_widget("Max metric calls", self._max_calls_spin), stretch=1)
        params_row.addLayout(self._labeled_widget("Train split", self._train_percent_spin), stretch=1)
        params_row.addLayout(self._labeled_widget("Reflection minibatch", self._minibatch_spin), stretch=1)

        section = QVBoxLayout()
        section.setSpacing(10)
        section.addLayout(checks_row)
        section.addLayout(params_row)
        return section

    def _build_reflection_section(self) -> QVBoxLayout:
        title = QLabel("REFLECTION MODEL (OPTIONAL)")
        title.setObjectName("sectionTitle")
        hint = QLabel(REFLECTION_HINT)
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)

        self._reflection_url_input = QLineEdit()
        self._reflection_url_input.setPlaceholderText(REFLECTION_URL_PLACEHOLDER)
        self._reflection_api_key_input = QLineEdit()
        self._reflection_api_key_input.setPlaceholderText(OPTIONAL_PLACEHOLDER)
        self._reflection_api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._reflection_model_input = QLineEdit()
        self._reflection_model_input.setPlaceholderText(OPTIONAL_PLACEHOLDER)

        fields = QHBoxLayout()
        fields.setSpacing(10)
        fields.addLayout(self._labeled_widget("URL", self._reflection_url_input), stretch=2)
        fields.addLayout(self._labeled_widget("API key", self._reflection_api_key_input), stretch=1)
        fields.addLayout(self._labeled_widget("Model", self._reflection_model_input), stretch=1)

        section = QVBoxLayout()
        section.setSpacing(FIELD_SPACING)
        section.addWidget(title)
        section.addWidget(hint)
        section.addLayout(fields)
        return section

    def _build_progress_section(self) -> QVBoxLayout:
        self._optimize_button = QPushButton(OPTIMIZE_BUTTON_TEXT)
        self._optimize_button.setObjectName("primaryButton")
        self._optimize_button.clicked.connect(self._on_optimize_clicked)
        self._stop_button = QPushButton(STOP_BUTTON_TEXT)
        self._stop_button.setObjectName("stopButton")
        self._stop_button.clicked.connect(self._controller.cancel_evaluation)
        self._stop_button.hide()

        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setValue(0)
        self._status_label = QLabel(DEFAULT_STATUS_TEXT)
        self._status_label.setObjectName("statusLabel")
        self._status_label.setWordWrap(True)

        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(self._optimize_button)
        controls.addWidget(self._stop_button)
        controls.addWidget(self._progress_bar, stretch=1)

        section = QVBoxLayout()
        section.setSpacing(8)
        section.addLayout(controls)
        section.addWidget(self._status_label)
        return section

    def _build_error_label(self) -> QLabel:
        self._error_label = QLabel()
        self._error_label.setObjectName("parametersError")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        return self._error_label

    def _build_results_section(self) -> QWidget:
        self._results_container = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SECTION_SPACING)
        layout.addLayout(self._build_summary_cards())

        self._best_system_preview = QPlainTextEdit()
        self._best_system_preview.setReadOnly(True)
        self._best_system_preview.setFixedHeight(PROMPT_PREVIEW_HEIGHT)
        self._best_template_preview = QPlainTextEdit()
        self._best_template_preview.setReadOnly(True)
        self._best_template_preview.setFixedHeight(PROMPT_PREVIEW_HEIGHT)

        previews = QHBoxLayout()
        previews.setSpacing(12)
        previews.addLayout(self._labeled_widget("Best system prompt", self._best_system_preview), stretch=1)
        previews.addLayout(self._labeled_widget("Best user template", self._best_template_preview), stretch=1)
        layout.addLayout(previews)

        candidates_heading = QLabel("CANDIDATES")
        candidates_heading.setObjectName("sectionTitle")
        layout.addWidget(candidates_heading)
        layout.addWidget(self._build_candidates_table())

        self._results_container.setLayout(layout)
        self._results_container.hide()
        return self._results_container

    def _build_summary_cards(self) -> QHBoxLayout:
        self._summary_values: dict[str, QLabel] = {}
        specs = (
            ("seed_score", "Seed val score", False),
            ("best_score", "Best val score", False),
            ("delta", "Delta", True),
            ("calls", "Metric calls", False),
            ("candidates", "Candidates", False),
        )
        row = QHBoxLayout()
        row.setSpacing(10)
        for key, caption, is_primary in specs:
            caption_label = QLabel(caption)
            caption_label.setObjectName("metricCaption")
            value_label = QLabel("—")
            value_label.setObjectName("metricValue")
            self._summary_values[key] = value_label
            card_layout = QVBoxLayout()
            card_layout.setContentsMargins(CARD_PADDING, CARD_PADDING, CARD_PADDING, CARD_PADDING)
            card_layout.setSpacing(4)
            card_layout.addWidget(caption_label)
            card_layout.addWidget(value_label)
            card = QFrame()
            card.setObjectName("metricCard")
            card.setProperty("primary", is_primary)
            card.setLayout(card_layout)
            row.addWidget(card, stretch=1)
        return row

    def _build_candidates_table(self) -> QTableWidget:
        self._candidates_table = QTableWidget(0, len(CANDIDATE_TABLE_HEADERS))
        self._candidates_table.setHorizontalHeaderLabels(list(CANDIDATE_TABLE_HEADERS))
        self._candidates_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._candidates_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._candidates_table.setWordWrap(True)
        self._candidates_table.setShowGrid(False)
        self._candidates_table.verticalHeader().setVisible(False)
        self._candidates_table.setMinimumHeight(TABLE_MIN_HEIGHT)
        header = self._candidates_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._candidates_table.setColumnWidth(0, 48)
        self._candidates_table.setColumnWidth(1, 90)
        self._candidates_table.setColumnWidth(2, 90)
        return self._candidates_table

    def _build_footer(self) -> QFrame:
        self._apply_button = QPushButton(APPLY_BUTTON_TEXT)
        self._apply_button.setObjectName("applyOptimizedPromptButton")
        self._apply_button.setEnabled(False)
        self._apply_button.clicked.connect(self._on_apply_clicked)
        close_button = QPushButton(CLOSE_BUTTON_TEXT)
        close_button.clicked.connect(self.close)
        layout = QHBoxLayout()
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addStretch(1)
        layout.addWidget(self._apply_button)
        layout.addWidget(close_button)
        footer = QFrame()
        footer.setObjectName("parametersFooter")
        footer.setLayout(layout)
        return footer

    def _build_spinbox(self, minimum: int, maximum: int, value: int, suffix: str = "") -> QSpinBox:
        spin = QSpinBox()
        spin.setLocale(QLocale.c())
        spin.lineEdit().setTextMargins(*SPINBOX_TEXT_MARGINS)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        if suffix:
            spin.setSuffix(suffix)
        return spin

    def _labeled_widget(self, caption: str, widget: QWidget) -> QVBoxLayout:
        label = QLabel(caption)
        label.setObjectName("fieldLabel")
        box = QVBoxLayout()
        box.setSpacing(FIELD_SPACING)
        box.addWidget(label)
        box.addWidget(widget)
        return box

    def _connect_controller(self) -> None:
        self._controller.optimization_started.connect(self._on_started)
        self._controller.optimization_progressed.connect(self._on_progressed)
        self._controller.optimization_completed.connect(self._on_completed)
        self._controller.optimization_failed.connect(self._on_failed)
        self._controller.optimization_cancelled.connect(self._on_cancelled)

    def _on_optimize_clicked(self) -> None:
        self._clear_error()
        endpoint_url, api_key, model_name, rag_input = self._endpoint_provider()
        self._controller.start_prompt_optimization(
            endpoint_url, api_key, model_name, self.optimization_input(), rag_input
        )

    def _on_started(self, max_calls: int) -> None:
        self._clear_error()
        self._set_running(True)
        self._progress_bar.setMaximum(max(max_calls, 1))
        self._progress_bar.setValue(0)
        self._status_label.setText(RUNNING_STATUS_TEMPLATE.format(completed=0, total=max_calls))

    def _on_progressed(self, completed: int, total: int) -> None:
        self._progress_bar.setMaximum(max(total, 1))
        self._progress_bar.setValue(completed)
        self._status_label.setText(RUNNING_STATUS_TEMPLATE.format(completed=completed, total=total))

    def _on_completed(self, result: PromptOptimizationResult) -> None:
        self._last_result = result
        self._set_running(False)
        self._progress_bar.setMaximum(max(result.total_metric_calls, 1))
        self._progress_bar.setValue(result.total_metric_calls)
        self._status_label.setText(
            COMPLETED_STATUS_TEMPLATE.format(
                method=result.method_name,
                train=result.train_count,
                val=result.validation_count,
                calls=result.total_metric_calls,
                delta=_format_signed_delta(result.score_delta),
            )
        )
        self._show_result(result)

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self._error_label.setText(message)
        self._error_label.show()

    def _on_cancelled(self) -> None:
        self._set_running(False)
        self._status_label.setText(CANCELLED_STATUS_TEXT)

    def _on_apply_clicked(self) -> None:
        if self._last_result is None:
            return
        self._controller.update_prompt_settings(self._last_result.best_prompt)
        self.accept()

    def _set_running(self, is_running: bool) -> None:
        self._optimize_button.setVisible(not is_running)
        self._stop_button.setVisible(is_running)
        for widget in (
            self._optimize_system_checkbox,
            self._optimize_template_checkbox,
            self._max_calls_spin,
            self._train_percent_spin,
            self._minibatch_spin,
            self._reflection_url_input,
            self._reflection_api_key_input,
            self._reflection_model_input,
        ):
            widget.setEnabled(not is_running)
        self._apply_button.setEnabled((not is_running) and self._last_result is not None)

    def _show_result(self, result: PromptOptimizationResult) -> None:
        self._summary_values["seed_score"].setText(f"{result.seed_validation_score:.3f}")
        self._summary_values["best_score"].setText(f"{result.best_validation_score:.3f}")
        self._summary_values["delta"].setText(_format_signed_delta(result.score_delta))
        self._summary_values["delta"].setStyleSheet(f"color: {_delta_color(result.score_delta)};")
        self._summary_values["calls"].setText(str(result.total_metric_calls))
        self._summary_values["candidates"].setText(str(result.candidate_count))
        self._best_system_preview.setPlainText(result.best_prompt.system_prompt)
        self._best_template_preview.setPlainText(result.best_prompt.user_prompt_template)
        self._populate_candidates(result.candidates)
        self._results_container.show()
        self._apply_button.setEnabled(True)

    def _populate_candidates(self, candidates: tuple[OptimizationCandidate, ...]) -> None:
        self._candidates_table.setRowCount(len(candidates))
        for row_index, candidate in enumerate(candidates):
            self._candidates_table.setItem(row_index, 0, QTableWidgetItem(str(candidate.index)))
            self._candidates_table.setItem(row_index, 1, QTableWidgetItem(f"{candidate.validation_score:.3f}"))
            self._candidates_table.setItem(row_index, 2, QTableWidgetItem(str(candidate.discovery_eval_count)))
            self._candidates_table.setItem(
                row_index, 3, QTableWidgetItem(_snippet(candidate.prompt.system_prompt))
            )
        self._candidates_table.resizeRowsToContents()

    def _clear_error(self) -> None:
        self._error_label.clear()
        self._error_label.hide()
