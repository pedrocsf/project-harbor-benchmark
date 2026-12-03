from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from domain.entities.prompt_settings import PromptSettings
from domain.entities.run_history import ComparisonStatus, QuestionComparisonRow, RunComparison, RunRecord
from domain.errors import DomainError
from presentation.controllers.evaluation_controller import EvaluationController
from presentation.views.branding import ERROR_COLOR, SECONDARY_TEXT_COLOR, SUCCESS_COLOR
from presentation.views.theme import MAIN_WINDOW_STYLE
from presentation.views.themed_combo_box import ThemedComboBox

WINDOW_TITLE = "Compare runs (A/B)"
DIALOG_WIDTH = 1120
DIALOG_HEIGHT = 740
DIALOG_MIN_WIDTH = 900
DIALOG_MIN_HEIGHT = 580
CONTENT_MARGIN = 20
SECTION_SPACING = 14
CARD_PADDING = 12
IMPORT_FILTERS = "JSON result files (*.json);;All files (*)"
EXPORT_FILTERS = {"JSON (*.json)": ".json", "CSV (*.csv)": ".csv"}
DEFAULT_EXPORT_NAME = "comparison.json"
ALL_FILTER = "all"
FILTER_OPTIONS = (
    (ALL_FILTER, "All questions"),
    (ComparisonStatus.IMPROVED.value, "Improved"),
    (ComparisonStatus.REGRESSED.value, "Regressed"),
    (ComparisonStatus.TIED.value, "Tied"),
)
TABLE_HEADERS = ("#", "Question", "Baseline (A)", "Score A", "Candidate (B)", "Score B", "Delta")
SCORE_COLUMN_A = 3
SCORE_COLUMN_B = 5
DELTA_COLUMN = 6
NUMBER_COLUMN = 0
NUMBER_COLUMN_WIDTH = 52
SCORE_COLUMN_WIDTH = 86
DELTA_COLUMN_WIDTH = 92
NEED_TWO_RUNS_MESSAGE = (
    "Run at least two evaluations or click 'Import JSON…' to load a saved baseline and compare prompts side by side."
)


def _format_signed(value: float, suffix: str = "", decimals: int = 3) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{decimals}f}{suffix}"


def _delta_color(value: float) -> str:
    if value > 1e-6:
        return SUCCESS_COLOR
    if value < -1e-6:
        return ERROR_COLOR
    return SECONDARY_TEXT_COLOR


def _format_prompt_block(record: RunRecord) -> str:
    prompt = record.result.prompt
    lines = [f"{record.label}  ·  {record.source_description or record.result.method.display_name}"]
    if prompt is None or prompt.is_default:
        lines.append("Prompt: Default (raw question, 1 run)")
        return "\n".join(lines)
    if prompt.has_system_prompt:
        lines.append(f"System: {prompt.system_prompt}")
    if prompt.has_custom_template:
        lines.append(f"User template: {prompt.user_prompt_template}")
    details = [f"Runs: {prompt.runs_per_question}"]
    if prompt.set_temperature:
        details.append(f"Temperature: {prompt.temperature:.1f}")
    lines.append(" · ".join(details))
    return "\n".join(lines)


class RunComparisonDialog(QDialog):
    def __init__(self, controller: EvaluationController):
        super().__init__()
        self._controller = controller
        self._current_comparison: RunComparison | None = None
        self._last_directory = Path.home()
        self.setObjectName("runComparisonDialog")
        self.setStyleSheet(MAIN_WINDOW_STYLE)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(DIALOG_WIDTH, DIALOG_HEIGHT)
        self.setMinimumSize(DIALOG_MIN_WIDTH, DIALOG_MIN_HEIGHT)
        self._build_interface()
        self._controller.history_changed.connect(self.refresh_history)
        self.refresh_history()

    @property
    def current_comparison(self) -> RunComparison | None:
        return self._current_comparison

    def refresh_history(self) -> None:
        previous_baseline = self._baseline_combo.currentData()
        previous_candidate = self._candidate_combo.currentData()
        records = self._controller.run_history

        self._baseline_combo.blockSignals(True)
        self._candidate_combo.blockSignals(True)
        self._baseline_combo.clear()
        self._candidate_combo.clear()
        for record in records:
            caption = f"{record.label} ({record.result.evaluated_at.strftime('%H:%M:%S')})"
            self._baseline_combo.addItem(caption, record.identifier)
            self._candidate_combo.addItem(caption, record.identifier)

        self._restore_selection(records, previous_baseline, previous_candidate)
        self._baseline_combo.blockSignals(False)
        self._candidate_combo.blockSignals(False)
        self._update_comparison()

    def _restore_selection(
        self,
        records: list[RunRecord],
        previous_baseline: object,
        previous_candidate: object,
    ) -> None:
        if not records:
            return
        baseline_index = self._baseline_combo.findData(previous_baseline)
        candidate_index = self._candidate_combo.findData(previous_candidate)
        if baseline_index >= 0 and candidate_index >= 0 and (baseline_index != candidate_index or len(records) < 2):
            self._baseline_combo.setCurrentIndex(baseline_index)
            self._candidate_combo.setCurrentIndex(candidate_index)
            return
        if len(records) >= 2:
            self._baseline_combo.setCurrentIndex(len(records) - 2)
            self._candidate_combo.setCurrentIndex(len(records) - 1)
            return
        self._baseline_combo.setCurrentIndex(0)
        self._candidate_combo.setCurrentIndex(0)

    def _build_interface(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_toolbar())
        body = QVBoxLayout()
        body.setContentsMargins(CONTENT_MARGIN, CONTENT_MARGIN, CONTENT_MARGIN, CONTENT_MARGIN)
        body.setSpacing(SECTION_SPACING)
        self._status_banner = QLabel()
        self._status_banner.setObjectName("hintLabel")
        self._status_banner.setWordWrap(True)
        body.addWidget(self._status_banner)
        body.addLayout(self._build_prompt_cards())
        body.addLayout(self._build_summary_cards())
        body.addLayout(self._build_filter_bar())
        body.addWidget(self._build_table(), stretch=1)
        body_container = QFrame()
        body_container.setObjectName("content")
        body_container.setLayout(body)
        layout.addWidget(body_container, stretch=1)
        self.setLayout(layout)

    def _build_toolbar(self) -> QFrame:
        self._baseline_combo = ThemedComboBox()
        self._baseline_combo.setObjectName("baselineCombo")
        self._baseline_combo.currentIndexChanged.connect(self._update_comparison)
        self._swap_button = QPushButton("Swap A ↔ B")
        self._swap_button.setObjectName("swapRunsButton")
        self._swap_button.clicked.connect(self._on_swap_clicked)
        self._candidate_combo = ThemedComboBox()
        self._candidate_combo.setObjectName("candidateCombo")
        self._candidate_combo.currentIndexChanged.connect(self._update_comparison)
        self._metric_combo = ThemedComboBox()
        self._metric_combo.setObjectName("comparisonMetricCombo")
        for method in self._controller.scoring_methods:
            self._metric_combo.addItem(method.display_name, method.identifier)
        selected_index = self._metric_combo.findData(self._controller.selected_method.identifier)
        if selected_index >= 0:
            self._metric_combo.setCurrentIndex(selected_index)
        self._metric_combo.currentIndexChanged.connect(self._update_comparison)
        self._import_button = QPushButton("Import JSON…")
        self._import_button.setObjectName("importHistoryButton")
        self._import_button.setEnabled(self._controller.supports_history_import)
        self._import_button.clicked.connect(self._on_import_clicked)
        self._export_button = QPushButton("Export comparison…")
        self._export_button.setObjectName("exportComparisonButton")
        self._export_button.setEnabled(False)
        self._export_button.clicked.connect(self._on_export_clicked)

        layout = QHBoxLayout()
        layout.setContentsMargins(CONTENT_MARGIN, 14, CONTENT_MARGIN, 14)
        layout.setSpacing(10)
        layout.addWidget(self._labeled_combo("Baseline (A)", self._baseline_combo), stretch=1)
        layout.addWidget(self._swap_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(self._labeled_combo("Candidate (B)", self._candidate_combo), stretch=1)
        layout.addWidget(self._labeled_combo("Metric", self._metric_combo), stretch=1)
        layout.addWidget(self._import_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(self._export_button, alignment=Qt.AlignmentFlag.AlignBottom)
        bar = QFrame()
        bar.setObjectName("header")
        bar.setLayout(layout)
        return bar

    def _labeled_combo(self, caption: str, combo: ThemedComboBox) -> QFrame:
        label = QLabel(caption)
        label.setObjectName("metricCaption")
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        box.addWidget(label)
        box.addWidget(combo)
        frame = QFrame()
        frame.setLayout(box)
        return frame

    def _build_prompt_cards(self) -> QHBoxLayout:
        self._baseline_prompt_label = QLabel("—")
        self._baseline_prompt_label.setObjectName("hintLabel")
        self._baseline_prompt_label.setWordWrap(True)
        self._candidate_prompt_label = QLabel("—")
        self._candidate_prompt_label.setObjectName("hintLabel")
        self._candidate_prompt_label.setWordWrap(True)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self._wrap_prompt_card("BASELINE (A)", self._baseline_prompt_label), stretch=1)
        row.addWidget(self._wrap_prompt_card("CANDIDATE (B)", self._candidate_prompt_label), stretch=1)
        return row

    def _wrap_prompt_card(self, title: str, content_label: QLabel) -> QFrame:
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        layout = QVBoxLayout()
        layout.setContentsMargins(CARD_PADDING, CARD_PADDING, CARD_PADDING, CARD_PADDING)
        layout.setSpacing(4)
        layout.addWidget(heading)
        layout.addWidget(content_label)
        card = QFrame()
        card.setObjectName("datasetCard")
        card.setLayout(layout)
        return card

    def _build_summary_cards(self) -> QHBoxLayout:
        self._summary_values: dict[str, QLabel] = {}
        self._summary_cards: dict[str, QFrame] = {}
        specs = (
            ("baseline_avg", "Baseline avg", False),
            ("candidate_avg", "Candidate avg", False),
            ("avg_delta", "Average delta", True),
            ("improved", "Improved", False),
            ("regressed", "Regressed", False),
            ("tied", "Tied", False),
            ("latency_delta", "Latency delta", False),
            ("token_delta", "Token delta / Q", False),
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
            self._summary_cards[key] = card
            row.addWidget(card, stretch=1)
        return row

    def _build_filter_bar(self) -> QHBoxLayout:
        self._filter_combo = ThemedComboBox()
        self._filter_combo.setObjectName("comparisonFilterCombo")
        for value, label in FILTER_OPTIONS:
            self._filter_combo.addItem(label, value)
        self._filter_combo.currentIndexChanged.connect(self._render_rows)
        self._row_count_label = QLabel()
        self._row_count_label.setObjectName("hintLabel")
        row = QHBoxLayout()
        row.setSpacing(10)
        filter_label = QLabel("Show:")
        filter_label.setObjectName("fieldLabel")
        row.addWidget(filter_label)
        row.addWidget(self._filter_combo)
        row.addStretch(1)
        row.addWidget(self._row_count_label)
        return row

    def _build_table(self) -> QTableWidget:
        self._table = QTableWidget(0, len(TABLE_HEADERS))
        self._table.setHorizontalHeaderLabels(list(TABLE_HEADERS))
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.setWordWrap(True)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(NUMBER_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(SCORE_COLUMN_A, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(SCORE_COLUMN_B, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(DELTA_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._table.setColumnWidth(NUMBER_COLUMN, NUMBER_COLUMN_WIDTH)
        self._table.setColumnWidth(SCORE_COLUMN_A, SCORE_COLUMN_WIDTH)
        self._table.setColumnWidth(SCORE_COLUMN_B, SCORE_COLUMN_WIDTH)
        self._table.setColumnWidth(DELTA_COLUMN, DELTA_COLUMN_WIDTH)
        return self._table

    def _on_swap_clicked(self) -> None:
        baseline_index = self._baseline_combo.currentIndex()
        candidate_index = self._candidate_combo.currentIndex()
        self._baseline_combo.blockSignals(True)
        self._candidate_combo.blockSignals(True)
        self._baseline_combo.setCurrentIndex(candidate_index)
        self._candidate_combo.setCurrentIndex(baseline_index)
        self._baseline_combo.blockSignals(False)
        self._candidate_combo.blockSignals(False)
        self._update_comparison()

    def _on_import_clicked(self) -> None:
        selected_path, _ = QFileDialog.getOpenFileName(
            self, "Import exported result", str(self._last_directory), IMPORT_FILTERS
        )
        if not selected_path:
            return
        source = Path(selected_path)
        self._last_directory = source.parent
        try:
            self._controller.import_history_result(source)
        except DomainError as error:
            QMessageBox.critical(self, WINDOW_TITLE, str(error))

    def _on_export_clicked(self) -> None:
        if self._current_comparison is None:
            return
        selected_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Export comparison", DEFAULT_EXPORT_NAME, ";;".join(EXPORT_FILTERS)
        )
        if not selected_path:
            return
        destination = Path(selected_path)
        if not destination.suffix:
            destination = destination.with_suffix(EXPORT_FILTERS[selected_filter])
        try:
            self._controller.export_comparison(self._current_comparison, destination)
        except DomainError as error:
            QMessageBox.critical(self, WINDOW_TITLE, str(error))
            return
        self._status_banner.setText(f"Comparison saved to {destination}")
        self._status_banner.show()

    def _update_comparison(self) -> None:
        records = self._controller.run_history
        if len(records) < 2:
            self._show_empty(NEED_TWO_RUNS_MESSAGE)
            if len(records) == 1:
                self._baseline_prompt_label.setText(_format_prompt_block(records[0]))
            return
        baseline_id = self._baseline_combo.currentData()
        candidate_id = self._candidate_combo.currentData()
        method_id = self._metric_combo.currentData()
        try:
            comparison = self._controller.compare_runs(baseline_id, candidate_id, method_id)
        except DomainError as error:
            self._show_empty(str(error))
            return
        self._current_comparison = comparison
        self._status_banner.hide()
        self._export_button.setEnabled(self._controller.supports_comparison_export)
        self._baseline_prompt_label.setText(_format_prompt_block(comparison.baseline))
        self._candidate_prompt_label.setText(_format_prompt_block(comparison.candidate))
        self._fill_summary_cards(comparison)
        self._render_rows()

    def _show_empty(self, message: str) -> None:
        self._current_comparison = None
        self._export_button.setEnabled(False)
        self._status_banner.setText(message)
        self._status_banner.show()
        for label in self._summary_values.values():
            label.setText("—")
            label.setStyleSheet("")
        self._table.setRowCount(0)
        self._row_count_label.setText("")

    def _fill_summary_cards(self, comparison: RunComparison) -> None:
        self._summary_values["baseline_avg"].setText(f"{comparison.baseline_average:.3f}")
        self._summary_values["candidate_avg"].setText(f"{comparison.candidate_average:.3f}")
        self._summary_values["avg_delta"].setText(_format_signed(comparison.average_delta))
        self._summary_values["avg_delta"].setStyleSheet(f"color: {_delta_color(comparison.average_delta)};")
        self._summary_values["improved"].setText(str(comparison.improved_count))
        self._summary_values["improved"].setStyleSheet(
            f"color: {SUCCESS_COLOR};" if comparison.improved_count else ""
        )
        self._summary_values["regressed"].setText(str(comparison.regressed_count))
        self._summary_values["regressed"].setStyleSheet(
            f"color: {ERROR_COLOR};" if comparison.regressed_count else ""
        )
        self._summary_values["tied"].setText(str(comparison.tied_count))
        self._summary_values["latency_delta"].setText(
            _format_signed(comparison.latency_delta_seconds, " s", decimals=2)
        )
        has_tokens = comparison.token_delta is not None
        self._summary_cards["token_delta"].setVisible(has_tokens)
        if has_tokens:
            self._summary_values["token_delta"].setText(
                _format_signed(comparison.token_delta, " tok", decimals=0)
            )

    def _render_rows(self) -> None:
        comparison = self._current_comparison
        if comparison is None:
            return
        selected_filter = self._filter_combo.currentData()
        rows = [
            row
            for row in comparison.rows
            if selected_filter == ALL_FILTER or row.status.value == selected_filter
        ]
        self._row_count_label.setText(f"Showing {len(rows)} of {len(comparison.rows)} questions")
        self._table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            self._populate_row(row_index, row)
        self._table.resizeRowsToContents()

    def _populate_row(self, row_index: int, row: QuestionComparisonRow) -> None:
        self._table.setItem(row_index, NUMBER_COLUMN, QTableWidgetItem(str(row.question.identifier)))
        self._table.setItem(row_index, 1, QTableWidgetItem(row.question.text))
        self._table.setItem(row_index, 2, QTableWidgetItem(row.baseline_answer))
        self._table.setItem(row_index, SCORE_COLUMN_A, QTableWidgetItem(f"{row.baseline_score:.3f}"))
        self._table.setItem(row_index, 4, QTableWidgetItem(row.candidate_answer))
        self._table.setItem(row_index, SCORE_COLUMN_B, QTableWidgetItem(f"{row.candidate_score:.3f}"))
        delta_item = QTableWidgetItem(_format_signed(row.score_delta))
        delta_item.setForeground(QColor(_delta_color(row.score_delta)))
        self._table.setItem(row_index, DELTA_COLUMN, delta_item)
