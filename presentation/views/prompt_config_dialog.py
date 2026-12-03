from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from domain.entities.prompt_settings import (
    DEFAULT_USER_PROMPT_TEMPLATE,
    MAXIMUM_RUNS_PER_QUESTION,
    MAXIMUM_TEMPERATURE,
    MINIMUM_RUNS_PER_QUESTION,
    MINIMUM_TEMPERATURE,
    SAMPLE_QUESTION_TEXT,
    PromptSettings,
)
from domain.errors import InvalidPromptTemplateError
from presentation.views.theme import MAIN_WINDOW_STYLE

DIALOG_WIDTH = 560
DIALOG_MAX_HEIGHT = 720
DIALOG_MARGIN = 24
DIALOG_SPACING = 14
ROW_SPACING = 6
FOOTER_MARGIN = 16
FOOTER_SPACING = 10
SYSTEM_EDITOR_HEIGHT = 96
USER_EDITOR_HEIGHT = 76
TEMPERATURE_STEP = 0.1
TEMPERATURE_DECIMALS = 1
SPINBOX_TEXT_MARGINS = (12, 0, 12, 0)
WINDOW_TITLE = "Prompt configuration"
LABEL_PLACEHOLDER = "e.g. v1-concise, json-strict"
SYSTEM_PLACEHOLDER = "Optional instructions sent as the system message to the evaluated model."
USER_HINT = "Sent as the user message for each question. Must contain {question}."
TEMPERATURE_HINT = "When off, the provider default temperature is used. Some reasoning models reject custom values."
RUNS_HINT = "Run each question multiple times to measure Output consistency and average scores across attempts."
PREVIEW_HINT = "Preview rendered with the first question of your dataset."
RESTORE_TEXT = "Restore defaults"
CANCEL_TEXT = "Cancel"
APPLY_TEXT = "Apply"


def summarize_prompt(settings: PromptSettings) -> tuple[str, str]:
    if settings.is_default:
        return "Default prompt", "Raw question · 1 run"
    title = settings.label.strip() or "Custom prompt"
    details: list[str] = []
    if settings.has_system_prompt:
        details.append("system prompt")
    if settings.has_custom_template:
        details.append("user template")
    if settings.set_temperature:
        details.append(f"T={settings.temperature:.1f}")
    if settings.runs_per_question > 1:
        details.append(f"{settings.runs_per_question} runs")
    return title, " · ".join(details) if details else "Raw question · 1 run"


class PromptConfigDialog(QDialog):
    applied = Signal(object)

    def __init__(self, current_settings: PromptSettings, sample_question: str = SAMPLE_QUESTION_TEXT):
        super().__init__()
        self.setObjectName("parametersDialog")
        self.setStyleSheet(MAIN_WINDOW_STYLE)
        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(DIALOG_WIDTH)
        self._sample_question = sample_question.strip() or SAMPLE_QUESTION_TEXT
        self._error_label = self._build_error_label()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_scroll_area(), stretch=1)
        layout.addWidget(self._error_label)
        layout.addWidget(self._build_footer())
        self.setLayout(layout)
        self.set_settings(current_settings)
        self.setMaximumHeight(DIALOG_MAX_HEIGHT)

    def settings(self) -> PromptSettings:
        return PromptSettings(
            label=self._label_input.text().strip(),
            system_prompt=self._system_input.toPlainText().strip(),
            user_prompt_template=self._user_template_input.toPlainText() or DEFAULT_USER_PROMPT_TEMPLATE,
            set_temperature=self._set_temperature_checkbox.isChecked(),
            temperature=float(self._temperature_spin.value()),
            runs_per_question=int(self._runs_spin.value()),
        )

    def set_settings(self, current: PromptSettings) -> None:
        self._label_input.setText(current.label)
        self._system_input.setPlainText(current.system_prompt)
        self._user_template_input.setPlainText(current.user_prompt_template)
        self._set_temperature_checkbox.setChecked(current.set_temperature)
        self._temperature_spin.setValue(current.temperature)
        self._temperature_spin.setEnabled(current.set_temperature)
        self._runs_spin.setValue(current.runs_per_question)
        self.clear_error()
        self._refresh_preview()

    def restore_defaults(self) -> None:
        self.set_settings(PromptSettings())

    def show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.show()

    def clear_error(self) -> None:
        self._error_label.clear()
        self._error_label.hide()

    def apply(self) -> None:
        self.clear_error()
        try:
            validated = self.settings()
        except InvalidPromptTemplateError as error:
            self.show_error(str(error))
            return
        self.applied.emit(validated)
        self.accept()

    def _build_error_label(self) -> QLabel:
        label = QLabel()
        label.setObjectName("parametersError")
        label.setWordWrap(True)
        label.hide()
        return label

    def _build_scroll_area(self) -> QScrollArea:
        content = QWidget()
        content.setObjectName("parametersContent")
        layout = QVBoxLayout()
        layout.setContentsMargins(DIALOG_MARGIN, DIALOG_MARGIN, DIALOG_MARGIN, DIALOG_MARGIN)
        layout.setSpacing(DIALOG_SPACING)
        layout.addLayout(self._build_label_section())
        layout.addLayout(self._build_system_section())
        layout.addLayout(self._build_user_template_section())
        layout.addLayout(self._build_temperature_section())
        layout.addLayout(self._build_runs_section())
        layout.addLayout(self._build_preview_section())
        layout.addStretch(1)
        content.setLayout(layout)
        scroll = QScrollArea()
        scroll.setObjectName("parametersScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_label_section(self) -> QVBoxLayout:
        self._label_input = QLineEdit()
        self._label_input.setPlaceholderText(LABEL_PLACEHOLDER)
        return self._field_block(
            "Prompt label (optional)",
            self._label_input,
            "Shown in run history, A/B comparison and exported JSON.",
        )

    def _build_system_section(self) -> QVBoxLayout:
        self._system_input = QPlainTextEdit()
        self._system_input.setPlaceholderText(SYSTEM_PLACEHOLDER)
        self._system_input.setFixedHeight(SYSTEM_EDITOR_HEIGHT)
        self._system_input.textChanged.connect(self._refresh_preview)
        return self._field_block(
            "System prompt",
            self._system_input,
            "Sent only to the evaluated model; judge metrics remain isolated.",
        )

    def _build_user_template_section(self) -> QVBoxLayout:
        self._user_template_input = QPlainTextEdit()
        self._user_template_input.setFixedHeight(USER_EDITOR_HEIGHT)
        self._user_template_input.textChanged.connect(self._refresh_preview)
        return self._field_block("User prompt template", self._user_template_input, USER_HINT)

    def _build_temperature_section(self) -> QVBoxLayout:
        self._set_temperature_checkbox = QCheckBox("Set temperature")
        self._set_temperature_checkbox.setObjectName("parameterCheckbox")
        self._temperature_spin = QDoubleSpinBox()
        self._temperature_spin.setLocale(QLocale.c())
        self._temperature_spin.lineEdit().setTextMargins(*SPINBOX_TEXT_MARGINS)
        self._temperature_spin.setDecimals(TEMPERATURE_DECIMALS)
        self._temperature_spin.setRange(MINIMUM_TEMPERATURE, MAXIMUM_TEMPERATURE)
        self._temperature_spin.setSingleStep(TEMPERATURE_STEP)
        self._set_temperature_checkbox.toggled.connect(self._temperature_spin.setEnabled)
        hint = QLabel(TEMPERATURE_HINT)
        hint.setObjectName("parameterHint")
        hint.setWordWrap(True)
        section = QVBoxLayout()
        section.setSpacing(ROW_SPACING)
        section.addWidget(self._set_temperature_checkbox)
        section.addWidget(self._temperature_spin)
        section.addWidget(hint)
        return section

    def _build_runs_section(self) -> QVBoxLayout:
        self._runs_spin = QSpinBox()
        self._runs_spin.setLocale(QLocale.c())
        self._runs_spin.lineEdit().setTextMargins(*SPINBOX_TEXT_MARGINS)
        self._runs_spin.setRange(MINIMUM_RUNS_PER_QUESTION, MAXIMUM_RUNS_PER_QUESTION)
        return self._field_block("Runs per question", self._runs_spin, RUNS_HINT)

    def _build_preview_section(self) -> QVBoxLayout:
        self._preview_label = QLabel()
        self._preview_label.setObjectName("parameterHint")
        self._preview_label.setWordWrap(True)
        card_layout = QVBoxLayout()
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.addWidget(self._preview_label)
        card = QFrame()
        card.setObjectName("datasetCard")
        card.setLayout(card_layout)
        return self._field_block("Live preview", card, PREVIEW_HINT)

    def _field_block(self, title: str, widget: QWidget, hint_text: str) -> QVBoxLayout:
        label = QLabel(title)
        label.setObjectName("parameterLabel")
        hint = QLabel(hint_text)
        hint.setObjectName("parameterHint")
        hint.setWordWrap(True)
        section = QVBoxLayout()
        section.setSpacing(ROW_SPACING)
        section.addWidget(label)
        section.addWidget(widget)
        section.addWidget(hint)
        return section

    def _refresh_preview(self) -> None:
        system_text = self._system_input.toPlainText().strip()
        template_text = self._user_template_input.toPlainText() or DEFAULT_USER_PROMPT_TEMPLATE
        try:
            rendered_user = PromptSettings(user_prompt_template=template_text).render_user_prompt(
                self._sample_question
            )
        except InvalidPromptTemplateError as error:
            self._preview_label.setText(str(error))
            return
        parts: list[str] = []
        if system_text:
            parts.append(f"[system] {system_text}")
        parts.append(f"[user] {rendered_user}")
        self._preview_label.setText("\n\n".join(parts))

    def _build_footer(self) -> QFrame:
        restore_button = QPushButton(RESTORE_TEXT)
        restore_button.setObjectName("restoreParametersButton")
        restore_button.clicked.connect(self.restore_defaults)
        cancel_button = QPushButton(CANCEL_TEXT)
        cancel_button.clicked.connect(self.reject)
        apply_button = QPushButton(APPLY_TEXT)
        apply_button.setObjectName("primaryButton")
        apply_button.setDefault(True)
        apply_button.clicked.connect(self.apply)
        layout = QHBoxLayout()
        layout.setContentsMargins(FOOTER_MARGIN, FOOTER_MARGIN, FOOTER_MARGIN, FOOTER_MARGIN)
        layout.setSpacing(FOOTER_SPACING)
        layout.addWidget(restore_button)
        layout.addStretch(1)
        layout.addWidget(cancel_button)
        layout.addWidget(apply_button)
        footer = QFrame()
        footer.setObjectName("parametersFooter")
        footer.setLayout(layout)
        return footer
