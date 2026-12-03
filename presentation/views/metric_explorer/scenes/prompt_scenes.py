from PySide6.QtCore import QRectF
from PySide6.QtGui import QPainter

from domain.explanations.metric_walkthrough import MetricWalkthrough
from domain.explanations.prompt_walkthrough_details import (
    ConstraintAdherenceDetails,
    FormatComplianceDetails,
    InstructionFollowingDetails,
    OutputConsistencyDetails,
)
from domain.explanations.timeline import TimelinePosition
from presentation.views.branding import ERROR_COLOR, PRIMARY_HOVER_COLOR, SUCCESS_COLOR, WARNING_COLOR
from presentation.views.metric_explorer.scenes.base_scene import SceneStep, WalkthroughScene
from presentation.views.metric_explorer.scenes.rag_scene_painting import (
    CardContent,
    appear_fraction,
    caption_rect,
    paint_card,
    paint_counters,
    paint_final_bar,
    paint_hidden_rows,
    paint_section_caption,
    scene_frame,
    section_top,
    stack_rows,
)
from presentation.views.metric_explorer.scenes.token_scene_painting import (
    ChipState,
    chip_style,
    format_score,
    paint_note,
)

FIRST_STEP = 0
CHECK_STEP = 1
SCORE_STEP = 2
PASS_TEXT = "pass"
FAIL_TEXT = "fail"
NO_ANSWER_TEXT = "The answer is empty, so it fails all prompt checks."


def _details(walkthrough: MetricWalkthrough, expected_type: type):
    details = walkthrough.details
    if not isinstance(details, expected_type):
        raise TypeError(f"Expected {expected_type.__name__}, got {type(details).__name__}.")
    return details


class FormatComplianceScene(WalkthroughScene):
    identifier = "format_compliance"
    _formula = ("Format = passed format checks / total format checks",)
    _limitation = "Checks structure only: valid JSON or regex syntax does not guarantee the answer is factually right."
    _steps = (
        SceneStep("Inspect the output", "Read the model output and optionally strip Markdown code fences.", 3.0, ()),
        SceneStep("Validate format rule", "Apply the '{mode}' check: {detail}.", 3.5, ()),
        SceneStep("Score", "Format compliance = {passed} / {total} = {score}.", 3.0, (0,)),
    )

    @property
    def steps(self) -> tuple[SceneStep, ...]:
        return self._steps

    @property
    def formula(self) -> tuple[str, ...]:
        return self._formula

    @property
    def limitation(self) -> str:
        return self._limitation

    def step_body(self, step_index: int, walkthrough: MetricWalkthrough) -> str:
        details: FormatComplianceDetails = _details(walkthrough, FormatComplianceDetails)
        ev = details.evaluation
        return self._steps[step_index].body.format(
            mode=ev.mode,
            detail=ev.detail,
            passed=ev.passed_checks,
            total=ev.total_checks,
            score=format_score(details.score),
        )

    def paint(
        self,
        painter: QPainter,
        viewport: QRectF,
        walkthrough: MetricWalkthrough,
        position: TimelinePosition,
    ) -> None:
        details: FormatComplianceDetails = _details(walkthrough, FormatComplianceDetails)
        ev = details.evaluation
        frame = scene_frame(viewport)
        caption = caption_rect(frame.content.left(), frame.content.top(), frame.content.width())
        paint_section_caption(painter, caption, "OUTPUT CHECK")
        rows, _ = stack_rows(section_top(caption), frame.content.bottom(), frame.content.left(), frame.content.width(), 2)
        if rows:
            raw_card = CardContent("1", "Cleaned output", ev.cleaned_text or "(empty)")
            paint_card(painter, rows[0], raw_card, chip_style(ChipState.NEUTRAL), appear_fraction(position, FIRST_STEP, 0, 1))
        if len(rows) > 1 and position.step_index >= CHECK_STEP:
            passed = ev.score >= 1.0
            state = ChipState.SUCCESS if passed else ChipState.FAILURE
            trailing_color = SUCCESS_COLOR if passed else ERROR_COLOR
            check_card = CardContent(
                "2",
                f"Rule · {ev.mode}",
                ev.detail,
                PASS_TEXT if passed else FAIL_TEXT,
                trailing_color,
            )
            paint_card(painter, rows[1], check_card, chip_style(state), appear_fraction(position, CHECK_STEP, 0, 1))
        counter_values = (
            (f"{ev.passed_checks}/{ev.total_checks}", ev.mode) if position.step_index >= CHECK_STEP else None
        )
        paint_counters(painter, frame, ("Passed checks", "Format mode"), counter_values, position, SCORE_STEP)
        paint_final_bar(painter, frame, "Format", details.score, position, SCORE_STEP)


class ConstraintAdherenceScene(WalkthroughScene):
    identifier = "constraint_adherence"
    _formula = ("Constraints = satisfied rules / active rules",)
    _limitation = "Deterministic rules only: catches length and keyword violations, not semantic correctness."
    _steps = (
        SceneStep("Measure the output", "Count words ({words}) and characters ({chars}) in the model answer.", 3.0, ()),
        SceneStep("Check each constraint", "Evaluate every active prompt rule: {passed} of {total} satisfied.", 4.0, ()),
        SceneStep("Score", "Constraint adherence = {passed} / {total} = {score}.", 3.0, (0,)),
    )

    @property
    def steps(self) -> tuple[SceneStep, ...]:
        return self._steps

    @property
    def formula(self) -> tuple[str, ...]:
        return self._formula

    @property
    def limitation(self) -> str:
        return self._limitation

    def step_body(self, step_index: int, walkthrough: MetricWalkthrough) -> str:
        details: ConstraintAdherenceDetails = _details(walkthrough, ConstraintAdherenceDetails)
        ev = details.evaluation
        passed = sum(1 for check in ev.checks if check.passed)
        return self._steps[step_index].body.format(
            words=ev.word_count,
            chars=ev.character_count,
            passed=passed,
            total=len(ev.checks),
            score=format_score(details.score),
        )

    def paint(
        self,
        painter: QPainter,
        viewport: QRectF,
        walkthrough: MetricWalkthrough,
        position: TimelinePosition,
    ) -> None:
        details: ConstraintAdherenceDetails = _details(walkthrough, ConstraintAdherenceDetails)
        ev = details.evaluation
        frame = scene_frame(viewport)
        caption = caption_rect(frame.content.left(), frame.content.top(), frame.content.width())
        paint_section_caption(painter, caption, f"PROMPT CONSTRAINTS · {ev.word_count} WORDS")
        rows, hidden = stack_rows(
            section_top(caption), frame.content.bottom(), frame.content.left(), frame.content.width(), len(ev.checks)
        )
        for index, rect in enumerate(rows):
            check = ev.checks[index]
            if position.step_index == FIRST_STEP:
                style = chip_style(ChipState.NEUTRAL)
                trailing, color = "", ""
                appear = appear_fraction(position, FIRST_STEP, index, len(rows))
            else:
                style = chip_style(ChipState.SUCCESS if check.passed else ChipState.FAILURE)
                trailing = PASS_TEXT if check.passed else FAIL_TEXT
                color = SUCCESS_COLOR if check.passed else ERROR_COLOR
                appear = appear_fraction(position, CHECK_STEP, index, len(rows))
            card = CardContent(str(index + 1), check.rule, check.detail, trailing, color)
            paint_card(painter, rect, card, style, appear)
        if rows:
            paint_hidden_rows(painter, rows[-1].bottom() + 4, frame.content.left(), frame.content.width(), hidden)
        passed = sum(1 for check in ev.checks if check.passed)
        counter_values = (
            (f"{passed}/{len(ev.checks)}", f"{ev.word_count} words") if position.step_index >= CHECK_STEP else None
        )
        paint_counters(painter, frame, ("Satisfied rules", "Output length"), counter_values, position, SCORE_STEP)
        paint_final_bar(painter, frame, "Constraints", details.score, position, SCORE_STEP)


class OutputConsistencyScene(WalkthroughScene):
    identifier = "output_consistency"
    _formula = ("Consistency = mean_{i < j} similarity(run_i, run_j)",)
    _limitation = "A prompt can be 100% consistent while giving the same wrong answer on every run."
    _steps = (
        SceneStep("Sample repeated runs", "Collect {runs} independent runs of the same prompt for this question.", 3.0, ()),
        SceneStep("Compare every pair", "Measure pairwise similarity ({mode}) across all {pairs} run pairs.", 4.0, ()),
        SceneStep("Average stability", "Average pairwise similarity across pairs = {score}.", 3.0, (0,)),
    )

    @property
    def steps(self) -> tuple[SceneStep, ...]:
        return self._steps

    @property
    def formula(self) -> tuple[str, ...]:
        return self._formula

    @property
    def limitation(self) -> str:
        return self._limitation

    def step_body(self, step_index: int, walkthrough: MetricWalkthrough) -> str:
        details: OutputConsistencyDetails = _details(walkthrough, OutputConsistencyDetails)
        ev = details.evaluation
        return self._steps[step_index].body.format(
            runs=len(ev.answers),
            pairs=len(ev.pairs),
            mode=ev.mode,
            score=format_score(details.score),
        )

    def paint(
        self,
        painter: QPainter,
        viewport: QRectF,
        walkthrough: MetricWalkthrough,
        position: TimelinePosition,
    ) -> None:
        details: OutputConsistencyDetails = _details(walkthrough, OutputConsistencyDetails)
        ev = details.evaluation
        frame = scene_frame(viewport)
        caption = caption_rect(frame.content.left(), frame.content.top(), frame.content.width())
        if position.step_index == FIRST_STEP:
            paint_section_caption(painter, caption, "REPEATED RUNS")
            rows, hidden = stack_rows(
                section_top(caption), frame.content.bottom(), frame.content.left(), frame.content.width(), len(ev.answers)
            )
            for index, rect in enumerate(rows):
                card = CardContent(f"R{index + 1}", f"Run {index + 1}", ev.answers[index] or "(empty)")
                paint_card(
                    painter, rect, card, chip_style(ChipState.NEUTRAL), appear_fraction(position, FIRST_STEP, index, len(rows))
                )
            if rows:
                paint_hidden_rows(painter, rows[-1].bottom() + 4, frame.content.left(), frame.content.width(), hidden)
        else:
            paint_section_caption(painter, caption, f"PAIRWISE AGREEMENT · {ev.mode}")
            rows, hidden = stack_rows(
                section_top(caption), frame.content.bottom(), frame.content.left(), frame.content.width(), len(ev.pairs)
            )
            for index, rect in enumerate(rows):
                pair = ev.pairs[index]
                is_high = pair.similarity >= 0.7
                style = chip_style(ChipState.SUCCESS if is_high else ChipState.NEUTRAL)
                color = SUCCESS_COLOR if is_high else WARNING_COLOR
                card = CardContent(
                    f"{pair.first_index}-{pair.second_index}",
                    f"Run {pair.first_index} vs Run {pair.second_index}",
                    f"{ev.answers[pair.first_index - 1][:36]}  ↔  {ev.answers[pair.second_index - 1][:36]}",
                    format_score(pair.similarity),
                    color,
                )
                paint_card(painter, rect, card, style, appear_fraction(position, CHECK_STEP, index, len(rows)))
            if rows:
                paint_hidden_rows(painter, rows[-1].bottom() + 4, frame.content.left(), frame.content.width(), hidden)
        counter_values = (
            (str(len(ev.pairs)), str(len(ev.answers))) if position.step_index >= CHECK_STEP else None
        )
        paint_counters(painter, frame, ("Compared pairs", "Sampled runs"), counter_values, position, SCORE_STEP)
        paint_final_bar(painter, frame, "Consistency", details.score, position, SCORE_STEP)


class InstructionFollowingScene(WalkthroughScene):
    identifier = "instruction_following"
    _formula = ("DRFR = mean_c rating(question, answer, criterion_c) / N",)
    _limitation = "Uses an LLM judge per criterion, so it inherits the judge model's biases and adds API cost."
    _steps = (
        SceneStep("Decompose rubric", "Split the prompt instructions into {count} independent rubric criteria.", 3.0, ()),
        SceneStep("Grade each criterion", "The judge rates the answer from 0 to {maximum} on every criterion.", 4.0, ()),
        SceneStep("Average DRFR score", "Average the normalized criterion ratings = {score}.", 3.0, (0,)),
    )

    @property
    def steps(self) -> tuple[SceneStep, ...]:
        return self._steps

    @property
    def formula(self) -> tuple[str, ...]:
        return self._formula

    @property
    def limitation(self) -> str:
        return self._limitation

    def step_body(self, step_index: int, walkthrough: MetricWalkthrough) -> str:
        details: InstructionFollowingDetails = _details(walkthrough, InstructionFollowingDetails)
        return self._steps[step_index].body.format(
            count=len(details.criteria),
            maximum=details.maximum_rating,
            score=format_score(details.score),
        )

    def paint(
        self,
        painter: QPainter,
        viewport: QRectF,
        walkthrough: MetricWalkthrough,
        position: TimelinePosition,
    ) -> None:
        details: InstructionFollowingDetails = _details(walkthrough, InstructionFollowingDetails)
        frame = scene_frame(viewport)
        if not details.given_answer.strip():
            paint_note(painter, frame.content, NO_ANSWER_TEXT)
            paint_counters(painter, frame, ("Criteria passed", "Scale"), ("0", f"0..{details.maximum_rating}"), position, SCORE_STEP)
            paint_final_bar(painter, frame, "Instructions", 0.0, position, SCORE_STEP)
            return
        caption = caption_rect(frame.content.left(), frame.content.top(), frame.content.width())
        paint_section_caption(painter, caption, "RUBRIC CRITERIA")
        rows, hidden = stack_rows(
            section_top(caption), frame.content.bottom(), frame.content.left(), frame.content.width(), len(details.criteria)
        )
        for index, rect in enumerate(rows):
            criterion = details.criteria[index]
            rating = details.ratings[index]
            if position.step_index == FIRST_STEP:
                style = chip_style(ChipState.NEUTRAL)
                trailing, color = "", ""
                appear = appear_fraction(position, FIRST_STEP, index, len(rows))
            else:
                ratio = rating / details.maximum_rating if details.maximum_rating else 0.0
                style = chip_style(ChipState.SUCCESS if ratio >= 0.5 else ChipState.FAILURE)
                trailing = f"{rating}/{details.maximum_rating}"
                color = SUCCESS_COLOR if ratio >= 0.5 else PRIMARY_HOVER_COLOR
                appear = appear_fraction(position, CHECK_STEP, index, len(rows))
            card = CardContent(str(index + 1), f"Criterion {index + 1}", criterion, trailing, color)
            paint_card(painter, rect, card, style, appear)
        if rows:
            paint_hidden_rows(painter, rows[-1].bottom() + 4, frame.content.left(), frame.content.width(), hidden)
        passed = sum(1 for rating in details.ratings if rating * 2 >= details.maximum_rating)
        counter_values = (
            (f"{passed}/{len(details.criteria)}", f"0..{details.maximum_rating}")
            if position.step_index >= CHECK_STEP
            else None
        )
        paint_counters(painter, frame, ("Criteria met", "Rating scale"), counter_values, position, SCORE_STEP)
        paint_final_bar(painter, frame, "Instructions", details.score, position, SCORE_STEP)
