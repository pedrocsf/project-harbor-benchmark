import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from demo.demo_data import DEMO_ENTRIES
from demo.demo_prompt_data import DEMO_PROMPT_ATTEMPTS, DEMO_TOKEN_USAGE
from demo.demo_question_repository import DemoQuestionRepository
from demo.demo_run_evaluation import DemoRunEvaluation
from domain.entities.evaluation_request import EvaluationRequest
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.explanations.timeline import TimelinePosition
from domain.usecases.build_prompt_walkthrough import BuildPromptWalkthrough
from domain.usecases.load_questions import LoadQuestions
from main_demo import build_demo_methods, build_demo_text_encoder, build_explorer_examples
from presentation.views.metric_explorer.scenes.scene_registry import build_scene_registry

PROMPT_METRIC_IDS = ("format_compliance", "constraint_adherence", "output_consistency", "instruction_following")


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("identifier", PROMPT_METRIC_IDS)
def test_prompt_walkthrough_and_scene_paint_cleanly_for_every_demo_example(application, identifier):
    encoder = build_demo_text_encoder()
    method = next(m for m in build_demo_methods(encoder) if m.identifier == identifier)
    builder = BuildPromptWalkthrough()
    scene = build_scene_registry().scene_for(identifier)

    assert builder.supports(method)
    for example in build_explorer_examples():
        sample = example.to_sample()
        walkthrough = builder.execute(method, sample)
        assert walkthrough.final_score == pytest.approx(method.score_sample(sample))
        for step_index in range(len(scene.steps)):
            assert scene.step_body(step_index, walkthrough)
            for progress in (0.0, 0.5, 1.0):
                image = QImage(640, 420, QImage.Format.Format_ARGB32)
                painter = QPainter(image)
                scene.paint(painter, QRectF(0, 0, 640, 420), walkthrough, TimelinePosition(step_index, progress, False))
                painter.end()


def test_demo_run_evaluation_supports_multiple_runs_and_tokens():
    encoder = build_demo_text_encoder()
    consistency = next(m for m in build_demo_methods(encoder) if m.identifier == "output_consistency")
    questions = tuple(LoadQuestions(DemoQuestionRepository(DEMO_ENTRIES)).execute(Path("demo.json")))
    prompt = PromptSettings(label="demo-multi", runs_per_question=3)
    settings = LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions", prompt=prompt)

    runner = DemoRunEvaluation(
        DEMO_ENTRIES,
        step_seconds=0.0,
        prompt_attempts=DEMO_PROMPT_ATTEMPTS,
        token_usages=DEMO_TOKEN_USAGE,
    )
    result = runner.execute(EvaluationRequest(settings, questions, consistency))

    assert result.prompt == prompt
    assert result.has_multiple_runs
    assert result.has_token_usage
    assert result.metrics.runs_per_question == 3
    assert result.scores[3].score == pytest.approx(1.0)
