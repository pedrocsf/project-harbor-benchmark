import csv
import json
from datetime import datetime

import pytest

from data.repositories.file_comparison_repository import FileComparisonRepository
from data.repositories.file_result_repository import FileResultRepository
from data.repositories.json_exported_result_repository import JsonExportedResultRepository
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.question_score import QuestionScore
from domain.entities.run_history import ComparisonStatus, RunRecord
from domain.entities.token_usage import TokenUsage
from domain.errors import ComparisonError, RunImportError
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.scoring.token_f1_scoring_method import TokenF1ScoringMethod
from domain.usecases.compare_runs import CompareRuns
from domain.usecases.export_comparison import ExportComparison
from domain.usecases.load_exported_result import LoadExportedResult


def build_record(label: str, answers: dict[str, tuple[str, float, TokenUsage | None]], prompt=None) -> RunRecord:
    questions = {
        "1": Question("1", "Capital of France?", "Paris"),
        "2": Question("2", "Capital of Japan?", "Tokyo"),
        "3": Question("3", "Capital of Brazil?", "Brasilia"),
    }
    method = ExactMatchScoringMethod()
    scores = tuple(
        QuestionScore(
            questions[identifier],
            answer,
            method.score(questions[identifier].expected_answer, answer),
            seconds,
            token_usage=usage,
        )
        for identifier, (answer, seconds, usage) in answers.items()
    )
    result = EvaluationResult(scores, datetime(2026, 12, 3, 12, 0, 0), method, prompt=prompt)
    return RunRecord(identifier=label, label=label, result=result, source_description="local")


def test_compare_runs_computes_deltas_counts_and_rescores_on_selected_metric():
    baseline = build_record(
        "prompt-a",
        {
            "1": ("Paris is the capital", 1.0, TokenUsage(20, 10)),
            "2": ("Tokyo", 1.2, TokenUsage(20, 5)),
            "3": ("Rio", 0.8, TokenUsage(20, 5)),
        },
        prompt=PromptSettings(label="prompt-a", system_prompt="Answer."),
    )
    candidate = build_record(
        "prompt-b",
        {
            "1": ("Paris", 0.5, TokenUsage(15, 2)),
            "2": ("Tokyo", 0.6, TokenUsage(15, 2)),
            "3": ("Sao Paulo", 0.7, TokenUsage(15, 4)),
        },
        prompt=PromptSettings(label="prompt-b", system_prompt="Reply with city name only."),
    )

    comparison = CompareRuns().execute(baseline, candidate, ExactMatchScoringMethod())

    assert comparison.baseline_average == pytest.approx(1 / 3)
    assert comparison.candidate_average == pytest.approx(2 / 3)
    assert comparison.average_delta == pytest.approx(1 / 3)
    assert comparison.improved_count == 1
    assert comparison.regressed_count == 0
    assert comparison.tied_count == 2
    assert comparison.rows[0].status is ComparisonStatus.IMPROVED
    assert comparison.latency_delta_seconds == pytest.approx(-0.4)
    assert comparison.token_delta == pytest.approx((17 + 17 + 19) / 3 - (30 + 25 + 25) / 3)

    f1_comparison = CompareRuns().execute(baseline, candidate, TokenF1ScoringMethod())
    assert f1_comparison.rows[0].baseline_score == pytest.approx(0.5)
    assert f1_comparison.rows[0].candidate_score == pytest.approx(1.0)


def test_compare_runs_fails_when_no_questions_overlap():
    baseline = build_record("a", {"1": ("Paris", 1.0, None)})
    candidate = build_record("b", {"2": ("Tokyo", 1.0, None)})

    with pytest.raises(ComparisonError):
        CompareRuns().execute(baseline, candidate)


def test_export_comparison_and_reload_exported_result(tmp_path):
    prompt = PromptSettings(label="v1-concise", system_prompt="One word only.")
    baseline = build_record("v1-concise", {"1": ("Paris", 1.0, TokenUsage(10, 2))}, prompt=prompt)
    candidate = build_record("v2", {"1": ("Lyon", 0.8, TokenUsage(10, 2))})

    exported_json = tmp_path / "baseline.json"
    FileResultRepository().save(baseline.result, exported_json)

    loaded = LoadExportedResult(JsonExportedResultRepository()).execute(
        exported_json, [ExactMatchScoringMethod(), TokenF1ScoringMethod()]
    )
    assert loaded.label == "v1-concise"
    assert loaded.result.prompt == prompt
    assert loaded.result.scores[0].token_usage == TokenUsage(10, 2)

    comparison = CompareRuns().execute(loaded, candidate, ExactMatchScoringMethod())
    json_dest = tmp_path / "comparison.json"
    csv_dest = tmp_path / "comparison.csv"
    ExportComparison(FileComparisonRepository()).execute(comparison, json_dest)
    ExportComparison(FileComparisonRepository()).execute(comparison, csv_dest)

    document = json.loads(json_dest.read_text(encoding="utf-8"))
    assert document["summary"]["regressed_count"] == 1
    assert document["baseline"]["prompt"]["label"] == "v1-concise"
    with csv_dest.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows[0]["status"] == "regressed"
    assert rows[0]["score_delta"] == "-1.0"


def test_load_exported_result_rejects_invalid_file(tmp_path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"not_scores": []}', encoding="utf-8")

    with pytest.raises(RunImportError):
        LoadExportedResult(JsonExportedResultRepository()).execute(bad_file, [])


def test_export_reload_and_compare_rag_runs_with_retrieval_metrics(tmp_path):
    from domain.entities.retrieved_context import RetrievedContext
    from domain.scoring.rag.retrieval_scoring_methods import (
        ContextPrecisionScoringMethod,
        ContextRecallScoringMethod,
        HitRateScoringMethod,
        MrrScoringMethod,
        NdcgScoringMethod,
    )
    from domain.usecases.export_result import ExportResult

    questions = (
        Question("1", "Capital?", "Paris", relevant_context_ids=("doc-1",)),
        Question("2", "River?", "Amazon", relevant_passages=("The Amazon river flows through Brazil.",)),
    )
    baseline_scores = (
        QuestionScore(
            questions[0],
            "Lyon",
            0.0,
            1.0,
            (RetrievedContext("doc-9", "Unrelated text."),),
        ),
        QuestionScore(
            questions[1],
            "Nile",
            0.0,
            1.0,
            (RetrievedContext("doc-8", "Completely different passage."),),
        ),
    )
    candidate_scores = (
        QuestionScore(
            questions[0],
            "Paris",
            1.0,
            0.8,
            (RetrievedContext("doc-1", "Paris is the capital of France."),),
        ),
        QuestionScore(
            questions[1],
            "Amazon",
            1.0,
            0.8,
            (RetrievedContext("doc-2", "The Amazon river flows through Brazil."),),
        ),
    )
    methods = [
        ExactMatchScoringMethod(),
        HitRateScoringMethod(),
        ContextPrecisionScoringMethod(),
        ContextRecallScoringMethod(),
        MrrScoringMethod(),
        NdcgScoringMethod(),
    ]
    baseline_result = EvaluationResult(baseline_scores, datetime(2026, 12, 3, 12, 0, 0), ExactMatchScoringMethod())
    candidate_result = EvaluationResult(candidate_scores, datetime(2026, 12, 3, 12, 5, 0), ExactMatchScoringMethod())

    baseline_path = tmp_path / "rag_baseline.json"
    candidate_path = tmp_path / "rag_candidate.json"
    exporter = ExportResult(FileResultRepository(), methods)
    exporter.execute(baseline_result, baseline_path)
    exporter.execute(candidate_result, candidate_path)

    loader = LoadExportedResult(JsonExportedResultRepository())
    loaded_baseline = loader.execute(baseline_path, methods)
    loaded_candidate = loader.execute(candidate_path, methods)

    assert loaded_baseline.result.scores[0].question.relevant_context_ids == ("doc-1",)
    assert loaded_baseline.result.scores[1].question.relevant_passages == ("The Amazon river flows through Brazil.",)

    for metric in (
        HitRateScoringMethod(),
        ContextPrecisionScoringMethod(),
        ContextRecallScoringMethod(),
        MrrScoringMethod(),
        NdcgScoringMethod(),
    ):
        comparison = CompareRuns().execute(loaded_baseline, loaded_candidate, metric)
        assert comparison.baseline_average == pytest.approx(0.0)
        assert comparison.candidate_average > 0.0
        assert comparison.improved_count == 2


def test_load_exported_result_parses_numeric_context_ids_and_rejects_invalid_labels(tmp_path):
    valid_path = tmp_path / "numeric_ids.json"
    valid_document = {
        "method": "exact_match",
        "method_name": "Exact match",
        "scores": [
            {
                "id": "1",
                "question": "Q?",
                "expected_answer": "A",
                "given_answer": "A",
                "score": 1.0,
                "response_seconds": 0.1,
                "relevant_context_ids": [101, "doc-2"],
                "relevant_passages": ["A is the answer."],
            }
        ],
    }
    valid_path.write_text(json.dumps(valid_document), encoding="utf-8")

    loaded = LoadExportedResult(JsonExportedResultRepository()).execute(valid_path, [ExactMatchScoringMethod()])

    assert loaded.result.scores[0].question.relevant_context_ids == ("101", "doc-2")
    assert loaded.result.scores[0].question.relevant_passages == ("A is the answer.",)

    for invalid_fields in (
        {"relevant_context_ids": "doc-1"},
        {"relevant_context_ids": [True]},
        {"relevant_passages": "passage"},
        {"relevant_passages": ["   "]},
    ):
        bad_path = tmp_path / "invalid_labels.json"
        row = dict(valid_document["scores"][0])
        row.update(invalid_fields)
        bad_path.write_text(json.dumps({"method": "exact_match", "scores": [row]}), encoding="utf-8")
        with pytest.raises(RunImportError):
            LoadExportedResult(JsonExportedResultRepository()).execute(bad_path, [ExactMatchScoringMethod()])
