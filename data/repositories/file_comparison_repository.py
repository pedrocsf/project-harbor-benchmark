import csv
import json
from pathlib import Path

from data.prompt_payload import prompt_to_payload
from domain.entities.run_history import QuestionComparisonRow, RunComparison, RunRecord
from domain.errors import ResultExportError
from domain.repositories.comparison_repository import ComparisonRepository

JSON_SUFFIX = ".json"
CSV_SUFFIX = ".csv"
CSV_COLUMNS = (
    "id",
    "question",
    "expected_answer",
    "baseline_answer",
    "candidate_answer",
    "baseline_score",
    "candidate_score",
    "score_delta",
    "status",
    "baseline_seconds",
    "candidate_seconds",
)


def _record_summary(record: RunRecord) -> dict:
    summary: dict = {
        "id": record.identifier,
        "label": record.label,
        "evaluated_at": record.result.evaluated_at.isoformat(timespec="seconds"),
        "source_description": record.source_description,
    }
    if record.result.prompt is not None:
        summary["prompt"] = prompt_to_payload(record.result.prompt)
    return summary


def _row_to_dict(row: QuestionComparisonRow) -> dict:
    return {
        "id": row.question.identifier,
        "question": row.question.text,
        "expected_answer": row.question.expected_answer,
        "baseline_answer": row.baseline_answer,
        "candidate_answer": row.candidate_answer,
        "baseline_score": row.baseline_score,
        "candidate_score": row.candidate_score,
        "score_delta": row.score_delta,
        "status": row.status.value,
        "baseline_seconds": row.baseline_seconds,
        "candidate_seconds": row.candidate_seconds,
    }


class FileComparisonRepository(ComparisonRepository):
    def save(self, comparison: RunComparison, destination: Path) -> None:
        writers = {JSON_SUFFIX: self._write_json, CSV_SUFFIX: self._write_csv}
        writer = writers.get(destination.suffix.lower())
        if writer is None:
            raise ResultExportError(f"Unsupported file format: '{destination.suffix}'. Use .json or .csv.")
        try:
            writer(comparison, destination)
        except OSError as error:
            raise ResultExportError(f"Could not save the comparison to {destination}: {error}") from error

    def _write_json(self, comparison: RunComparison, destination: Path) -> None:
        document = {
            "method": comparison.method.identifier,
            "method_name": comparison.method.display_name,
            "method_parameters": comparison.method.parameters,
            "baseline": _record_summary(comparison.baseline),
            "candidate": _record_summary(comparison.candidate),
            "summary": {
                "compared_questions": len(comparison.rows),
                "baseline_average": comparison.baseline_average,
                "candidate_average": comparison.candidate_average,
                "average_delta": comparison.average_delta,
                "baseline_median": comparison.baseline_median,
                "candidate_median": comparison.candidate_median,
                "median_delta": comparison.median_delta,
                "improved_count": comparison.improved_count,
                "regressed_count": comparison.regressed_count,
                "tied_count": comparison.tied_count,
                "latency_delta_seconds": comparison.latency_delta_seconds,
                "token_delta": comparison.token_delta,
            },
            "rows": [_row_to_dict(row) for row in comparison.rows],
        }
        destination.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_csv(self, comparison: RunComparison, destination: Path) -> None:
        with destination.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in comparison.rows:
                writer.writerow(_row_to_dict(row))
