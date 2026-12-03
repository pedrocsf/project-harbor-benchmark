from collections.abc import Sequence
from pathlib import Path

from domain.entities.run_history import RunRecord
from domain.repositories.exported_result_repository import ExportedResultRepository
from domain.scoring.scoring_method import ScoringMethod


class LoadExportedResult:
    def __init__(self, repository: ExportedResultRepository):
        self._repository = repository

    def execute(self, source: Path, scoring_methods: Sequence[ScoringMethod]) -> RunRecord:
        return self._repository.load(source, scoring_methods)
