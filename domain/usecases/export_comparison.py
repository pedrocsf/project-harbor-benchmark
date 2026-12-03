from pathlib import Path

from domain.entities.run_history import RunComparison
from domain.repositories.comparison_repository import ComparisonRepository


class ExportComparison:
    def __init__(self, comparison_repository: ComparisonRepository):
        self._comparison_repository = comparison_repository

    def execute(self, comparison: RunComparison, destination: Path) -> None:
        self._comparison_repository.save(comparison, destination)
