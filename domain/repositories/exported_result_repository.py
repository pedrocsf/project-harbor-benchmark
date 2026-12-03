from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from domain.entities.run_history import RunRecord
from domain.scoring.scoring_method import ScoringMethod


class ExportedResultRepository(ABC):
    @abstractmethod
    def load(self, source: Path, scoring_methods: Sequence[ScoringMethod]) -> RunRecord:
        ...
