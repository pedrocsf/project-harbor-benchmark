from abc import ABC, abstractmethod
from pathlib import Path

from domain.entities.run_history import RunComparison


class ComparisonRepository(ABC):
    @abstractmethod
    def save(self, comparison: RunComparison, destination: Path) -> None:
        ...
