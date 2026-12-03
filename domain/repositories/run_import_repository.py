from abc import ABC, abstractmethod
from pathlib import Path

from domain.entities.imported_answer import ImportedAnswer
from domain.entities.prompt_settings import PromptSettings


class RunImportRepository(ABC):
    @abstractmethod
    def load(self, source: Path) -> list[ImportedAnswer]:
        ...

    def load_prompt(self, source: Path) -> PromptSettings | None:
        return None
