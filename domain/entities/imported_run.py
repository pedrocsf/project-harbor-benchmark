from dataclasses import dataclass

from domain.entities.imported_answer import ImportedAnswer
from domain.entities.prompt_settings import PromptSettings


@dataclass(frozen=True)
class ImportedRun:
    source_name: str
    answers: tuple[ImportedAnswer, ...]
    prompt: PromptSettings | None = None

    @property
    def has_contexts(self) -> bool:
        return bool(self.answers) and all(answer.contexts is not None for answer in self.answers)

    @property
    def has_multiple_runs(self) -> bool:
        return bool(self.answers) and all(
            answer.attempt_answers is not None and len(answer.attempt_answers) > 1 for answer in self.answers
        )
