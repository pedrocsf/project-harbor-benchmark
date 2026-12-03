from dataclasses import dataclass

from domain.entities.retrieved_context import RetrievedContext
from domain.entities.token_usage import TokenUsage


@dataclass(frozen=True)
class ImportedAnswer:
    question_identifier: str
    answer: str
    contexts: tuple[RetrievedContext, ...] | None = None
    response_seconds: float = 0.0
    token_usage: TokenUsage | None = None
    attempt_answers: tuple[str, ...] | None = None
