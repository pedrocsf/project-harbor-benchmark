from dataclasses import dataclass

from domain.entities.retrieved_context import RetrievedContext
from domain.entities.token_usage import TokenUsage


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    contexts: tuple[RetrievedContext, ...] | None
    token_usage: TokenUsage | None = None
