from dataclasses import dataclass

from domain.entities.question import Question
from domain.entities.retrieved_context import RetrievedContext
from domain.entities.token_usage import TokenUsage


@dataclass(frozen=True)
class QuestionScore:
    question: Question
    given_answer: str
    score: float
    response_seconds: float
    contexts: tuple[RetrievedContext, ...] | None = None
    token_usage: TokenUsage | None = None
    attempt_answers: tuple[str, ...] | None = None
    attempt_scores: tuple[float, ...] | None = None
