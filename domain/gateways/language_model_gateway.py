from abc import ABC, abstractmethod

from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.token_usage import ModelResponse


class LanguageModelGateway(ABC):
    @abstractmethod
    def ask(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> str:
        ...

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        return ModelResponse(self.ask(settings, question_text, temperature))
