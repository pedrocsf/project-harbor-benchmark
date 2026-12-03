from dataclasses import dataclass, replace

from domain.entities.prompt_settings import PromptSettings


@dataclass(frozen=True)
class LanguageModelSettings:
    endpoint_url: str
    api_key: str | None = None
    model_name: str | None = None
    prompt: PromptSettings | None = None

    def without_prompt(self) -> "LanguageModelSettings":
        if self.prompt is None:
            return self
        return replace(self, prompt=None)
