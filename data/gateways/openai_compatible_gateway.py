import httpx

from data.gateways.gateway_http import normalize_url, post_json, with_default_path
from data.prompt_payload import extract_openai_token_usage
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.token_usage import ModelResponse
from domain.errors import LanguageModelError
from domain.gateways.language_model_gateway import LanguageModelGateway

REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_CHAT_COMPLETIONS_PATH = "/v1/chat/completions"


def _build_headers(settings: LanguageModelSettings) -> dict:
    if not settings.api_key:
        return {}
    return {"Authorization": f"Bearer {settings.api_key}"}


def _effective_temperature(settings: LanguageModelSettings, temperature: float | None) -> float | None:
    if temperature is not None:
        return temperature
    if settings.prompt is not None:
        return settings.prompt.effective_temperature
    return None


def _build_messages(settings: LanguageModelSettings, question_text: str) -> list[dict]:
    messages = []
    if settings.prompt is not None and settings.prompt.has_system_prompt:
        messages.append({"role": "system", "content": settings.prompt.system_prompt})
    messages.append({"role": "user", "content": question_text})
    return messages


def _build_payload(settings: LanguageModelSettings, question_text: str, temperature: float | None) -> dict:
    payload = {"messages": _build_messages(settings, question_text)}
    if settings.model_name:
        payload["model"] = settings.model_name
    chosen_temperature = _effective_temperature(settings, temperature)
    if chosen_temperature is not None:
        payload["temperature"] = chosen_temperature
    return payload


class OpenAiCompatibleGateway(LanguageModelGateway):
    def __init__(self, client: httpx.Client | None = None):
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    def ask(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        url = with_default_path(normalize_url(settings.endpoint_url), DEFAULT_CHAT_COMPLETIONS_PATH)
        response = post_json(
            self._client,
            url,
            _build_payload(settings, question_text, temperature),
            _build_headers(settings),
        )
        return self._extract_response(response)

    def _extract_response(self, response: httpx.Response) -> ModelResponse:
        try:
            document = response.json()
            text = document["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LanguageModelError(
                "The LLM response is not in the expected format (choices[0].message.content)."
            ) from error
        return ModelResponse(text, extract_openai_token_usage(document))
