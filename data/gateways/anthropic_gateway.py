import httpx

from data.gateways.gateway_http import HTTPS_URL_SCHEME, normalize_url, post_json, with_default_path
from data.prompt_payload import extract_anthropic_token_usage
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.token_usage import ModelResponse
from domain.errors import LanguageModelError
from domain.gateways.language_model_gateway import LanguageModelGateway

REQUEST_TIMEOUT_SECONDS = 300.0
MESSAGES_PATH = "/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
MAX_OUTPUT_TOKENS = 4096
MINIMUM_TEMPERATURE = 0.0
MAXIMUM_TEMPERATURE = 1.0
TEXT_BLOCK_TYPE = "text"
MODEL_REQUIRED_MESSAGE = "Anthropic requires the Model field."


def _build_headers(settings: LanguageModelSettings) -> dict:
    headers = {"anthropic-version": ANTHROPIC_VERSION}
    if settings.api_key:
        headers["x-api-key"] = settings.api_key
    return headers


def _effective_temperature(settings: LanguageModelSettings, temperature: float | None) -> float | None:
    if temperature is not None:
        return temperature
    if settings.prompt is not None:
        return settings.prompt.effective_temperature
    return None


def _build_payload(settings: LanguageModelSettings, question_text: str, temperature: float | None) -> dict:
    payload = {
        "model": settings.model_name,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": [{"role": "user", "content": question_text}],
    }
    if settings.prompt is not None and settings.prompt.has_system_prompt:
        payload["system"] = settings.prompt.system_prompt
    chosen_temperature = _effective_temperature(settings, temperature)
    if chosen_temperature is not None:
        payload["temperature"] = min(max(chosen_temperature, MINIMUM_TEMPERATURE), MAXIMUM_TEMPERATURE)
    return payload


class AnthropicGateway(LanguageModelGateway):
    def __init__(self, client: httpx.Client | None = None):
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    def ask(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        if not settings.model_name:
            raise LanguageModelError(MODEL_REQUIRED_MESSAGE)
        url = with_default_path(normalize_url(settings.endpoint_url, HTTPS_URL_SCHEME), MESSAGES_PATH)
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
            blocks = document["content"]
            text = "".join(block["text"] for block in blocks if block["type"] == TEXT_BLOCK_TYPE)
        except (ValueError, KeyError, TypeError) as error:
            raise LanguageModelError(
                "The LLM response is not in the expected format (content[].text)."
            ) from error
        return ModelResponse(text, extract_anthropic_token_usage(document))
