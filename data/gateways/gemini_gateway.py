from urllib.parse import urlsplit

import httpx

from data.gateways.gateway_http import HTTPS_URL_SCHEME, ROOT_PATHS, normalize_url, post_json, with_default_path
from data.prompt_payload import extract_gemini_token_usage
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.token_usage import ModelResponse
from domain.errors import LanguageModelError
from domain.gateways.language_model_gateway import LanguageModelGateway

REQUEST_TIMEOUT_SECONDS = 300.0
GENERATE_CONTENT_PATH_TEMPLATE = "/v1beta/models/{model_name}:generateContent"
MODEL_REQUIRED_MESSAGE = "Gemini requires the Model field when the URL has no path."


def _build_headers(settings: LanguageModelSettings) -> dict:
    if not settings.api_key:
        return {}
    return {"x-goog-api-key": settings.api_key}


def _effective_temperature(settings: LanguageModelSettings, temperature: float | None) -> float | None:
    if temperature is not None:
        return temperature
    if settings.prompt is not None:
        return settings.prompt.effective_temperature
    return None


def _build_payload(settings: LanguageModelSettings, question_text: str, temperature: float | None) -> dict:
    payload = {"contents": [{"role": "user", "parts": [{"text": question_text}]}]}
    if settings.prompt is not None and settings.prompt.has_system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": settings.prompt.system_prompt}]}
    chosen_temperature = _effective_temperature(settings, temperature)
    if chosen_temperature is not None:
        payload["generationConfig"] = {"temperature": chosen_temperature}
    return payload


class GeminiGateway(LanguageModelGateway):
    def __init__(self, client: httpx.Client | None = None):
        self._client = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    def ask(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> str:
        return self.ask_with_metadata(settings, question_text, temperature).text

    def ask_with_metadata(
        self, settings: LanguageModelSettings, question_text: str, temperature: float | None = None
    ) -> ModelResponse:
        response = post_json(
            self._client,
            self._resolve_url(settings),
            _build_payload(settings, question_text, temperature),
            _build_headers(settings),
        )
        return self._extract_response(response)

    def _resolve_url(self, settings: LanguageModelSettings) -> str:
        url = normalize_url(settings.endpoint_url, HTTPS_URL_SCHEME)
        model_name = (settings.model_name or "").strip()
        if not model_name:
            if urlsplit(url).path in ROOT_PATHS:
                raise LanguageModelError(MODEL_REQUIRED_MESSAGE)
            return url
        return with_default_path(url, GENERATE_CONTENT_PATH_TEMPLATE.format(model_name=model_name))

    def _extract_response(self, response: httpx.Response) -> ModelResponse:
        try:
            document = response.json()
            parts = document["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise LanguageModelError(
                "The LLM response is not in the expected format (candidates[0].content.parts[].text)."
            ) from error
        return ModelResponse(text, extract_gemini_token_usage(document))
