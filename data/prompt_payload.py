from domain.entities.prompt_settings import (
    DEFAULT_USER_PROMPT_TEMPLATE,
    MINIMUM_RUNS_PER_QUESTION,
    MINIMUM_TEMPERATURE,
    PromptSettings,
)
from domain.entities.token_usage import TokenUsage


def prompt_to_payload(prompt: PromptSettings) -> dict:
    return {
        "label": prompt.label,
        "system_prompt": prompt.system_prompt,
        "user_prompt_template": prompt.user_prompt_template,
        "set_temperature": prompt.set_temperature,
        "temperature": prompt.temperature,
        "runs_per_question": prompt.runs_per_question,
    }


def parse_prompt_payload(payload: object) -> PromptSettings | None:
    if not isinstance(payload, dict):
        return None
    label = payload.get("label", "")
    system_prompt = payload.get("system_prompt", "")
    user_prompt_template = payload.get("user_prompt_template", DEFAULT_USER_PROMPT_TEMPLATE)
    set_temperature = bool(payload.get("set_temperature", False))
    temperature = float(payload.get("temperature", MINIMUM_TEMPERATURE))
    runs_per_question = int(payload.get("runs_per_question", MINIMUM_RUNS_PER_QUESTION))
    return PromptSettings(
        label=str(label) if label is not None else "",
        system_prompt=str(system_prompt) if system_prompt is not None else "",
        user_prompt_template=str(user_prompt_template) if user_prompt_template is not None else DEFAULT_USER_PROMPT_TEMPLATE,
        set_temperature=set_temperature,
        temperature=temperature,
        runs_per_question=runs_per_question,
    )


def parse_token_usage(input_value: object, output_value: object) -> TokenUsage | None:
    input_tokens = _non_negative_int(input_value)
    output_tokens = _non_negative_int(output_value)
    if input_tokens is None and output_tokens is None:
        return None
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def extract_openai_token_usage(document: object) -> TokenUsage | None:
    if not isinstance(document, dict):
        return None
    usage = document.get("usage")
    if not isinstance(usage, dict):
        return None
    input_value = usage.get("prompt_tokens", usage.get("input_tokens"))
    output_value = usage.get("completion_tokens", usage.get("output_tokens"))
    return parse_token_usage(input_value, output_value)


def extract_anthropic_token_usage(document: object) -> TokenUsage | None:
    if not isinstance(document, dict):
        return None
    usage = document.get("usage")
    if not isinstance(usage, dict):
        return None
    return parse_token_usage(usage.get("input_tokens"), usage.get("output_tokens"))


def extract_gemini_token_usage(document: object) -> TokenUsage | None:
    if not isinstance(document, dict):
        return None
    usage = document.get("usageMetadata")
    if not isinstance(usage, dict):
        return None
    return parse_token_usage(usage.get("promptTokenCount"), usage.get("candidatesTokenCount"))


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value
