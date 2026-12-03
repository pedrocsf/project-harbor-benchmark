import csv
import json
from datetime import datetime

import httpx
import pytest

from data.gateways.anthropic_gateway import AnthropicGateway
from data.gateways.gemini_gateway import GeminiGateway
from data.gateways.openai_compatible_gateway import OpenAiCompatibleGateway
from data.gateways.provider_routing_gateway import ProviderRoutingGateway
from data.gateways.rag_endpoint_gateway import RagEndpointGateway
from data.repositories.file_result_repository import FileResultRepository
from data.repositories.json_run_import_repository import JsonRunImportRepository
from domain.entities.evaluation_result import EvaluationResult
from domain.entities.language_model_settings import LanguageModelSettings
from domain.entities.prompt_settings import PromptSettings
from domain.entities.question import Question
from domain.entities.question_score import QuestionScore
from domain.entities.rag_endpoint_settings import RagEndpointSettings
from domain.entities.token_usage import TokenUsage
from domain.scoring.exact_match_scoring_method import ExactMatchScoringMethod
from domain.usecases.load_imported_run import LoadImportedRun


def build_client(captured: list[dict], response_payload: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=response_payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_gateway_sends_system_prompt_temperature_and_reads_tokens():
    captured: list[dict] = []
    client = build_client(
        captured,
        {
            "choices": [{"message": {"content": "Paris"}}],
            "usage": {"prompt_tokens": 24, "completion_tokens": 3},
        },
    )
    prompt = PromptSettings(system_prompt="Reply with one word.", set_temperature=True, temperature=0.3)
    settings = LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions", model_name="local", prompt=prompt)

    response = OpenAiCompatibleGateway(client).ask_with_metadata(settings, "Capital of France?")

    assert captured[0]["messages"] == [
        {"role": "system", "content": "Reply with one word."},
        {"role": "user", "content": "Capital of France?"},
    ]
    assert captured[0]["temperature"] == 0.3
    assert response.text == "Paris"
    assert response.token_usage == TokenUsage(24, 3)


def test_anthropic_gateway_sends_system_prompt_and_reads_tokens():
    captured: list[dict] = []
    client = build_client(
        captured,
        {
            "content": [{"type": "text", "text": "Paris"}],
            "usage": {"input_tokens": 18, "output_tokens": 4},
        },
    )
    prompt = PromptSettings(system_prompt="Be concise.", set_temperature=True, temperature=0.2)
    settings = LanguageModelSettings(
        "https://api.anthropic.com", api_key="key", model_name="claude-test", prompt=prompt
    )

    response = AnthropicGateway(client).ask_with_metadata(settings, "Capital?")

    assert captured[0]["system"] == "Be concise."
    assert captured[0]["temperature"] == 0.2
    assert response.text == "Paris"
    assert response.token_usage == TokenUsage(18, 4)


def test_gemini_gateway_sends_system_instruction_and_reads_tokens():
    captured: list[dict] = []
    client = build_client(
        captured,
        {
            "candidates": [{"content": {"parts": [{"text": "Paris"}]}}],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 2},
        },
    )
    prompt = PromptSettings(system_prompt="Answer concisely.", set_temperature=True, temperature=0.5)
    settings = LanguageModelSettings(
        "https://generativelanguage.googleapis.com", api_key="key", model_name="gemini-test", prompt=prompt
    )

    response = GeminiGateway(client).ask_with_metadata(settings, "Capital?")

    assert captured[0]["systemInstruction"] == {"parts": [{"text": "Answer concisely."}]}
    assert captured[0]["generationConfig"] == {"temperature": 0.5}
    assert response.text == "Paris"
    assert response.token_usage == TokenUsage(15, 2)


def test_provider_routing_gateway_forwards_ask_with_metadata():
    captured: list[dict] = []
    client = build_client(
        captured,
        {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        },
    )
    gateway = ProviderRoutingGateway(
        OpenAiCompatibleGateway(client), AnthropicGateway(client), GeminiGateway(client)
    )
    settings = LanguageModelSettings("http://127.0.0.1:1234/v1/chat/completions")

    response = gateway.ask_with_metadata(settings, "Ping")

    assert response.text == "OK"
    assert response.token_usage == TokenUsage(5, 1)


def test_rag_endpoint_gateway_sends_system_prompt_and_reads_tokens():
    captured: list[dict] = []
    client = build_client(
        captured,
        {
            "answer": "Paris",
            "contexts": ["Paris is the capital."],
            "usage": {"prompt_tokens": 30, "completion_tokens": 6},
        },
    )
    prompt = PromptSettings(system_prompt="Use only contexts.", set_temperature=True, temperature=0.1)
    settings = RagEndpointSettings("http://127.0.0.1:8000/rag", prompt=prompt)

    answer = RagEndpointGateway(client).ask(settings, "Capital?")

    assert captured[0] == {
        "question": "Capital?",
        "system_prompt": "Use only contexts.",
        "temperature": 0.1,
    }
    assert answer.answer == "Paris"
    assert answer.token_usage == TokenUsage(30, 6)


def test_file_result_repository_persists_prompt_tokens_and_attempts_and_reimports(tmp_path):
    prompt = PromptSettings(
        label="v2-json",
        system_prompt="Return JSON.",
        user_prompt_template="Q: {question}",
        set_temperature=True,
        temperature=0.4,
        runs_per_question=2,
    )
    scores = (
        QuestionScore(
            Question("1", "Capital?", "Paris"),
            "Paris",
            0.5,
            1.2,
            token_usage=TokenUsage(20, 4),
            attempt_answers=("Paris", "Lyon"),
            attempt_scores=(1.0, 0.0),
        ),
    )
    result = EvaluationResult(scores, datetime(2026, 12, 3, 15, 0, 0), ExactMatchScoringMethod(), prompt=prompt)
    json_path = tmp_path / "run.json"
    csv_path = tmp_path / "run.csv"

    FileResultRepository().save(result, json_path)
    FileResultRepository().save(result, csv_path)

    document = json.loads(json_path.read_text(encoding="utf-8"))
    assert document["prompt"]["label"] == "v2-json"
    assert document["prompt"]["system_prompt"] == "Return JSON."
    assert document["prompt"]["runs_per_question"] == 2
    assert document["metrics"]["total_input_tokens"] == 20
    assert document["metrics"]["total_output_tokens"] == 4
    assert document["scores"][0]["input_tokens"] == 20
    assert document["scores"][0]["output_tokens"] == 4
    assert document["scores"][0]["attempt_answers"] == ["Paris", "Lyon"]
    assert document["scores"][0]["attempt_scores"] == [1.0, 0.0]

    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows[0]["input_tokens"] == "20"
    assert rows[0]["output_tokens"] == "4"

    imported = LoadImportedRun(JsonRunImportRepository()).execute(json_path)
    assert imported.prompt == prompt
    assert imported.has_multiple_runs
    assert imported.answers[0].token_usage == TokenUsage(20, 4)
    assert imported.answers[0].attempt_answers == ("Paris", "Lyon")
