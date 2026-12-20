"""Tests for unified async Groq + Local AI LLM client and <think> stream filter."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from src.config import Settings
from src.llm import LLMClient, ThinkTagFilter


def test_think_tag_filter_across_chunk_boundaries():
    f = ThinkTagFilter()
    chunks = ["<thi", "nk>secret ", "reasoning</th", "ink>Hello ", "world!"]
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "Hello world!"


def test_think_tag_filter_preserves_normal_text_and_angle_brackets():
    f = ThinkTagFilter()
    chunks = ["x < 5 and ", "y > 3. ", "No think tags here."]
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "x < 5 and y > 3. No think tags here."


def test_think_tag_filter_handles_multiple_blocks():
    f = ThinkTagFilter()
    text = "<think>one</think>Answer A. <think>two</think>Answer B."
    assert f.feed(text) + f.flush() == "Answer A. Answer B."


async def test_list_local_models_ollama_tags(monkeypatch: pytest.MonkeyPatch):
    settings = Settings(_env_file=None, local_base_url="http://localhost:11434/v1")
    client = LLMClient(settings)

    async def fake_get(self, url, **kwargs):
        if url.endswith("/api/tags"):
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3.5:4b"}, {"name": "llama3.2:3b"}]},
                request=httpx.Request("GET", url),
            )
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    models = await client.list_local_models()
    assert models == ["qwen3.5:4b", "llama3.2:3b"]


async def test_list_local_models_falls_back_to_v1_models(monkeypatch: pytest.MonkeyPatch):
    settings = Settings(_env_file=None, local_base_url="http://localhost:1234/v1")
    client = LLMClient(settings)

    async def fake_get(self, url, **kwargs):
        if url.endswith("/api/tags"):
            return httpx.Response(404, request=httpx.Request("GET", url))
        if url.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "local-lmstudio-model"}]},
                request=httpx.Request("GET", url),
            )
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    models = await client.list_local_models()
    assert models == ["local-lmstudio-model"]


async def test_list_local_models_offline_returns_empty(monkeypatch: pytest.MonkeyPatch):
    settings = Settings(_env_file=None, local_base_url="http://localhost:11434/v1")
    client = LLMClient(settings)

    async def fake_get(self, url, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    assert await client.list_local_models() == []


async def test_resolve_provider_auto_prefers_groq_when_key_present():
    settings = Settings(_env_file=None, llm_provider="auto", groq_api_key="gsk_test123")
    client = LLMClient(settings)
    assert await client.resolve_provider() == "groq"


async def test_resolve_provider_auto_falls_back_to_local_without_groq_key():
    settings = Settings(_env_file=None, llm_provider="auto", groq_api_key="")
    client = LLMClient(settings)
    assert await client.resolve_provider() == "local"


async def test_complete_and_complete_json_with_mocked_local_client():
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
    )
    client = LLMClient(settings)

    fake_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='<think>plan</think>```json\n{"queries": ["quantum computing 2026"]}\n```'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=20),
    )

    mock_openai = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_completion))
        )
    )
    client._local_client = mock_openai

    parsed = await client.complete_json([{"role": "user", "content": "plan"}])
    assert parsed == {"queries": ["quantum computing 2026"]}


async def test_stream_strips_think_tags_and_records_metrics():
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
    )
    client = LLMClient(settings)

    async def fake_stream():
        for text in ["<think>hmm", "</think>Solid ", "answer [1]."]:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=text))],
                usage=None,
            )

    mock_openai = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_stream()))
        )
    )
    client._local_client = mock_openai

    tokens = [
        tok
        async for tok in client.stream(
            [{"role": "user", "content": "test"}],
            provider="local",
            model="qwen3.5:4b",
        )
    ]
    assert "".join(tokens) == "Solid answer [1]."
    assert client.last_metrics["provider"] == "local"
    assert client.last_metrics["model"] == "qwen3.5:4b"
    assert client.last_metrics["completion_tokens"] > 0
