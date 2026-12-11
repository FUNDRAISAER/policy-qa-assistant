import os
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    def __init__(self, api_key: str, model: str) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key, timeout=25.0, max_retries=1)
        self._model = model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=800,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


class OpenAICompatibleClient:
    """Works with OpenAI, Gemini, Ollama, OpenRouter, Groq via base_url."""

    def __init__(self, api_key: str, model: str, base_url: str | None) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=25.0, max_retries=1)
        self._model = model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=800,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content or ""


def build_llm_from_env() -> LLMClient:
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "")
    if not api_key or not model:
        raise RuntimeError("Set LLM_API_KEY and LLM_MODEL (see .env.example)")

    if provider == "anthropic":
        return AnthropicClient(api_key, model)
    if provider == "openai":
        return OpenAICompatibleClient(api_key, model, os.getenv("LLM_BASE_URL") or None)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}' (use 'anthropic' or 'openai')")
