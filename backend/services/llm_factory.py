"""Choose the chat LLM client and its prompt layout from settings."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any

from config import Settings
from services import gemini_prompt, ollama_prompt
from services.gemini_client import GeminiClient
from services.ollama_client import OllamaClient


@dataclass(frozen=True)
class ChatLLM:
    """A chat client plus the settings that depend on which provider it is."""

    provider: str
    model: str
    client: Any
    prompt: ModuleType
    num_ctx: int
    think: bool | None


def create_chat_llm(app_settings: Settings, ollama_client: OllamaClient) -> ChatLLM:
    """Build the chat LLM for ``LLM_PROVIDER`` (``ollama`` or ``gemini``)."""
    if app_settings.llm_provider == "gemini":
        client = GeminiClient(
            api_key=app_settings.gemini_api_key.get_secret_value(),
            model=app_settings.gemini_model,
            timeout=app_settings.gemini_timeout_seconds,
            temperature=app_settings.gemini_temperature,
            max_tokens=app_settings.gemini_max_output_tokens,
        )
        return ChatLLM(
            provider="gemini",
            model=app_settings.gemini_model,
            client=client,
            prompt=gemini_prompt,
            num_ctx=app_settings.gemini_context_tokens,
            think=None,
        )
    return ChatLLM(
        provider="ollama",
        model=app_settings.ollama_model,
        client=ollama_client,
        prompt=ollama_prompt,
        num_ctx=app_settings.ollama_num_ctx,
        think=app_settings.ollama_think,
    )
