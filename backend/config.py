from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Backend settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which model provider answers the chat. "mock" needs no keys and is for demos and tests.
    llm_provider: Literal["foundry", "openai", "anthropic", "mock"] = "mock"
    llm_model: str = "gpt-4.1-mini"  # for Foundry this is your deployment name
    llm_temperature: float | None = None
    llm_max_tokens: int = 1024

    # Azure AI Foundry (OpenAI v1-compatible endpoint), e.g. https://<resource>.openai.azure.com/openai/v1/
    foundry_base_url: str = ""
    foundry_api_key: str = ""
    foundry_use_entra_id: bool = False
    foundry_token_scope: str = "https://cognitiveservices.azure.com/.default"

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    anthropic_base_url: str = ""  # set to use Claude through a Foundry or other compatible endpoint

    # MCP server (Streamable HTTP)
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_api_key: str = ""

    # Agent behaviour
    max_tool_rounds: int = 6
    require_approval_for_writes: bool = True
    max_sessions: int = 500


@lru_cache
def get_settings() -> Settings:
    return Settings()
