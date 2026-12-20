"""Central configuration for Research Agent (Groq + Local AI, zero Gemini)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider selection: "auto" (Groq if key set else Local), "groq", or "local"
    llm_provider: Literal["auto", "groq", "local"] = Field(default="auto")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_legacy_provider(cls, value: object) -> str:
        if not isinstance(value, str):
            return "auto"
        normalized = value.strip().lower()
        if normalized in ("auto", "groq", "local"):
            return normalized
        return "auto"

    # Groq Cloud configuration
    groq_api_key: str = Field(default="")
    groq_fast_model: str = Field(default="llama-3.1-8b-instant")
    groq_smart_model: str = Field(default="llama-3.3-70b-versatile")
    groq_max_tpm: int = Field(default=12000, ge=1000)
    groq_min_delay_sec: float = Field(default=0.25, ge=0.0)

    # Local AI configuration (Ollama default; also works with LM Studio, llama.cpp, vLLM)
    local_base_url: str = Field(default="http://localhost:11434/v1")
    local_api_key: str = Field(default="ollama")
    local_model: str = Field(default="")

    # Optional external search APIs (DuckDuckGo, Wikipedia, arXiv are always free & active)
    tavily_api_key: str = Field(default="")
    brave_api_key: str = Field(default="")
    searxng_url: str = Field(default="")

    # Storage and server paths
    data_dir: str = Field(default="data")
    outputs_dir: str = Field(default="outputs")
    port: int = Field(default=8000, ge=1, le=65535)

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def outputs_path(self) -> Path:
        p = Path(self.outputs_dir)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def db_path(self) -> Path:
        return self.data_path / "research.db"

    @property
    def has_groq_key(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and key != "your_groq_api_key_here"

    def active_search_providers(self) -> list[str]:
        """Return ordered list of currently enabled search backends."""
        providers = ["duckduckgo", "wikipedia", "arxiv"]
        if self.tavily_api_key.strip():
            providers.append("tavily")
        if self.brave_api_key.strip():
            providers.append("brave")
        if self.searxng_url.strip():
            providers.append("searxng")
        return providers


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
