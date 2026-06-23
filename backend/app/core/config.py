# ============================================================
# config.py — Centralized settings / configuration
#
# All environment variables (API keys, model names, etc.) are
# read here in one place. Every other file imports `settings`
# from here instead of calling os.getenv() directly.
#
# Why centralize config?
#   If a key name ever changes, you update it in one place only.
#   It also makes it easy to see all configurable values at a glance.
# ============================================================

import os
from dotenv import load_dotenv

# Load TAVILY_API_KEY from .env.example (Anthropic key comes from Doppler)
_env_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env.example")
load_dotenv(dotenv_path=_env_path)


class Settings:
    """Holds all configuration values read from environment variables."""

    # API keys
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # LLM provider — "groq", "gemini", or "anthropic"
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

    MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "3"))
    ALLOWED_ORIGINS: list[str] = ["*"]

    def validate(self) -> None:
        missing = []
        if not self.TAVILY_API_KEY:
            missing.append("TAVILY_API_KEY")
        if self.LLM_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
            missing.append("GEMINI_API_KEY")
        if self.LLM_PROVIDER == "groq" and not self.GROQ_API_KEY:
            missing.append("GROQ_API_KEY")
        if self.LLM_PROVIDER == "anthropic" and not self.ANTHROPIC_API_KEY:
            missing.append("ANTHROPIC_API_KEY")
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}. "
                "Check your .env.example file."
            )


settings = Settings()
