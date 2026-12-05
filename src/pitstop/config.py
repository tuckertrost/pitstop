"""All Pitstop settings, read from environment variables in one place.

Other modules call `load_settings()` and read fields from the returned `Settings`.
Nothing else in the codebase reads `os.environ` directly.

Settings with a sensible default (paths, model names, the local Ollama URL) always have a
value. Settings that only some commands need (API keys, model choices) may be `None`;
call `Settings.require(...)` at the point of use, so a command fails with a clear message
only when it actually needs the missing value.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/v1"


class ConfigError(ValueError):
    """A setting is missing or has an invalid value."""


@dataclass(frozen=True)
class Settings:
    """Pitstop's settings. Field names match the environment variables, lowercased."""

    data_version: str = "0.1.0"
    data_url_template: str | None = None
    data_dir: Path = Path("data")
    dist_dir: Path = Path("dist")
    embed_model: str = "BAAI/bge-small-en-v1.5"
    llm_base_url: str = OLLAMA_URL
    llm_model: str | None = None
    llm_api_key: str | None = None
    vision_base_url: str = OLLAMA_URL
    vision_model: str | None = None
    demo_max_questions: int = 20

    def require(self, name: str) -> str:
        """Return the setting called `name`, or raise ConfigError if it isn't set.

        Use for settings that only some commands need, for example
        `settings.require("llm_api_key")` just before calling the model.
        """
        value = getattr(self, name)
        if value is None:
            raise ConfigError(
                f"Setting {name.upper()} is not set. Add it to your environment or .env file "
                "(see .env.example)."
            )
        return str(value)

    def data_url(self) -> str:
        """Download URL of the data bundle for `data_version`."""
        template = self.require("data_url_template")
        return template.format(version=self.data_version)


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from environment variables.

    `environ` defaults to the real environment; tests pass a plain dict instead.
    Blank values count as unset, so an empty line in .env falls back to the default.
    """
    env = os.environ if environ is None else environ
    defaults = Settings()

    def get(name: str) -> str | None:
        value = env.get(name, "").strip()
        return value or None

    return Settings(
        data_version=get("DATA_VERSION") or defaults.data_version,
        data_url_template=get("DATA_URL_TEMPLATE"),
        data_dir=Path(get("DATA_DIR") or defaults.data_dir),
        dist_dir=Path(get("DIST_DIR") or defaults.dist_dir),
        embed_model=get("EMBED_MODEL") or defaults.embed_model,
        llm_base_url=get("LLM_BASE_URL") or defaults.llm_base_url,
        llm_model=get("LLM_MODEL"),
        llm_api_key=get("LLM_API_KEY"),
        vision_base_url=get("VISION_BASE_URL") or defaults.vision_base_url,
        vision_model=get("VISION_MODEL"),
        demo_max_questions=_parse_positive_int(
            "DEMO_MAX_QUESTIONS", get("DEMO_MAX_QUESTIONS"), defaults.demo_max_questions
        ),
    )


def _parse_positive_int(name: str, raw: str | None, default: int) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}.") from None
    if value <= 0:
        raise ConfigError(f"{name} must be greater than 0, got {value}.")
    return value
