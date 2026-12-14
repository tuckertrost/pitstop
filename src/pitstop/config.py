"""All Pitstop settings, read from environment variables in one place.

Other modules call `load_settings()` and read fields from the returned `Settings`.
Nothing else in the codebase reads `os.environ` directly.

Settings with a sensible default (paths, model names, the local Ollama URL) always have a
value. Relative paths are resolved against the project root (the folder holding
pyproject.toml), so commands work the same from any folder.

Settings that only some commands need (API keys, model choices) may be `None`;
call `Settings.require(...)` at the point of use, so a command fails with a clear message
only when it actually needs the missing value.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/v1"
REASONING = ("none", "low", "medium", "high", "default")
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/pitstop/config.py -> project root


class ConfigError(ValueError):
    """A setting is missing or has an invalid value."""


@dataclass(frozen=True)
class Settings:
    """Pitstop's settings. Field names match the environment variables, lowercased."""

    data_version: str = "0.1.0"
    data_url_template: str | None = None
    data_dir: Path = PROJECT_ROOT / "data"
    dist_dir: Path = PROJECT_ROOT / "dist"
    vehicles_file: Path = PROJECT_ROOT / "vehicles.yaml"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    llm_base_url: str = OLLAMA_URL
    llm_model: str | None = None
    llm_api_key: str | None = None
    # How long the model thinks first: one of REASONING. Thinking took a local model 50 seconds
    # for a lookup that took 3 without. "default" doesn't send the setting.
    llm_reasoning: str = "none"
    # The model that judges answers in `pitstop-eval --suite answers`. It shouldn't be the one
    # that writes them.
    judge_base_url: str = OLLAMA_URL
    judge_model: str | None = None
    judge_api_key: str | None = None
    vision_base_url: str = OLLAMA_URL
    vision_model: str | None = None
    demo_max_questions: int = 20
    # How data clients treat the APIs: seconds between requests to one host, retries after a
    # failure, and seconds to wait for a response. Named FETCH_*, not HTTP_*, because uv reads
    # HTTP_TIMEOUT for itself.
    fetch_min_interval: float = 0.5
    fetch_max_retries: int = 3
    fetch_timeout: float = 30.0

    @property
    def db_path(self) -> Path:
        """The database built by `pitstop-ingest build`."""
        return self.data_dir / "pitstop.db"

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
        data_dir=_path(get("DATA_DIR"), defaults.data_dir),
        dist_dir=_path(get("DIST_DIR"), defaults.dist_dir),
        vehicles_file=_path(get("VEHICLES_FILE"), defaults.vehicles_file),
        embed_model=get("EMBED_MODEL") or defaults.embed_model,
        llm_base_url=get("LLM_BASE_URL") or defaults.llm_base_url,
        llm_model=get("LLM_MODEL"),
        llm_api_key=get("LLM_API_KEY"),
        llm_reasoning=_choice("LLM_REASONING", get("LLM_REASONING"), defaults.llm_reasoning),
        judge_base_url=get("JUDGE_BASE_URL") or defaults.judge_base_url,
        judge_model=get("JUDGE_MODEL"),
        judge_api_key=get("JUDGE_API_KEY"),
        vision_base_url=get("VISION_BASE_URL") or defaults.vision_base_url,
        vision_model=get("VISION_MODEL"),
        demo_max_questions=_number(
            "DEMO_MAX_QUESTIONS", get("DEMO_MAX_QUESTIONS"), defaults.demo_max_questions, int, 1
        ),
        fetch_min_interval=_number(
            "FETCH_MIN_INTERVAL", get("FETCH_MIN_INTERVAL"), defaults.fetch_min_interval, float, 0
        ),
        fetch_max_retries=_number(
            "FETCH_MAX_RETRIES", get("FETCH_MAX_RETRIES"), defaults.fetch_max_retries, int, 0
        ),
        fetch_timeout=_number(
            "FETCH_TIMEOUT", get("FETCH_TIMEOUT"), defaults.fetch_timeout, float, 1
        ),
    )


def _choice(name: str, raw: str | None, default: str) -> str:
    value = (raw or default).lower()
    if value not in REASONING:
        raise ConfigError(f"{name} must be one of {', '.join(REASONING)}, got {raw!r}.")
    return value


def _path(raw: str | None, default: Path) -> Path:
    """A path setting; a relative value is taken as relative to the project root."""
    if raw is None:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _number[N: (int, float)](
    name: str, raw: str | None, default: N, kind: Callable[[str], N], minimum: N
) -> N:
    """Parse a numeric setting, or raise ConfigError naming the variable."""
    if raw is None:
        return default
    try:
        value = kind(raw)
    except ValueError:
        what = "a whole number" if kind is int else "a number"
        raise ConfigError(f"{name} must be {what}, got {raw!r}.") from None
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {value}.")
    return value
