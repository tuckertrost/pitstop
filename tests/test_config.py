from pathlib import Path

import pytest

from pitstop.config import OLLAMA_URL, PROJECT_ROOT, ConfigError, Settings, load_settings


def test_defaults_when_environment_is_empty():
    settings = load_settings({})

    assert settings.data_version == "0.1.0"
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.dist_dir == PROJECT_ROOT / "dist"
    assert settings.vehicles_file == PROJECT_ROOT / "vehicles.yaml"
    assert (settings.fetch_min_interval, settings.fetch_max_retries, settings.fetch_timeout) == (
        0.5,
        3,
        30.0,
    )
    assert settings.embed_model == "BAAI/bge-small-en-v1.5"
    assert settings.llm_base_url == OLLAMA_URL
    assert settings.vision_base_url == OLLAMA_URL
    assert (settings.judge_base_url, settings.judge_model) == (OLLAMA_URL, None)
    assert settings.demo_max_questions == 20
    assert settings.llm_model is None
    assert settings.llm_reasoning == "none"
    assert settings.llm_api_key is None
    assert settings.data_url_template is None


def test_environment_overrides_defaults():
    settings = load_settings(
        {
            "DATA_VERSION": "0.2.0",
            "DATA_DIR": "/tmp/pitstop-data",
            "LLM_MODEL": "llama3.1",
            "LLM_API_KEY": "test-key",
            "DEMO_MAX_QUESTIONS": "5",
        }
    )

    assert settings.data_version == "0.2.0"
    assert settings.data_dir == Path("/tmp/pitstop-data")
    assert settings.llm_model == "llama3.1"
    assert settings.llm_api_key == "test-key"
    assert settings.demo_max_questions == 5


def test_blank_values_fall_back_to_defaults():
    settings = load_settings({"DATA_VERSION": "  ", "LLM_MODEL": ""})

    assert settings.data_version == "0.1.0"
    assert settings.llm_model is None


@pytest.mark.parametrize("raw", ["twenty", "2.5", "0", "-3"])
def test_invalid_demo_max_questions_is_rejected(raw):
    with pytest.raises(ConfigError, match="DEMO_MAX_QUESTIONS"):
        load_settings({"DEMO_MAX_QUESTIONS": raw})


def test_require_returns_a_value_that_is_set():
    settings = Settings(llm_api_key="test-key")

    assert settings.require("llm_api_key") == "test-key"


def test_require_names_the_missing_environment_variable():
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        Settings().require("llm_api_key")


def test_data_url_fills_in_the_version():
    settings = Settings(
        data_version="0.3.0",
        data_url_template="https://example.com/data-v{version}/pitstop-data-{version}.zip",
    )

    assert settings.data_url() == "https://example.com/data-v0.3.0/pitstop-data-0.3.0.zip"


def test_data_url_without_a_template_raises():
    with pytest.raises(ConfigError, match="DATA_URL_TEMPLATE"):
        Settings().data_url()


def test_project_root_holds_pyproject_and_vehicles_file():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "vehicles.yaml").is_file()


def test_relative_paths_are_resolved_against_the_project_root():
    settings = load_settings({"DATA_DIR": "cache/data", "VEHICLES_FILE": "test-vehicles.yaml"})

    assert settings.data_dir == PROJECT_ROOT / "cache" / "data"
    assert settings.vehicles_file == PROJECT_ROOT / "test-vehicles.yaml"


def test_absolute_paths_are_kept(tmp_path):
    settings = load_settings({"VEHICLES_FILE": str(tmp_path / "v.yaml")})

    assert settings.vehicles_file == tmp_path / "v.yaml"


def test_http_settings_come_from_the_environment():
    settings = load_settings(
        {"FETCH_MIN_INTERVAL": "0", "FETCH_MAX_RETRIES": "5", "FETCH_TIMEOUT": "12.5"}
    )

    assert settings.fetch_min_interval == 0.0
    assert settings.fetch_max_retries == 5
    assert settings.fetch_timeout == 12.5


@pytest.mark.parametrize(
    ("name", "raw", "message"),
    [
        ("FETCH_MIN_INTERVAL", "-1", "at least 0"),
        ("FETCH_MAX_RETRIES", "2.5", "whole number"),
        ("FETCH_TIMEOUT", "soon", "a number"),
        ("FETCH_TIMEOUT", "0", "at least 1"),
    ],
)
def test_invalid_http_settings_are_rejected(name, raw, message):
    with pytest.raises(ConfigError, match=f"{name} must be.*{message}"):
        load_settings({name: raw})


def test_how_long_the_model_thinks_is_one_of_a_few_words():
    assert load_settings({"LLM_REASONING": "High"}).llm_reasoning == "high"
    with pytest.raises(ConfigError, match="LLM_REASONING must be one of none, low"):
        load_settings({"LLM_REASONING": "a lot"})


def test_the_judge_has_its_own_model_and_address():
    settings = load_settings({"JUDGE_MODEL": "gemma3:27b", "JUDGE_BASE_URL": "http://judge/v1"})

    assert (settings.judge_model, settings.judge_base_url) == ("gemma3:27b", "http://judge/v1")
    assert settings.llm_model is None
