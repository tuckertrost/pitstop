from pathlib import Path

import pytest

from pitstop.config import OLLAMA_URL, ConfigError, Settings, load_settings


def test_defaults_when_environment_is_empty():
    settings = load_settings({})

    assert settings.data_version == "0.1.0"
    assert settings.data_dir == Path("data")
    assert settings.dist_dir == Path("dist")
    assert settings.embed_model == "BAAI/bge-small-en-v1.5"
    assert settings.llm_base_url == OLLAMA_URL
    assert settings.vision_base_url == OLLAMA_URL
    assert settings.demo_max_questions == 20
    assert settings.llm_model is None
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
