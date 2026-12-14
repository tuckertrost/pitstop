import json

import httpx2
import openai
import pytest

from pitstop.config import ConfigError, Settings
from pitstop.llm.client import ModelError, OpenAIChat, Reply, ToolCall

URL = "http://model.test/v1"
QUESTION = [{"role": "user", "content": "Hi"}]
TOOL = {"type": "function", "function": {"name": "get_recalls", "parameters": {}}}


def chat(answer, reasoning="none"):
    """A client whose network answers with this, and the requests it got."""
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = openai.OpenAI(
        base_url=URL,
        api_key="key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    return OpenAIChat(client, "qwen3:14b", URL, reasoning), requests


def says(content=None, *, tool_calls=None, finish_reason="stop"):
    message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    choice = {"index": 0, "finish_reason": finish_reason, "message": message}
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice]}
    return httpx2.Response(200, json=body)


def test_text_comes_back():
    model, [*requests] = chat(says(" Hello. "))

    assert model.reply(QUESTION, []) == Reply("Hello.")


def test_tool_calls_come_back_as_the_model_wrote_them():
    call = {"id": "c1", "type": "function", "function": {"name": "get_recalls", "arguments": "{x"}}
    model, requests = chat(says(tool_calls=[call]))

    assert model.reply(QUESTION, [TOOL]) == Reply("", (ToolCall("c1", "get_recalls", "{x"),))
    assert requests[0]["tools"] == [TOOL]
    assert requests[0]["messages"] == QUESTION


def test_thinking_is_off_and_answers_repeat_unless_set_otherwise():
    for reasoning in ("none", "high", "default"):
        model, requests = chat(says("Hi"), reasoning)
        model.reply(QUESTION, [])
        [request] = requests
        assert "tools" not in request
        if reasoning == "none":
            assert (request["reasoning_effort"], request["temperature"]) == ("none", 0)
        else:
            assert "temperature" not in request  # at 0, thinking can go in circles
            assert request.get("reasoning_effort") == {"high": "high"}.get(reasoning)
            assert request["max_tokens"] > 1500


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ("<think>Hmm.\nOil?</think>\n\n3 quarts.", "3 quarts."),
        ("<think>never ends", ""),
    ],
)
def test_thinking_is_not_part_of_the_answer(content, text):
    model, _ = chat(says(content))

    assert model.reply(QUESTION, []).text == text


def test_an_answer_that_was_cut_off_is_marked():
    model, _ = chat(says("The first", finish_reason="length"))

    assert model.reply(QUESTION, []).cut_off


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx2.ConnectError("refused"), "Can't reach a model at http://model.test/v1"),
        (httpx2.ReadTimeout("slow"), "took more than 300 seconds"),
        (httpx2.Response(404, json={}), "no model 'qwen3:14b'"),
        (httpx2.Response(429, json={}), "Wait a minute"),
        (httpx2.Response(401, json={}), "Check LLM_API_KEY"),
        (httpx2.Response(500, json={}), "qwen3:14b failed"),
        (httpx2.Response(200, json={"choices": []}), "empty response"),
    ],
)
def test_failures_say_what_to_do(failure, message):
    model, _ = chat(failure)

    with pytest.raises(ModelError, match=message):
        model.reply(QUESTION, [])


def test_a_model_must_be_chosen():
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        OpenAIChat.from_settings(Settings())
    model = OpenAIChat.from_settings(Settings(llm_model="qwen3:14b", llm_reasoning="low"))
    assert (model.model, model.reasoning) == ("qwen3:14b", "low")


def test_the_judge_has_its_own_key():
    settings = Settings(llm_api_key="one", judge_model="m", judge_api_key="two")

    assert OpenAIChat.judge_from_settings(settings)._client.api_key == "two"


def test_the_judge_is_set_up_from_its_own_settings():
    with pytest.raises(ConfigError, match="JUDGE_MODEL"):
        OpenAIChat.judge_from_settings(Settings(llm_model="qwen3:14b"))

    settings = Settings(
        llm_model="qwen3:14b", llm_reasoning="low", judge_model="gemma3:27b", judge_base_url="u"
    )
    judge = OpenAIChat.judge_from_settings(settings)
    assert (judge.model, judge._base_url, judge.reasoning) == ("gemma3:27b", "u", "none")
