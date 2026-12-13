"""Drafting, checking and reading the descriptions of symbols."""

import json
from base64 import b64decode
from io import BytesIO

import httpx
import pytest
from PIL import Image

from pitstop.config import PROJECT_ROOT
from pitstop.core.models import Figure
from pitstop.ingest.descriptions import (
    Description,
    DescriptionError,
    add_drafts,
    description_report,
    load_descriptions,
    lost_descriptions,
    parse_answer,
    to_describe,
    vision_model,
)


def figure(code: str, *, kind: str = "symbol", name: str = "Low Fuel Indicator", page: int = 89):
    return Figure(
        f"honda/{code}", "2022-honda-cr-v", None, kind, name, page, "m.pdf", page + 2, 9, 9
    )


def screen(shade: int = 30) -> bytes:
    file = BytesIO()
    image = Image.new("RGB", (90, 40), (shade, shade, shade))
    image.paste((shade + 60,) * 3, (20, 10, 40, 30))
    image.save(file, "WEBP", lossless=True)
    return file.getvalue()


# --- which pictures -------------------------------------------------------------------------


def test_symbols_and_the_messages_beside_them_are_described_once():
    fuel, message = figure("fuel"), figure("message", kind="picture", name="Canada")
    again = figure("fuel", page=90)
    others = [
        figure("drawing", kind="picture", name=""),
        figure("button", kind="picture", page=179),  # in a table without symbols
    ]

    assert to_describe([fuel, message, again, *others]) == [fuel, message]


# --- the file -------------------------------------------------------------------------------


def test_drafts_are_added_for_new_pictures_only(tmp_path):
    path = tmp_path / "descriptions" / "honda.yaml"
    seen = []

    def describe(image, name):
        seen.append(name)
        return "", "A gas pump: with a hose."

    assert add_drafts(path, [figure("a")], lambda _: screen(), describe) == 1
    # Someone corrects it, and leaves a comment.
    path.write_text(path.read_text().replace("checked: false", "checked: true  # ok"))
    more = [figure("a"), figure("b", name='"Hood" Open')]
    assert add_drafts(path, more, lambda _: screen(), describe) == 1

    assert seen == ["Low Fuel Indicator", '"Hood" Open']
    found = load_descriptions(path)
    assert found["honda/a"] == Description(
        "honda/a",
        "2022-honda-cr-v p. 89",
        "",
        "A gas pump: with a hose.",
        checked=True,
    )
    assert not found["honda/b"].checked
    assert "# ok" in path.read_text()
    assert path.read_text().count("What the pictures in this brand's manuals look like") == 1


def test_a_draft_starts_on_a_new_line(tmp_path):
    """Some editors leave out the newline at the end of a file."""
    path = tmp_path / "honda.yaml"
    path.write_text("- {figure: honda/a, printed: p}")

    add_drafts(path, [figure("b")], lambda _: screen(), lambda *_: ("HOLD", ""))

    assert list(load_descriptions(path)) == ["honda/a", "honda/b"]


def test_checked_descriptions_without_a_picture_are_found():
    entries = [
        Description("honda/a", "2022-honda-cr-v p. 89", "HOLD", checked=True),
        Description("honda/b", "2022-honda-cr-v p. 90", "HOLD", checked=True),
        Description("honda/c", "2022-honda-cr-v p. 91", "HOLD"),  # only a draft
        Description("honda/d", "2022-honda-civic p. 89", "HOLD", checked=True),  # another car's
    ]

    assert lost_descriptions(entries, [figure("a")], "2022-honda-cr-v") == [entries[1]]


def test_stopping_halfway_keeps_the_drafts_so_far(tmp_path):
    path = tmp_path / "honda.yaml"

    def describe(image, name):
        if name == "Second":
            raise DescriptionError("no answer")
        return "HOLD", ""

    with pytest.raises(DescriptionError):
        add_drafts(path, [figure("a"), figure("b", name="Second")], lambda _: screen(), describe)

    assert list(load_descriptions(path)) == ["honda/a"]


def test_sentences_from_the_manual_stay_out_of_the_file(tmp_path):
    path = tmp_path / "honda.yaml"

    add_drafts(
        path, [figure("a", name="Appears when it's open.")], lambda _: screen(), lambda *_: ("", "")
    )

    assert "Appears" not in path.read_text()


@pytest.mark.parametrize("path", sorted((PROJECT_ROOT / "descriptions").glob("*.yaml")))
def test_the_repos_own_descriptions_are_all_checked(path):
    descriptions = load_descriptions(path)
    assert descriptions
    assert [d.figure for d in descriptions.values() if not d.checked] == []


def test_no_file_means_no_descriptions(tmp_path):
    assert load_descriptions(tmp_path / "nope.yaml") == {}


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ("{figure: a, printed: p, look: x}", "entry 1: .*unexpected keyword.*'look'"),
        ("{figure: a}", "entry 1: .*missing.*'printed'"),
        ("{figure: a, printed: p, words: 4}", "entry 1: put quotes around 'words'"),
        ("{figure: a, printed: p, checked: 'no'}", r"\(a\): 'checked' must be true"),
        ("{figure: a, printed: p, checked: true}", r"\(a\): it's checked, but has no"),
        ("{figure: a, printed: p}\n- {figure: a, printed: p}", "described twice"),
        ("[", "not valid YAML"),
    ],
)
def test_mistakes_in_the_file_are_named(tmp_path, entry, problem):
    path = tmp_path / "honda.yaml"
    path.write_text(f"- {entry}\n")

    with pytest.raises(DescriptionError, match=problem):
        load_descriptions(path)


# --- the vision model -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("WORDS: none\nLOOKS: A gas pump.", ("", "A gas pump.")),
        ('WORDS: "Hood Open"\n\nLOOKS: None.', ("Hood Open", "")),
        (
            "**WORDS:** HOLD\nor (A)\n**LOOKS:** A box\nwith letters.",
            ("HOLD or (A)", "A box with letters."),
        ),
        ("It's a gas pump.", ("", "It's a gas pump.")),
    ],
)
def test_the_answer_is_split_into_words_and_looks(answer, expected):
    assert parse_answer(answer) == expected


def test_the_model_gets_a_dark_screen_as_dark_words_on_white():
    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        message = {"content": "WORDS: Hood Open\nLOOKS: A car."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    describe = vision_model(
        "http://localhost:11434/v1/",
        "some-model",
        httpx.Client(transport=httpx.MockTransport(reply)),
    )

    with Image.open(BytesIO(screen())) as image:
        assert describe(image, "Appears when the hood is opened.") == ("Hood Open", "A car.")

    [request] = requests
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    body = json.loads(request.content)
    assert body["model"] == "some-model"
    text, picture = body["messages"][0]["content"]
    assert "Appears when the hood is opened." in text["text"]
    with Image.open(BytesIO(b64decode(picture["image_url"]["url"].split(",")[1]))) as sent:
        assert sent.size == (900, 400)
        assert sent.getpixel((20, 20)) > 240  # the dark background
        assert sent.getpixel((300, 200)) < 15  # the lighter shape on it


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"choices": [{"message": {"content": "LOOKS: A car."}}]}),
        httpx.Response(200, text="hi"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
    ],
)
def test_a_model_that_cant_be_used_is_reported(response):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: response))

    with (
        Image.open(BytesIO(screen())) as image,
        pytest.raises(DescriptionError, match="some-model at http://x gave no answer"),
    ):
        vision_model("http://x", "some-model", client)(image, "Name")


# --- the page to check them on --------------------------------------------------------------


def test_the_report_marks_what_nobody_has_checked():
    descriptions = {
        "honda/a": Description("honda/a", "x", "", "A pump <with> a hose.", True),
        "honda/b": Description("honda/b", "x", "Hood Open", ""),
    }
    figures = [figure("a"), figure("b", name="Appears when"), figure("c")]

    report = description_report(figures, descriptions, lambda _: screen(), "2022-honda-cr-v")

    assert report.count('<article class="draft">') == 2
    assert "A pump &lt;with&gt; a hose." in report
    assert "<b>Words:</b> “Hood Open”" in report
    assert report.count("data:image/webp;base64,") == 3
