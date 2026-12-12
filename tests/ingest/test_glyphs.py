from collections import Counter

import pytest

from pitstop.ingest.glyphs import translate
from pitstop.ingest.pages import Span


def spans(*parts) -> list[Span]:
    """Spans from strings (body text) and (font, text) pairs."""
    return [
        Span(part, "Body", 9.0, False)
        if isinstance(part, str)
        else Span(part[1], part[0], 9.0, False)
        for part in parts
    ]


def text_of(*parts) -> tuple[str, Counter]:
    unknown: Counter = Counter()
    return "".join(s.text for s in translate(spans(*parts), unknown)), unknown


@pytest.mark.parametrize(
    "parts, expected",
    [
        (("Shift to ", ("TextItems", "(P"), "."), "Shift to P."),
        (("turn it to ON ", ("TextItems", "(w"), ", then"), "turn it to ON II, then"),
        (("LOCK ", ("TextItems", "(0"), " to ", ("TextItems", "(q")), "LOCK 0 to I"),
        ((("Circles", "d"), "Select SET"), "4. Select SET"),
        ((("HONDACommon", "2"), "Tire Pressure P. 595"), "See Tire Pressure P. 595"),
        ((("HONDACommon", "1"), "Seat Belts"), "» Seat Belts"),
        (("the battery ", ("HONDACommon", "-"), " terminal"), "the battery - terminal"),
    ],
)
def test_symbols_become_readable_text(parts, expected):
    text, unknown = text_of(*parts)

    assert text == expected
    assert not unknown


def test_an_unknown_glyph_in_a_known_font_is_kept_and_counted():
    text, unknown = text_of("Press ", ("TextItems", "Z"))

    assert text == "Press Z"
    assert unknown == {("TextItems", "Z"): 1}


def test_private_use_characters_are_dropped_and_counted():
    text, unknown = text_of("Press  now")

    assert text == "Press  now"
    assert unknown == {("Body", ""): 1}


def test_ordinary_text_is_untouched():
    line = spans("Check the ", "tires", " monthly.")

    assert list(translate(line, Counter())) == line
