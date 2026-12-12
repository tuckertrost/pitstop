"""Translates symbol fonts, which draw icons with ordinary letters, into readable text.

Honda's manuals draw a boxed gear letter, an ignition position or a battery terminal with
special fonts. Read as plain text, ignition "ON (II)" comes out as "ON (w" and the fourth
step as "d". Some of these symbols carry meaning a driver depends on ("Shift to P",
"the battery's + terminal"), so every known symbol is translated and none is guessed at:
a symbol that isn't in `GLYPHS` is reported by the cleaning report, to be looked up on the
page and added here.

Each entry was checked against how the 2022 CR-V manual draws it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from pitstop.ingest.pages import Span

NOTE_MARK = "»"  # starts the title of a sidebar note, which names the topic it's about

GLYPHS: dict[str, dict[str, str]] = {
    "Circles": {chr(ord("a") + i): f"{i + 1}." for i in range(20)},  # circled step numbers
    "HONDACommon": {
        "1": NOTE_MARK,
        "2": "See",  # an arrow before a cross-reference: "See Adjusting the Seats P. 203"
        "3": "▲",
        "4": "▼",
        "u": "▶",
        "+": "+",  # battery terminals
        "-": "-",
    },
    "HONDAHazard": {"3": "⚠"},
    "TextItems": {
        "(": "",  # draws the box around the next character
        "q": "I",  # ignition positions: 0 LOCK, I ACCESSORY, II ON, III START
        "w": "II",
        "e": "III",
        **{char: char for char in "012+-PRNDSL"},  # memory buttons, +/- and gears
    },
    "Wingdings": {"": "→"},
}


def translate(spans: Sequence[Span], unknown: Counter[tuple[str, str]]) -> tuple[Span, ...]:
    """Replace symbol glyphs with text. Symbols with no translation are counted in `unknown`."""
    out: list[Span] = []
    after_symbol = False
    for span in spans:
        table = GLYPHS.get(span.font)
        if table is None:
            text = _drop_private_use(span, unknown)
            # "5." + "Automatic" needs a space; "P" + "." must not get one.
            if after_symbol and text[:1].isalnum():
                text = " " + text
            after_symbol = after_symbol and not text
        else:
            parts = []
            for char in span.text:
                if char in table:
                    parts.append(table[char])
                elif char.isspace():
                    parts.append(char)
                else:
                    unknown[(span.font, char)] += 1
                    parts.append("" if _is_private_use(char) else char)
            text = "".join(parts)
            before = out[-1].text[-1:] if out else ""
            if text[:1].isalnum() and (before.isalnum() or after_symbol and before in ".»"):
                text = " " + text
            after_symbol = after_symbol or bool(text.strip())
        if text:
            out.append(replace(span, text=text) if text != span.text else span)
    if out:
        out[0] = replace(out[0], text=out[0].text.lstrip())
    return tuple(out)


def _drop_private_use(span: Span, unknown: Counter[tuple[str, str]]) -> str:
    """Remove characters that only mean something inside their own font."""
    if not any(map(_is_private_use, span.text)):
        return span.text
    for char in filter(_is_private_use, span.text):
        unknown[(span.font, char)] += 1
    return "".join(char for char in span.text if not _is_private_use(char))


def _is_private_use(char: str) -> bool:
    return "" <= char <= ""
