"""Checks against the real 2022 CR-V manual, when it has been downloaded.

The manual is copyrighted and never in Git, so these are integration tests: run them with
`uv run pytest -m integration` after downloading it (see vehicles.yaml for the URL).
"""

import re
from collections import Counter, defaultdict

import pytest

from pitstop.config import PROJECT_ROOT
from pitstop.ingest.chunking import MAX_TOKENS, bge_token_counter, chunk_sections
from pitstop.ingest.inspect import PrintedRun, inspect_pdf
from pitstop.ingest.loaders import load_manual
from pitstop.ingest.normalize import clean_manual
from pitstop.ingest.structure import build_sections
from pitstop.vehicles import load_vehicles

MANUAL = PROJECT_ROOT / "data/manuals/honda-2022-cr-v/owners-manual.pdf"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not MANUAL.exists(), reason="CR-V manual not downloaded"),
]


@pytest.fixture(scope="module")
def crv():
    """The loaded manual and its cleaned pages. Loading takes about 40 seconds."""
    [vehicle] = [v for v in load_vehicles(PROJECT_ROOT / "vehicles.yaml") if v.year == 2022]
    manual = load_manual(vehicle.manual, PROJECT_ROOT / "data/manuals")
    return manual, clean_manual(manual, vehicle.manual.skip_pages)


def test_crv_manual_layout():
    report = inspect_pdf(MANUAL)

    assert report.page_count == 672
    assert report.pages_without_text == ()
    assert report.printed_runs == (PrintedRun(8, 671, -2),)
    assert report.non_english_pages == ()
    assert ("Index", 663, 672) in report.skip_sections
    assert ("Contents", 6, 7) in report.skip_sections


def test_crv_manual_cleaning(crv):
    _, result = crv
    kept = {page.position: page for page in result.pages}

    assert not set(range(663, 673)) & kept.keys()  # the index
    assert not {6, 7} & kept.keys()  # contents
    assert "TextItems" in result.symbol_fonts
    assert result.unknown_symbols == ()
    assert "Shift to P and depress the brake pedal" in kept[27].text  # the P is a symbol
    assert "battery positive + terminal" in kept[629].text
    tires = kept[597].text  # printed page 595
    assert tires.startswith("Tire and Loading Information Label")
    assert "P235/60 R18 102T" in tires
    assert "uu" not in tires and "Continued" not in tires


def test_crv_heading_paths_match_the_printed_breadcrumbs(crv):
    """Honda prints "section > topic" above each page: an answer key for our headings."""
    manual, result = crv
    paths = defaultdict(list)
    for section in build_sections(result.pages, manual.bookmarks):
        for passage in section.all_passages:
            paths[passage.position].append([_key(title) for title in section.path])

    checked, wrong = 0, []
    for page in result.pages:
        for line in page.margin_lines:
            if not any(span.font == "HONDACommon" for span in line.spans):
                continue
            text = "".join("|" if s.font == "HONDACommon" else s.text for s in line.spans)
            crumbs = [_key(part) for part in text.split("|") if part.strip()]
            checked += 1
            if not any(path[1 : 1 + len(crumbs)] == crumbs for path in paths[page.position]):
                wrong.append((page.position, text))

    assert checked == 540
    assert wrong == []


def test_crv_chunks(crv):
    manual, result = crv
    chunks = chunk_sections(build_sections(result.pages, manual.bookmarks), bge_token_counter())

    assert max(chunk.token_count for chunk in chunks) <= MAX_TOKENS
    # The manual has a chapter for each of two audio systems, with the same headings (p. 246
    # and p. 267). Mixing them would give chunks that span both.
    assert max(chunk.position_end - chunk.position_start for chunk in chunks) < 6
    # Every word on the kept pages is in a chunk or a heading path.
    words = Counter(w for page in result.pages for w in _words(page.text))
    found = Counter(w for chunk in chunks for w in _words(chunk.text))
    titles = {w for chunk in chunks for w in _words(" ".join(chunk.heading_path))}
    assert (words - found).keys() <= titles

    fuses = [c for c in chunks if "Circuit Protected | Amps" in c.text and c.printed_start == "640"]
    assert any("24 | Horn | 10 A" in c.text.splitlines() for c in fuses)
    [capacity] = [c for c in chunks if "Fuel Tank Capacity | 14 US gal (53 L)" in c.text]
    assert capacity.heading_path == ("Information", "Specifications", "Fuel")
    assert capacity.kind == "table"

    [oil] = [c for c in chunks if c.printed_start == "633" and "oil pressure is low" in c.text]
    assert oil.heading_path[-2:] == (
        "If the Low Oil Pressure Indicator Comes On",
        "Reasons for the indicator to come on",
    )
    audio = {c.heading_path[1] for c in chunks if c.heading_path[1:2] and c.position_start < 340}
    assert {
        "Audio System Basic Operation (Models with color audio system)",
        "Audio System Basic Operation (Models with Display Audio)",
    } <= audio


def _key(title: str) -> str:
    title = re.sub(r" \((Models with|Models without|U\.S\.|Canadian)[^()]*\)$", "", title)
    return re.sub(r"\W+", "", title).casefold()


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text)
