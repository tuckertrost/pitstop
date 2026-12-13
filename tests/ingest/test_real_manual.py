"""Checks against the real 2022 CR-V manual, when it has been downloaded.

The manual is copyrighted and never in Git, so these are integration tests: run them with
`uv run pytest -m integration` after downloading it (see vehicles.yaml for the URL).
"""

import re
from collections import defaultdict

import pytest

from pitstop.config import PROJECT_ROOT
from pitstop.ingest.chunking import MAX_TOKENS, bge_token_counter, chunk_sections
from pitstop.ingest.inspect import PrintedRun, inspect_pdf
from pitstop.ingest.loaders import load_manual
from pitstop.ingest.normalize import clean_manual
from pitstop.ingest.pieces import key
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


@pytest.fixture(scope="module")
def chunks(crv):
    manual, result = crv
    return chunk_sections(build_sections(result.pages, manual.bookmarks), bge_token_counter())


@pytest.fixture
def on_page(chunks):
    """The chunks starting on a printed page, or the one of them holding some text."""

    def find(printed: int, text: str = ""):
        found = [c for c in chunks if c.printed_start == str(printed) and text in c.text]
        if not text:
            return found
        assert len(found) == 1, [c.text for c in found]
        return found[0]

    return find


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
            paths[passage.position].append([key(title) for title in section.path])

    checked, wrong = 0, []
    for page in result.pages:
        for line in page.margin_lines:
            if not any(span.font == "HONDACommon" for span in line.spans):
                continue
            text = "".join("|" if s.font == "HONDACommon" else s.text for s in line.spans)
            crumbs = [key(part) for part in text.split("|") if part.strip()]
            checked += 1
            if not any(_starts_with(path[1:], crumbs) for path in paths[page.position]):
                wrong.append((page.position, text))

    assert checked == 543
    assert wrong == []


def test_crv_chunks(crv, chunks):
    _, result = crv

    assert max(chunk.token_count for chunk in chunks) <= MAX_TOKENS
    # The manual has a chapter for each of two audio systems, with the same headings (p. 246
    # and p. 267). Mixing them would give chunks that span both.
    assert max(chunk.position_end - chunk.position_start for chunk in chunks) < 6
    # Every word on a kept page is in a chunk from that page, or in its heading path. Marks
    # such as "*1" may be written out instead. The cover's words are in later headings.
    words_near = defaultdict(set)
    for chunk in chunks:
        words = {*_words(chunk.text), *_words(" ".join(chunk.heading_path))}
        for position in range(chunk.position_start, chunk.position_end + 1):
            words_near[position] |= words
    lost = {
        (page.printed_page, word)
        for page in result.pages
        if page.printed_page
        for word in _words(re.sub(r"\*\d+", "", page.text))
        if word not in words_near[page.position]
    }
    assert lost == set()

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


def test_crv_labels_sit_with_the_text_they_are_about(on_page):
    """The wrong tire chains can cause a crash, so each must be listed with its tires."""
    chains = on_page(602, "TC2111MM").text.splitlines()
    start = chains.index("Models with 235/65R17 tires")
    assert chains[start : start + 5] == [
        "Models with 235/65R17 tires",
        "Models with 235/55R19 tires",
        "Cable-type: SCC RADIAL CHAIN TC2111MM",
        "Models with 235/60R18 tires",
        "Cable-type: SCC RADIAL CHAIN TC2212MM",
    ]

    steps = on_page(630, "1. Set the parking brake.").text.splitlines()
    assert steps[:6] == [
        "1. Set the parking brake.",
        "Models without keyless access system",
        "2. Remove the key from the ignition switch.",
        "Models with keyless access system",
        "2. Remove the built-in key from the keyless remote.",
        "All models",
    ]
    assert "Models without keyless access system\nMessage |" in on_page(113, "Remove the key").text


def test_crv_maintenance_codes_are_kept_apart_by_country(on_page):
    us, canada = on_page(570, "5 | ●Replace engine coolant"), on_page(571, "9 | ●Service")

    assert us.text.startswith("U.S. models\nCODE | Maintenance Sub Items\n1 | ●Rotate tires\n")
    assert canada.text.startswith("Canadian models\nCODE | Maintenance Sub Items\n")
    assert "every 15,000 miles (24,000 km)" in us.text  # the footnotes of each
    assert "every 24,000 km (15,000 miles)" in canada.text
    assert us.position_end < canada.position_start


def test_crv_fuse_tables_say_which_box(on_page):
    a, b = on_page(641, "2 | Key Lock | 5 A"), on_page(642, "A | VST ACC1 | 5 A")

    assert a.heading_path[-2:] == ("Fuse Box A", "Circuit protected and fuse rating")
    assert b.heading_path[-2:] == ("Fuse Box B", "Circuit protected and fuse rating")
    assert "*1: Models with keyless access system" in a.text
    assert "*: Not available on all models" in a.text


def test_crv_specifications_keep_their_footnotes(on_page):
    fluid = on_page(649, "Honda HCF-2")

    assert fluid.heading_path[-1] == "Continuously Variable Transmission Fluid"
    assert "3.9 US qt (3.7 L)*1 4.5 US qt (4.3 L)*2" in fluid.text
    assert fluid.text.endswith("*1: 2WD models\n*2: AWD models")
    assert on_page(649, "235/65R17 104H").text.endswith("*3: Models with 19 inch wheel")


def test_crv_text_is_under_the_right_heading(on_page):
    commands = on_page(294, "Radio SXM preset <1-12>")
    assert commands.heading_path[-2:] == (
        "Audio Commands (Models with navigation system)",
        "Radio SXM Commands (not available on all models)",
    )
    titles = {chunk.heading_path[-1] for chunk in on_page(294)}
    assert "Bluetooth® audio Commands" in titles


def test_crv_warning_messages_are_tables(chunks):
    """PyMuPDF's own table finder misses most of these pages."""
    tables = {c.printed_start for c in chunks if c.kind == "table"}
    assert {str(n) for n in (*range(102, 118), 179, 193, 374, 384, 543, 569, 624)} <= tables


def test_crv_answers_follow_their_questions(chunks):
    [chunk] = [c for c in chunks if "Why does a beeper sound when I walk away" in c.text]
    lines = chunk.text.splitlines()

    for question, answer in (
        ("Why does a beeper sound when I walk away", "The beeper sounds if you move outside"),
        ("Why does the beeper sound when I start", "The beeper sounds when the driver and/or"),
    ):
        [at] = [i for i, line in enumerate(lines) if line.startswith(question)]
        assert lines[at + 1].startswith(answer)


def _starts_with(titles: list[str], crumbs: list[str]) -> bool:
    """A title can go on after the breadcrumb's words: "Moonroof (not available …)"."""
    return len(titles) >= len(crumbs) and all(map(str.startswith, titles, crumbs))


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text)


def test_crv_manual_figures(crv):
    """Every warning light in the indicator tables has its symbol, with the right name."""
    _, result = crv
    figures = {page.printed_page: page.figures for page in result.pages}
    lights = {
        number: [f.name for f in figures[str(number)] if f.kind == "symbol"]
        for number in range(84, 103)
    }

    # 42 rows. Automatic brake hold has one symbol for the U.S. and one for Canada.
    assert sum(len(names) for names in lights.values()) == 43
    assert all("Indicator" in name for names in lights.values() for name in names)
    assert lights[91] == [
        "Electric Power Steering (EPS) System Indicator",
        "Low Tire Pressure/TPMS Indicator",
    ]
    # Three framed drawings down the left of "Opening the Hood".
    assert [round(f.bbox[0]) for f in figures["574"]] == [37, 37, 37]
    assert figures["641"] == ()  # fuse tables only
