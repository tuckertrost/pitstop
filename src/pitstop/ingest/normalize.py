"""The cleaning rules shared by every loader: loaded pages in, clean pages out.

In order, cleaning:

1. drops the pages listed by hand in the vehicle's `skip_pages`;
2. drops contents and index pages, found by their bookmarks and by pages whose lines mostly
   point to other pages (index entries with dot leaders, "Child Safety P. 66");
3. takes out running headers, footers, page numbers and side tabs: margin text that repeats
   on many pages, or margin text standing apart from the page's text in a style, or behind a
   symbol, that does (a breadcrumb header changes its words but not its size);
4. translates symbol fonts, whose icons read as stray letters (see `glyphs.py`), also in the
   names of figures;
5. drops pages left blank, or saying they are intentionally blank;
6. drops pages that look like another language;
7. reads two-column pages column by column, and rejoins lines split at a hyphen.

WARNING, CAUTION and NOTICE boxes are ordinary text blocks, so they stay in place with
the section they belong to.

Everything dropped is recorded in a `CleaningResult`, which `cleaning_report` turns into
the Markdown report to read when adding a vehicle.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from pitstop.ingest.glyphs import GLYPHS, translate
from pitstop.ingest.layout import (
    contents_and_index,
    is_pointer_page,
    looks_non_english,
    margin_of,
)
from pitstop.ingest.pages import Line, Manual, Page, TextBlock

# Margin text is running text when its words repeat on this share of pages (and at least
# MIN_REPEATS pages), or its style does on STYLE_SHARE of pages.
MIN_REPEATS = 3
TEXT_SHARE = 0.05
STYLE_SHARE = 0.20
# Margin text this much bigger than body text is a title, not a running header.
TITLE_SIZE = 1.3

# A font looks like a symbol font when every span in it is at most this long, and at least
# ICON_ALNUM_SHARE of its spans are letters or digits (icons drawn with letter glyphs).
# Such a font is reported if glyphs.py can't translate it. Its text is never dropped.
ICON_MAX_CHARS = 2
ICON_MIN_SPANS = 5
ICON_ALNUM_SHARE = 0.3

BLANK_NOTICE = re.compile(r"^\s*this page (is )?intentionally left blank\.?\s*$", re.IGNORECASE)
SOFT_HYPHEN = "­"

# A column gutter is looked for in this middle share of the page width.
GUTTER_FROM, GUTTER_TO = 0.3, 0.75
GUTTER_STEP = 2.0  # points
MIN_GUTTER = 4.0  # points


@dataclass(frozen=True)
class SkippedPage:
    position: int
    printed_page: str | None
    reason: str


@dataclass(frozen=True)
class MarginText:
    margin: str
    text: str  # digits shown as '#'
    pages: int


@dataclass(frozen=True)
class CleaningResult:
    pages: tuple[Page, ...]  # the kept pages, cleaned, in reading order
    skipped: tuple[SkippedPage, ...]
    margin_text: tuple[MarginText, ...]  # running text taken out, most frequent first
    symbol_fonts: tuple[str, ...]  # fonts translated into text
    unknown_symbols: tuple[tuple[str, str, int], ...]  # (font, symbols, count) left to look up
    two_column_pages: int
    rejoined: tuple[str, ...]  # words rejoined across a line break, e.g. "seat-backs"
    total_pages: int


def clean_manual(manual: Manual, skip_pages: Iterable[tuple[str, int]] = ()) -> CleaningResult:
    """Apply every cleaning rule to a loaded manual."""
    pages = manual.pages
    skipped: dict[int, str] = {}

    by_hand = set(skip_pages)
    for page in pages:
        if (page.source_file, page.source_index + 1) in by_hand:
            skipped[page.position] = "listed in skip_pages"

    for title, first, last in contents_and_index(manual.bookmarks, _last_position(pages)):
        for position in range(first, last + 1):
            skipped.setdefault(position, f"'{title}' section (bookmark)")
    for page in pages:
        if is_pointer_page(page):
            skipped.setdefault(page.position, "mostly references to other pages")

    running = _running_margin_text(pages)
    unknown: Counter[tuple[str, str]] = Counter()

    kept: list[Page] = []
    rejoined: list[str] = []
    two_column = 0
    for page in pages:
        if page.position in skipped:
            continue
        page = _remove_margin_text(page, running)
        page = _translate_symbols(page, unknown)
        text = page.text.strip()
        if not text:
            skipped[page.position] = "blank"
        elif BLANK_NOTICE.match(" ".join(text.split())):
            skipped[page.position] = "intentionally left blank"
        elif looks_non_english(text):
            skipped[page.position] = "not English"
        else:
            page, split = _column_order(page)
            two_column += split
            page = _rejoin_hyphens(page, rejoined)
            kept.append(page)

    by_position = {page.position: page for page in pages}
    return CleaningResult(
        pages=tuple(kept),
        skipped=tuple(
            SkippedPage(position, by_position[position].printed_page, reason)
            for position, reason in sorted(skipped.items())
            if position in by_position
        ),
        margin_text=_margin_summary(pages, running),
        symbol_fonts=tuple(sorted(_fonts(pages) & GLYPHS.keys())),
        unknown_symbols=_unknown_symbols(pages, unknown),
        two_column_pages=two_column,
        rejoined=tuple(rejoined),
        total_pages=len(pages),
    )


# --- running headers and footers ----------------------------------------------------------


@dataclass(frozen=True)
class _Running:
    texts: frozenset[tuple[str, str]]  # (margin, text with digits as '#')
    styles: frozenset[tuple[str, float, bool]]  # (margin, size, bold)
    leads: frozenset[tuple[str, str, str]]  # (margin, font, symbol) that starts a line
    title_size: float  # margin lines at least this big are titles, never running text


def _running_margin_text(pages: Sequence[Page]) -> _Running:
    texts: dict[tuple[str, str], set[int]] = defaultdict(set)
    styles: dict[tuple[str, float, bool], set[int]] = defaultdict(set)
    leads: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for page, margin, line in _margin_lines(pages):
        texts[(margin, _pattern(line))].add(page.position)
        styles[_style(margin, line)].add(page.position)
        leads[_lead(margin, line)].add(page.position)
    count = len(pages)
    min_text = max(MIN_REPEATS, TEXT_SHARE * count)
    min_style = max(MIN_REPEATS, STYLE_SHARE * count)
    return _Running(
        texts=frozenset(key for key, found in texts.items() if len(found) >= min_text),
        styles=frozenset(key for key, found in styles.items() if len(found) >= min_style),
        leads=frozenset(
            key
            for key, found in leads.items()
            if len(found) >= min_style and key[1] in GLYPHS and key[2]
        ),
        title_size=_body_size(pages) * TITLE_SIZE,
    )


def _running_lines(page: Page, running: _Running) -> list[tuple[str, Line]]:
    """The page's running lines, each with its margin."""
    margins = [(line, margin_of(line, page)) for block in page.text_blocks for line in block.lines]
    found = []
    for line, margin in margins:
        if margin is None or _line_size(line) >= running.title_size:
            continue
        alike = _style(margin, line) in running.styles or _lead(margin, line) in running.leads
        if (margin, _pattern(line)) in running.texts or (
            alike and not _part_of_the_text(line, margin, margins)
        ):
            found.append((margin, line))
    return found


def _part_of_the_text(line: Line, margin: str, margins: Sequence[tuple[Line, str | None]]) -> bool:
    """True when a line in the top or bottom margin runs on into the page's text.

    On a full page the text itself reaches into the margins.
    """
    if margin not in ("top", "bottom"):
        return False
    reached = [line]
    for current in reached:
        x0, y0, x1, y1 = current.bbox
        for other, where in margins:
            ox0, oy0, ox1, oy1 = other.bbox
            if other.vertical or other in reached or ox0 >= x1 or ox1 <= x0:
                continue
            if max(oy0 - y1, y0 - oy1) < (y1 - y0) * 0.75:
                if where is None:
                    return True
                reached.append(other)
    return False


def _remove_margin_text(page: Page, running: _Running) -> Page:
    removed = [line for _, line in _running_lines(page, running)]
    blocks = []
    for block in page.text_blocks:
        lines = [line for line in block.lines if line not in removed]
        if lines:
            blocks.append(_with_lines(block, lines) if len(lines) < len(block.lines) else block)
    return replace(page, text_blocks=tuple(blocks), margin_lines=page.margin_lines + tuple(removed))


def _margin_summary(pages: Sequence[Page], running: _Running) -> tuple[MarginText, ...]:
    found: dict[tuple[str, str], set[int]] = defaultdict(set)
    for page in pages:
        for margin, line in _running_lines(page, running):
            if line.text.strip():
                found[(margin, _pattern(line))].add(page.position)
    return tuple(
        sorted(
            (MarginText(margin, text, len(where)) for (margin, text), where in found.items()),
            key=lambda m: (-m.pages, m.margin, m.text),
        )
    )


def _margin_lines(pages: Sequence[Page]) -> Iterable[tuple[Page, str, Line]]:
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                margin = margin_of(line, page)
                if margin is not None and line.text.strip():
                    yield page, margin, line


def _pattern(line: Line) -> str:
    return re.sub(r"\d+", "#", " ".join(line.text.split()))


def _style(margin: str, line: Line) -> tuple[str, float, bool]:
    span = max(line.spans, key=lambda s: len(s.text.strip()))
    return (margin, span.size, span.bold)


def _lead(margin: str, line: Line) -> tuple[str, str, str]:
    return (margin, line.spans[0].font, line.spans[0].text.strip())


def _line_size(line: Line) -> float:
    return max((span.size for span in line.spans if span.text.strip()), default=0.0)


def _body_size(pages: Sequence[Page]) -> float:
    sizes: Counter[float] = Counter()
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                for span in line.spans:
                    sizes[span.size] += len(span.text.strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


# --- symbol fonts -------------------------------------------------------------------------


def find_icon_fonts(pages: Sequence[Page]) -> tuple[str, ...]:
    """Fonts that seem to draw icons with letter or digit glyphs, such as Honda's arrows."""
    spans: Counter[str] = Counter()
    letters: Counter[str] = Counter()
    too_long: set[str] = set()
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                for span in line.spans:
                    text = span.text.strip()
                    if not text:
                        continue
                    spans[span.font] += 1
                    if len(text) > ICON_MAX_CHARS:
                        too_long.add(span.font)
                    if any(char.isascii() and char.isalnum() for char in text):
                        letters[span.font] += 1
    return tuple(
        sorted(
            font
            for font, count in spans.items()
            if font not in too_long
            and count >= ICON_MIN_SPANS
            and letters[font] >= ICON_ALNUM_SHARE * count
        )
    )


def _fonts(pages: Sequence[Page]) -> set[str]:
    return {
        span.font
        for page in pages
        for block in page.text_blocks
        for line in block.lines
        for span in line.spans
    }


def _unknown_symbols(
    pages: Sequence[Page], unknown: Counter[tuple[str, str]]
) -> tuple[tuple[str, str, int], ...]:
    """Symbols nothing translates: single glyphs, then whole fonts that look like icons."""
    found = [(font, char, count) for (font, char), count in unknown.items()]
    for font in find_icon_fonts(pages):
        if font not in GLYPHS:
            chars: Counter[str] = Counter()
            for page in pages:
                for block in page.text_blocks:
                    for line in block.lines:
                        chars.update(s.text.strip() for s in line.spans if s.font == font)
            chars.pop("", None)
            found.append((font, " ".join(sorted(chars)), chars.total()))
    return tuple(sorted(found))


def _translate_symbols(page: Page, unknown: Counter[tuple[str, str]]) -> Page:
    blocks = []
    for block in page.text_blocks:
        lines = []
        for line in block.lines:
            spans = translate(line.spans, unknown)
            if "".join(span.text for span in spans).strip():
                lines.append(replace(line, spans=spans))
        if lines:
            blocks.append(_with_lines(block, lines))
    figures = []
    for figure in page.figures:
        # These lines are in the text above too, so their unknown symbols are counted already.
        names = [replace(n, spans=translate(n.spans, Counter())) for n in figure.name_lines]
        figures.append(replace(figure, name_lines=tuple(names)))
    return replace(page, text_blocks=tuple(blocks), figures=tuple(figures))


def _with_lines(block: TextBlock, lines: Sequence[Line]) -> TextBlock:
    """The block with only these lines, its outline shrunk to fit them."""
    return TextBlock(
        lines=tuple(lines),
        bbox=(
            min(line.bbox[0] for line in lines),
            min(line.bbox[1] for line in lines),
            max(line.bbox[2] for line in lines),
            max(line.bbox[3] for line in lines),
        ),
    )


# --- reading order ------------------------------------------------------------------------


def _column_order(page: Page) -> tuple[Page, bool]:
    """Put a two-column page's left column before its right one.

    Within a column the PDF's own order is kept: it follows the text as it flows around
    figures, while sorting by height would put figure labels in the middle of sentences.
    """
    gutter = find_gutter(page)
    if gutter is None:
        return page, False
    left = [b for b in page.text_blocks if b.bbox[2] <= gutter]
    right = [b for b in page.text_blocks if b.bbox[2] > gutter]
    return replace(page, text_blocks=tuple(left + right)), True


def find_gutter(page: Page) -> float | None:
    """The x position of the gap between two columns, or None for a one-column page.

    A gutter is a vertical strip in the middle of the page that no text block crosses,
    with text on both sides. The widest such strip wins.
    """
    blocks = [b for b in page.text_blocks if not b.vertical]
    if len(blocks) < 2:
        return None
    best: tuple[float, float] | None = None  # (width, middle)
    start = None
    x = page.width * GUTTER_FROM
    while x <= page.width * GUTTER_TO + GUTTER_STEP:
        crossed = x > page.width * GUTTER_TO or any(b.bbox[0] < x < b.bbox[2] for b in blocks)
        if not crossed and start is None:
            start = x
        elif crossed and start is not None:
            width, middle = x - GUTTER_STEP - start, (start + x - GUTTER_STEP) / 2
            has_left = any(b.bbox[2] <= middle for b in blocks)
            has_right = any(b.bbox[0] >= middle for b in blocks)
            if width >= MIN_GUTTER and has_left and has_right and (not best or width > best[0]):
                best = (width, middle)
            start = None
        x += GUTTER_STEP
    return best[1] if best else None


# --- hyphenation --------------------------------------------------------------------------


def _rejoin_hyphens(page: Page, rejoined: list[str]) -> Page:
    blocks = tuple(_rejoin_block(block, rejoined) for block in page.text_blocks)
    return replace(page, text_blocks=blocks)


def _rejoin_block(block: TextBlock, rejoined: list[str]) -> TextBlock:
    """Rejoin words split across lines, so "seat-" + "backs" reads "seat-backs".

    A soft hyphen marks a word broken only to fit the line, so it's removed ("pres" +
    "sure" = "pressure"). A visible hyphen is kept, because this manual breaks lines only
    at real hyphens ("moderate-to-" + "severe").
    """
    lines = list(block.lines)
    changed = False
    for index in range(len(lines) - 1):
        current, following = lines[index], lines[index + 1]
        end = current.text.rstrip()
        match = re.match(r"\s*([a-z]\S*)\s?", following.text)
        if not match or not current.spans:
            continue
        if end.endswith(SOFT_HYPHEN):
            joiner = ""
        elif re.search(r"[A-Za-z]-$", end):
            joiner = "-"
        else:
            continue
        last = current.spans[-1]
        if not last.text.rstrip().endswith(end[-1]):
            continue  # the hyphen isn't in the last span; leave the line as it is
        head = end[:-1]
        word = match.group(1)
        before = head.split()[-1] if head.split() else ""
        rejoined.append(f"{before}{joiner}{word}".rstrip(".,;:)"))
        prefix = current.text[: len(current.text) - len(last.text)]
        new_last = replace(last, text=head[len(prefix) :] + joiner + word)
        lines[index] = replace(current, spans=current.spans[:-1] + (new_last,))
        lines[index + 1] = _drop_prefix(following, match.end())
        changed = True
    lines = [line for line in lines if line.text.strip()]
    if changed:
        block = _with_lines(block, lines)
    return _strip_soft_hyphens(block)


def _drop_prefix(line: Line, count: int) -> Line:
    """Remove the first `count` characters of a line's text, across its spans."""
    spans = []
    for span in line.spans:
        if count >= len(span.text):
            count -= len(span.text)
            continue
        spans.append(replace(span, text=span.text[count:]) if count else span)
        count = 0
    return replace(line, spans=tuple(spans))


def _strip_soft_hyphens(block: TextBlock) -> TextBlock:
    if SOFT_HYPHEN not in block.text:
        return block
    lines = tuple(
        replace(
            line,
            spans=tuple(replace(s, text=s.text.replace(SOFT_HYPHEN, "")) for s in line.spans),
        )
        for line in block.lines
    )
    return replace(block, lines=lines)


def _last_position(pages: Sequence[Page]) -> int:
    return pages[-1].position if pages else 0
