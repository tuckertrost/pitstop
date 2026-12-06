"""`pitstop-ingest inspect`: a short report on a manual PDF before it's added.

The report answers the questions that decide how to ingest a manual: does it have a text
layer (a scanned manual would need OCR), bookmarks, printed page numbers, other languages,
running headers and footers, and contents or index pages that search should skip. It also
lists font sizes, which show how headings can be told from body text.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pitstop.ingest.layout import is_pointer_page, looks_non_english, margin_of
from pitstop.ingest.loaders.pdf_single import read_bookmarks, read_pdf
from pitstop.ingest.pages import Page

SKIP_TITLE = re.compile(r"^\s*(table of )?contents\s*$|^\s*index\s*$", re.IGNORECASE)
MIN_REPEATS = 3  # margin text on fewer pages than this isn't a running header or footer
SHOWN_REPEATS = 15
SHOWN_SIZES = 8


@dataclass(frozen=True)
class Bookmark:
    level: int  # 1 for a chapter, 2 for a section inside it, ...
    title: str
    position: int  # the page it opens, counted from 1


@dataclass(frozen=True)
class PrintedRun:
    """Consecutive pages whose printed number is their position plus `offset`."""

    first: int
    last: int
    offset: int


@dataclass(frozen=True)
class MarginRepeat:
    margin: str  # top, bottom, left or right
    text: str  # with digits shown as '#', so "Page 12" and "Page 13" count as one
    pages: int


@dataclass(frozen=True)
class MarginStyle:
    """Margin lines of one size and weight, whatever they say (e.g. a changing breadcrumb)."""

    margin: str
    size: float
    bold: bool
    pages: int
    example: str


@dataclass(frozen=True)
class FontSize:
    size: float
    share: float  # of all characters
    bold_share: float  # of this size's characters


@dataclass(frozen=True)
class InspectReport:
    path: Path
    page_count: int
    page_sizes: dict[tuple[float, float], int]
    pages_without_text: tuple[int, ...]
    pages_with_images: int
    bookmarks: tuple[Bookmark, ...]
    printed_runs: tuple[PrintedRun, ...]
    pages_without_printed: tuple[int, ...]
    non_english_pages: tuple[int, ...]
    font_sizes: tuple[FontSize, ...]
    margin_repeats: tuple[MarginRepeat, ...]
    margin_styles: tuple[MarginStyle, ...]
    skip_sections: tuple[tuple[str, int, int], ...]  # contents and index by bookmark
    pointer_pages: tuple[int, ...]  # pages that are mostly references to other pages


def inspect_pdf(path: Path) -> InspectReport:
    """Read a manual PDF and measure it. Raises ManualLoadError if it can't be read."""
    pages = read_pdf(path, source_file=path.name)
    bookmarks = tuple(
        Bookmark(level, title, position) for level, title, position in read_bookmarks(path)
    )
    return build_report(path, pages, bookmarks)


def build_report(path: Path, pages: Sequence[Page], bookmarks: Sequence[Bookmark]) -> InspectReport:
    """Measure already-loaded pages (split out so tests can skip the PDF)."""
    repeats, styles = _margin_text(pages)
    return InspectReport(
        path=path,
        page_count=len(pages),
        page_sizes=dict(Counter((page.width, page.height) for page in pages)),
        pages_without_text=tuple(p.position for p in pages if not p.text.strip()),
        pages_with_images=sum(1 for page in pages if page.image_blocks),
        bookmarks=tuple(bookmarks),
        printed_runs=_printed_runs(pages),
        pages_without_printed=tuple(p.position for p in pages if p.printed_page is None),
        non_english_pages=tuple(p.position for p in pages if looks_non_english(p.text)),
        font_sizes=_font_sizes(pages),
        margin_repeats=repeats,
        margin_styles=styles,
        skip_sections=_skip_sections(bookmarks, len(pages)),
        pointer_pages=tuple(p.position for p in pages if is_pointer_page(p)),
    )


def _printed_runs(pages: Sequence[Page]) -> tuple[PrintedRun, ...]:
    runs: list[PrintedRun] = []
    for page in pages:
        if page.printed_page is None:
            continue
        offset = int(page.printed_page) - page.position
        last = runs[-1] if runs else None
        if last and last.offset == offset and last.last < page.position:
            runs[-1] = PrintedRun(last.first, page.position, offset)
        else:
            runs.append(PrintedRun(page.position, page.position, offset))
    return tuple(runs)


def _font_sizes(pages: Sequence[Page]) -> tuple[FontSize, ...]:
    chars: Counter[float] = Counter()
    bold: Counter[float] = Counter()
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                for span in line.spans:
                    count = len(span.text.strip())
                    chars[span.size] += count
                    if span.bold:
                        bold[span.size] += count
    total = sum(chars.values()) or 1
    return tuple(
        FontSize(size, count / total, bold[size] / count if count else 0.0)
        for size, count in chars.most_common(SHOWN_SIZES)
    )


def _margin_text(
    pages: Sequence[Page],
) -> tuple[tuple[MarginRepeat, ...], tuple[MarginStyle, ...]]:
    by_text: dict[tuple[str, str], set[int]] = defaultdict(set)
    by_style: dict[tuple[str, float, bool], set[int]] = defaultdict(set)
    examples: dict[tuple[str, float, bool], str] = {}
    for page in pages:
        for block in page.text_blocks:
            for line in block.lines:
                margin = margin_of(line, page)
                text = " ".join(line.text.split())
                if margin is None or not text or not line.spans:
                    continue
                by_text[(margin, re.sub(r"\d+", "#", text))].add(page.position)
                span = max(line.spans, key=lambda s: len(s.text))
                style = (margin, span.size, span.bold)
                by_style[style].add(page.position)
                examples.setdefault(style, text)

    repeats = sorted(
        (MarginRepeat(margin, text, len(found)) for (margin, text), found in by_text.items()),
        key=lambda r: (-r.pages, r.margin, r.text),
    )
    styles = sorted(
        (
            MarginStyle(margin, size, bold, len(found), examples[(margin, size, bold)])
            for (margin, size, bold), found in by_style.items()
        ),
        key=lambda s: (-s.pages, s.margin, s.size),
    )
    return (
        tuple(r for r in repeats if r.pages >= MIN_REPEATS)[:SHOWN_REPEATS],
        tuple(s for s in styles if s.pages >= MIN_REPEATS),
    )


def _skip_sections(
    bookmarks: Sequence[Bookmark], page_count: int
) -> tuple[tuple[str, int, int], ...]:
    """Bookmarked contents and index sections, as (title, first page, last page)."""
    sections = []
    for index, mark in enumerate(bookmarks):
        if not SKIP_TITLE.match(mark.title):
            continue
        following = [b.position for b in bookmarks[index + 1 :] if b.level <= mark.level]
        last = (following[0] - 1) if following else page_count
        sections.append((mark.title.strip(), mark.position, max(mark.position, last)))
    return tuple(sections)


def format_report(report: InspectReport) -> str:
    """The report as plain text, for the terminal."""
    out = [f"Manual: {report.path}", ""]
    sizes = ", ".join(
        f"{w:g} x {h:g} pt ({count} pages)" for (w, h), count in report.page_sizes.items()
    )
    out.append(f"Pages: {report.page_count}  ({sizes})")

    no_text = report.pages_without_text
    if not no_text:
        out.append("Text layer: every page has text")
    elif len(no_text) == report.page_count:
        out.append("Text layer: NONE. This looks like a scanned manual and would need OCR.")
    else:
        out.append(f"Text layer: yes; {len(no_text)} pages have no text: {page_ranges(no_text)}")
    out.append(f"Images: {report.pages_with_images} pages have embedded images")
    out.append("")

    out.append(f"Bookmarks: {len(report.bookmarks) or 'none'}")
    for mark in report.bookmarks:
        out.append(f"  {'  ' * (mark.level - 1)}{mark.title}  (page {mark.position})")
    out.append("")

    out.append("Printed page numbers:")
    if not report.printed_runs:
        out.append("  none found")
    for run in report.printed_runs:
        sign = "+" if run.offset >= 0 else "-"
        out.append(f"  pages {run.first}-{run.last}: printed = PDF page {sign} {abs(run.offset)}")
    if report.printed_runs and report.pages_without_printed:
        out.append(f"  no printed number: {page_ranges(report.pages_without_printed)}")
    out.append("")

    if report.non_english_pages:
        out.append(
            f"Languages: pages that look non-English: {page_ranges(report.non_english_pages)}"
        )
    else:
        out.append("Languages: every page looks English")
    out.append("")

    out.append("Font sizes (share of characters, share bold):")
    for font in report.font_sizes:
        out.append(f"  {font.size:>5g} pt  {font.share:6.1%}  bold {font.bold_share:4.0%}")
    out.append("")

    out.append("Repeating margin text (running headers, footers, tabs; # stands for any number):")
    if not report.margin_repeats:
        out.append("  none")
    for repeat in report.margin_repeats:
        out.append(f"  {repeat.margin:<6} {repeat.pages:>4} pages  {_short(repeat.text)}")
    out.append("Margin text by style (catches headers whose words change, like breadcrumbs):")
    if not report.margin_styles:
        out.append("  none")
    for style in report.margin_styles:
        weight = "bold" if style.bold else "regular"
        out.append(
            f"  {style.margin:<6} {style.size:>4g} pt {weight:<7} {style.pages:>4} pages  "
            f"e.g. {_short(style.example)}"
        )
    out.append("")

    out.append("Contents and index pages:")
    for title, first, last in report.skip_sections:
        out.append(f"  bookmark '{title}': pages {page_ranges(range(first, last + 1))}")
    if not report.skip_sections:
        out.append("  no 'Contents' or 'Index' bookmark")
    if report.pointer_pages:
        out.append(f"  mostly references to other pages: {page_ranges(report.pointer_pages)}")
    else:
        out.append("  no pages are mostly references to other pages")
    return "\n".join(out) + "\n"


def page_ranges(positions: Iterable[int]) -> str:
    """Compress page numbers into ranges: [1, 2, 3, 7] -> '1-3, 7'."""
    parts: list[str] = []
    start = previous = None
    for position in sorted(set(positions)):
        if previous is not None and position == previous + 1:
            previous = position
            continue
        if start is not None:
            parts.append(_range(start, previous))
        start = previous = position
    if start is not None:
        parts.append(_range(start, previous))
    return ", ".join(parts)


def _range(start: int, end: int | None) -> str:
    return str(start) if start == end else f"{start}-{end}"


def _short(text: str, width: int = 60) -> str:
    return repr(text if len(text) <= width else text[: width - 1] + "…")
