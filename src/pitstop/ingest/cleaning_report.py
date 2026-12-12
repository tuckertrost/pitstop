"""The cleaning report: what cleaning dropped from a manual, and why, as Markdown.

Read it when adding a vehicle, to check that nothing important was dropped. It is written
to `data/reports/{vehicle_id}-cleaning.md` on each run.
"""

from __future__ import annotations

from collections import defaultdict

from pitstop.ingest.normalize import CleaningResult
from pitstop.ingest.pages import page_ranges

SHOWN_MARGIN_TEXT = 25
SHOWN_REJOINED = 10
LITTLE_TEXT = 80  # characters; kept pages with less are listed for a check


def cleaning_report(result: CleaningResult, vehicle_id: str, files: tuple[str, ...]) -> str:
    kept, skipped = len(result.pages), len(result.skipped)
    out = [
        f"# Cleaning report: {vehicle_id}",
        "",
        f"Manual: {', '.join(files)}. {result.total_pages} pages: {kept} kept, {skipped} skipped.",
        "",
        "Pages are counted from the start of the manual (the PDF page, for a one-file "
        "manual). Printed page numbers, where a page has one, are in the last column.",
        "",
        "## Skipped pages",
        "",
    ]
    if result.skipped:
        groups: dict[str, list] = defaultdict(list)
        for page in result.skipped:
            groups[page.reason].append(page)
        out += ["| Reason | Pages | Count | Printed |", "| --- | --- | --- | --- |"]
        for reason, pages in groups.items():
            printed = [int(p.printed_page) for p in pages if p.printed_page is not None]
            out.append(
                f"| {reason} | {page_ranges(p.position for p in pages)} | {len(pages)} "
                f"| {page_ranges(printed) or '-'} |"
            )
    else:
        out.append("None.")

    out += ["", "## Running headers, footers and tabs removed", ""]
    if result.margin_text:
        out += [
            "Margin text that repeats across pages (`#` stands for any number).",
            "",
            "| Margin | Text | Pages |",
            "| --- | --- | --- |",
        ]
        for item in result.margin_text[:SHOWN_MARGIN_TEXT]:
            text = item.text.replace("|", "\\|")
            out.append(f"| {item.margin} | `{text}` | {item.pages} |")
        hidden = len(result.margin_text) - SHOWN_MARGIN_TEXT
        if hidden > 0:
            out += ["", f"And {hidden} more, each on fewer pages."]
    else:
        out.append("None.")

    out += ["", "## Symbols", ""]
    if result.symbol_fonts:
        out.append(f"Translated into text: {', '.join(result.symbol_fonts)}.")
    if result.unknown_symbols:
        out += [
            "",
            "**Not recognised.** Look these up on the page and add them to `glyphs.py`; until "
            "then they read as stray letters or are missing:",
            "",
        ]
        for font, symbols, count in result.unknown_symbols:
            shown = symbols.encode("unicode_escape").decode()
            out.append(f"- {font}: `{shown}` ({count} times)")
    else:
        out.append("No unrecognised symbols.")

    out += [
        "",
        "## Other changes",
        "",
        f"- Pages read column by column: {result.two_column_pages}",
        f"- Words rejoined across a line break: {len(result.rejoined)}",
    ]
    if result.rejoined:
        examples = ", ".join(f"`{word}`" for word in result.rejoined[:SHOWN_REJOINED])
        out.append(f"  (for example {examples})")

    out += ["", f"## Kept pages with little text (under {LITTLE_TEXT} characters)", ""]
    little = [page for page in result.pages if len(page.text.strip()) < LITTLE_TEXT]
    if little:
        out.append("Check these hold something worth keeping.")
        out.append("")
        for page in little:
            text = " ".join(page.text.split()).replace("|", "\\|")
            out.append(f"- Page {page.position}: `{text}`")
    else:
        out.append("None.")
    return "\n".join(out) + "\n"
