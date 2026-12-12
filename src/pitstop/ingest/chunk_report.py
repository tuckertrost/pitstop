"""Lists every chunk of a manual as Markdown, to read before they're embedded."""

from __future__ import annotations

from collections.abc import Sequence

from pitstop.ingest.chunking import DraftChunk

SIZES = (50, 100, 200, 300, 400)


def chunk_report(chunks: Sequence[DraftChunk], vehicle_id: str) -> str:
    out = [f"# Chunks: {vehicle_id}", ""]
    if not chunks:
        return "\n".join([*out, "No chunks."]) + "\n"
    sizes = sorted(chunk.token_count for chunk in chunks)
    tables = sum(chunk.kind == "table" for chunk in chunks)
    out += [
        f"{len(chunks)} chunks, {tables} of them tables. Tokens, heading path included: "
        f"median {sizes[len(sizes) // 2]}, largest {sizes[-1]}.",
        "",
        "| Tokens | Chunks |",
        "| --- | --- |",
    ]
    low = 0
    for high in (*SIZES, None):
        count = sum(size >= low and (high is None or size < high) for size in sizes)
        out.append(f"| {f'{low}-{high - 1}' if high else f'{low} or more'} | {count} |")
        low = high or low
    for number, chunk in enumerate(chunks, start=1):
        out += [
            "",
            f"## {number}. {' > '.join(chunk.heading_path)}",
            "",
            f"{page_label(chunk)} · {chunk.kind} · {chunk.token_count} tokens",
            "",
            "```text",
            chunk.text,
            "```",
        ]
    return "\n".join(out) + "\n"


def page_label(chunk: DraftChunk) -> str:
    """The pages as owners see them, or PDF pages where none is printed."""
    if chunk.printed_start is None or chunk.printed_end is None:
        first, last, prefix = chunk.position_start, chunk.position_end, "PDF p."
    else:
        first, last, prefix = chunk.printed_start, chunk.printed_end, "p."
    return f"{prefix} {first}" if first == last else f"{prefix} {first}-{last}"
