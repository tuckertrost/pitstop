"""Splits sections into chunks, the pieces of text that search finds and answers cite.

A chunk never crosses a section, so it's about one topic and has one heading path. Its size
is limited by the embedding model: bge-small reads at most 512 tokens and silently ignores
the rest, so chunks stay under `MAX_TOKENS`, counted with the model's own tokenizer and
including the heading path that is embedded with the text.

Tables and numbered procedures are kept whole when they fit. One that doesn't fit is split
between rows or steps. Each part of a table repeats its header row and the footnotes its rows
point to, and each part of anything printed under a label ("U.S. models") repeats the label.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from pitstop.ingest.pieces import ALERT, MARK
from pitstop.ingest.structure import Passage, Section

MAX_TOKENS = 480  # hard limit, under bge-small's 512
TARGET_TOKENS = 400  # a chunk is closed once the next piece would take it past this
OVERLAP_TOKENS = 60  # about 15% of the target
TOKENIZER = "Qdrant/bge-small-en-v1.5-onnx-Q"  # the build of bge-small that fastembed uses

STEP = re.compile(r"^\s*(\d{1,2})\.\s")
SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")

CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class DraftChunk:
    """A chunk as cut from the manual. `build.py` gives it its ID and vehicle for storage."""

    heading_path: tuple[str, ...]
    kind: str  # "text" or "table"
    text: str
    position_start: int  # Page.position of the first and last page it comes from
    position_end: int
    printed_start: str | None  # the page numbers owners see, for citations
    printed_end: str | None
    token_count: int  # of `embed_text`

    @property
    def embed_text(self) -> str:
        """What gets embedded: the text after its heading path, so the vector has context."""
        return with_heading(self.heading_path, self.text)


@dataclass(frozen=True)
class _Line:
    text: str
    position: int
    printed_page: str | None
    labels: tuple[str, ...] = ()  # the labels it's printed under


@dataclass(frozen=True)
class _Unit:
    """Lines that should stay in one chunk: a paragraph, a procedure or a table."""

    lines: tuple[_Line, ...]
    table: bool = False
    procedure: bool = False
    header: int = 0  # of a table: how many of the first lines are labels and the header row
    notes: int = 0  # and how many of the last are footnotes


def bge_token_counter() -> CountTokens:
    """Count tokens as bge-small does. Downloads its tokenizer (under 1 MB) the first time."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(TOKENIZER)
    tokenizer.no_truncation()  # the saved tokenizer stops at 512, which would hide long chunks
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text).ids)


def with_heading(path: Sequence[str], text: str) -> str:
    return f"{' > '.join(path)}\n{text}" if path else text


def chunk_sections(sections: Sequence[Section], count_tokens: CountTokens) -> list[DraftChunk]:
    return [chunk for section in sections for chunk in _chunk_section(section, count_tokens)]


def _chunk_section(section: Section, count_tokens: CountTokens) -> list[DraftChunk]:
    def size(lines: Sequence[_Line]) -> int:
        return count_tokens(with_heading(section.path, "\n".join(line.text for line in lines)))

    chunks: list[DraftChunk] = []
    current: list[_Line] = []
    fresh = 0  # lines in `current` that aren't overlap from the chunk before

    def close(kind: str = "text") -> None:
        nonlocal current, fresh
        if fresh:
            chunks.append(_make_chunk(section.path, kind, current, size(current)))
        current, fresh = [], 0

    for unit in _units(section):
        for part in _fit(unit, size):
            if unit.table:
                close()
                current, fresh = list(part), len(part)
                close("table")
                continue
            if fresh and size([*current, *part]) > TARGET_TOKENS:
                overlap = [] if unit.procedure else _overlap(current, count_tokens)
                close()
                if overlap and size([*overlap, *part]) <= MAX_TOKENS:
                    current = overlap
            current = [*current, *part]
            fresh += len(part)
    close()
    return chunks


def _make_chunk(
    path: tuple[str, ...], kind: str, lines: Sequence[_Line], tokens: int
) -> DraftChunk:
    first = min(lines, key=lambda line: line.position)
    last = max(lines, key=lambda line: line.position)
    return DraftChunk(
        heading_path=path,
        kind=kind,
        text="\n".join(line.text for line in lines),
        position_start=first.position,
        position_end=last.position,
        printed_start=first.printed_page,
        printed_end=last.printed_page,
        token_count=tokens,
    )


# --- keeping related lines together ---------------------------------------------------------


def _units(section: Section) -> list[_Unit]:
    units: list[_Unit] = []
    for passages in (section.passages, section.notes):  # a procedure never runs into the notes
        units += _group(passages)
    return units


def _group(passages: Sequence[Passage]) -> list[_Unit]:
    """Group numbered steps into procedures, and what leads in to some text with that text."""
    units: list[_Unit] = []
    index = 0
    while index < len(passages):
        passage = passages[index]
        lines = _lines(passage)
        end = index + 1
        if passage.table:
            header = len(passage.labels) + min(1, len(passage.lines))
            units.append(_Unit(lines, table=True, header=header, notes=len(passage.notes)))
        elif _steps(passage):
            end = _procedure_end(passages, index)
            lines = tuple(line for p in passages[index:end] for line in _lines(p))
            units.append(_Unit(lines, procedure=True))
        elif _leads_in(passage) and end < len(passages) and not passages[end].table:
            units.append(_Unit(lines + _lines(passages[end])))
            end += 1
        else:
            units.append(_Unit(lines))
        index = end
    return units


def _leads_in(passage: Passage) -> bool:
    """True for a warning word or a question, which mean little without what follows."""
    return bool(ALERT.match(passage.text)) or passage.lines[-1].endswith("?")


def _steps(passage: Passage) -> list[int]:
    """The step numbers in a passage, such as [1, 2]."""
    return [int(m.group(1)) for line in passage.lines if (m := STEP.match(line))]


def _procedure_end(passages: Sequence[Passage], start: int) -> int:
    """Where the procedure starting at `start` ends: after its last rising step number."""
    last_step, end = _steps(passages[start])[-1], start + 1
    for index in range(start + 1, len(passages)):
        if passages[index].table:
            break
        steps = _steps(passages[index])
        # "2." can come twice, once for each kind of car.
        other_case = passages[index].labels and steps and steps[0] == last_step
        if steps and steps[0] <= last_step and not other_case:
            break  # numbering starts again: another procedure
        if steps:
            last_step, end = steps[-1], index + 1
    return end


def _lines(passage: Passage) -> tuple[_Line, ...]:
    where = (passage.position, passage.printed_page)
    labels = [_Line(text, *where) for text in passage.labels]
    lines = [_Line(text, *where, passage.labels) for text in passage.lines]
    return (*labels, *lines, *(_Line(text, *where) for text in passage.notes))


# --- splitting what doesn't fit -------------------------------------------------------------


def _fit(unit: _Unit, size: Callable[[Sequence[_Line]], int]) -> list[list[_Line]]:
    """The unit in parts that each fit in a chunk: one part, when it fits whole."""
    if size(unit.lines) <= MAX_TOKENS:
        return [list(unit.lines)]
    if unit.table:
        return _fit_table(unit, size)
    parts: list[list[_Line]] = []
    part: list[_Line] = []
    for line in unit.lines:
        again = [replace(line, text=label, labels=()) for label in line.labels]
        for piece in _split_line(line, again, size):
            if part and size([*part, piece]) > MAX_TOKENS:
                parts.append(part)
                part = again[:]
            part.append(piece)
    parts.append(part)
    return parts


def _fit_table(unit: _Unit, size: Callable[[Sequence[_Line]], int]) -> list[list[_Line]]:
    end = len(unit.lines) - unit.notes
    header = list(unit.lines[: unit.header])
    rows, notes = list(unit.lines[unit.header : end]), list(unit.lines[end:])
    # Repeating is only worth it while it leaves most of the chunk for the table itself.
    if size(header) > MAX_TOKENS / 2:
        header, rows = [], [*header, *rows]
    if size([*header, *notes]) > MAX_TOKENS / 2:
        rows, notes = [*rows, *notes], []

    def full(some: Sequence[_Line]) -> list[_Line]:
        marks = {mark for row in (*header, *some) for mark in MARK.findall(row.text)}
        return [*header, *some, *(note for note in notes if note.text.split(":")[0] in marks)]

    parts: list[list[_Line]] = []
    part: list[_Line] = []
    for row in rows:
        around = full([row])
        around.remove(row)
        for piece in _split_line(row, around, size):
            if part and size(full([*part, piece])) > MAX_TOKENS:
                parts.append(full(part))
                part = []
            part.append(piece)
    parts.append(full(part))
    return parts


def _split_line(
    line: _Line, around: Sequence[_Line], size: Callable[[Sequence[_Line]], int]
) -> list[_Line]:
    """Split a line too long for a chunk, between sentences if possible, else words.

    `around` is what each of its parts will share a chunk with.
    """
    if size([*around, line]) <= MAX_TOKENS:
        return [line]
    for pieces, joiner in ((SENTENCE_END.split(line.text), " "), (line.text.split(), " ")):
        out: list[_Line] = []
        text = ""
        for piece in pieces:
            longer = f"{text}{joiner}{piece}" if text else piece
            if text and size([*around, _Line(longer, 0, None)]) > MAX_TOKENS:
                out.append(replace(line, text=text))
                longer = piece
            text = longer
        out.append(replace(line, text=text))
        if all(size([*around, part]) <= MAX_TOKENS for part in out):
            return out
    return out


def _overlap(lines: Sequence[_Line], count_tokens: CountTokens) -> list[_Line]:
    """The last sentences of a chunk, repeated at the start of the next one."""
    last = lines[-1]
    if last.labels:
        return []  # without its label it would seem to be for every car
    text = ""
    for sentence in reversed(SENTENCE_END.split(last.text)):
        longer = f"{sentence} {text}".strip()
        if count_tokens(longer) > OVERLAP_TOKENS:
            break
        text = longer
    return [_Line(text, last.position, last.printed_page)] if text else []
