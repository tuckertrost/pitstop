from dataclasses import replace

from pitstop.ingest import chunking
from pitstop.ingest.chunk_report import chunk_report, page_label
from pitstop.ingest.chunking import MAX_TOKENS, DraftChunk, chunk_sections
from pitstop.ingest.structure import Passage, Section

PATH = ("Maintenance", "Tires")


def count(text: str) -> int:
    """One token per word, so sizes are easy to follow."""
    return len(text.split())


def words(n: int, start: str = "word") -> str:
    return " ".join(f"{start}{i}" for i in range(n))


def text(*lines: str, page: int = 1, table: bool = False) -> Passage:
    return Passage(tuple(lines), page, str(page + 10), table)


def chunks_of(*passages: Passage, notes=()) -> list[DraftChunk]:
    return chunk_sections([Section(PATH, list(passages), list(notes))], count)


def test_a_short_section_is_one_chunk_with_its_pages_and_heading():
    [chunk] = chunks_of(text("Check the tires.", page=1), text("Rotate them.", page=2))

    assert chunk.text == "Check the tires.\nRotate them."
    assert chunk.heading_path == PATH
    assert (chunk.position_start, chunk.position_end) == (1, 2)
    assert (chunk.printed_start, chunk.printed_end) == ("11", "12")
    assert chunk.embed_text == "Maintenance > Tires\nCheck the tires.\nRotate them."
    assert chunk.token_count == count(chunk.embed_text)


def test_chunks_never_cross_sections():
    sections = [Section(("A",), [text("One.")]), Section(("B",), [text("Two.")])]

    assert [c.text for c in chunk_sections(sections, count)] == ["One.", "Two."]


def test_a_long_section_is_split_with_the_last_sentence_repeated():
    first = words(290, "a") + ". Keep this sentence."
    chunks = chunks_of(text(first), text(words(200, "b")))

    assert len(chunks) == 2
    assert chunks[1].text.startswith("Keep this sentence.\nb0 ")


def test_a_procedure_is_kept_whole_past_the_target():
    intro = text(words(100, "intro"))
    steps = [text(f"{n}. {words(100, f's{n}x')}", page=n) for n in range(1, 5)]

    chunks = chunks_of(intro, *steps)

    assert len(chunks) == 2
    assert [line[:2] for line in chunks[1].text.splitlines()] == ["1.", "2.", "3.", "4."]
    assert chunks[1].token_count > chunking.TARGET_TOKENS


def test_text_between_steps_stays_with_the_procedure_and_restarted_numbers_do_not():
    units = chunking._group(
        [text("1. Open it."), text("Figure label"), text("2. Close it."), text("1. Other steps.")]
    )

    assert [[line.text for line in u.lines] for u in units] == [
        ["1. Open it.", "Figure label", "2. Close it."],
        ["1. Other steps."],
    ]


def test_a_procedure_too_long_for_one_chunk_is_split_between_steps():
    steps = [text(f"{n}. {words(150, f's{n}x')}") for n in range(1, 6)]

    chunks = chunks_of(*steps)

    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    lines = [line for c in chunks for line in c.text.splitlines()]
    assert [line.split(".")[0] for line in lines if line[0].isdigit()] == ["1", "2", "3", "4", "5"]


def test_a_table_is_its_own_chunk():
    chunks = chunks_of(
        text("Before."), text("Circuit | Amps", "Horn | 10 A", table=True), text("After.")
    )

    assert [(c.kind, c.text) for c in chunks] == [
        ("text", "Before."),
        ("table", "Circuit | Amps\nHorn | 10 A"),
        ("text", "After."),
    ]


def test_a_long_table_is_split_between_rows_and_repeats_its_header():
    rows = [f"Fuse {n} | {words(20)} | {n} A" for n in range(60)]

    chunks = chunks_of(text("Circuit | Use | Amps", *rows, table=True))

    assert len(chunks) > 1
    assert all(c.text.startswith("Circuit | Use | Amps\n") for c in chunks)
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    assert [r for c in chunks for r in c.text.splitlines()[1:]] == rows


def test_a_paragraph_too_long_for_any_chunk_is_split():
    sentences = ". ".join(words(100, f"s{n}x") for n in range(8)) + "."
    no_sentences = words(1200, "n")

    for long in (sentences, no_sentences):
        chunks = chunks_of(text(long))
        assert all(c.token_count <= MAX_TOKENS for c in chunks)
        assert set(long.split()) <= {w for c in chunks for w in c.text.split()}


def test_a_warning_label_stays_with_its_text():
    chunks = chunks_of(text(words(390)), text("⚠ WARNING"), text("Overloading can cause a crash."))

    assert chunks[-1].text.endswith("⚠ WARNING\nOverloading can cause a crash.")


def test_notes_follow_the_main_text():
    [chunk] = chunks_of(text("1. Step."), text("2. Step."), notes=[text("A note.")])

    assert chunk.text == "1. Step.\n2. Step.\nA note."


def test_an_empty_section_has_no_chunks():
    assert chunks_of() == []


# --- the report -----------------------------------------------------------------------------


def test_report_lists_every_chunk():
    report = chunk_report(chunks_of(text("Check the tires.")), "2022-honda-cr-v")

    assert "1 chunks, 0 of them tables." in report
    assert "## 1. Maintenance > Tires" in report
    assert "p. 11 · text · 6 tokens" in report
    assert "Check the tires." in report


def test_report_without_chunks_says_so():
    assert "No chunks." in chunk_report([], "v")


def test_pages_without_printed_numbers_are_labelled_as_pdf_pages():
    [chunk] = chunks_of(Passage(("Text.",), 2, None), Passage(("More.",), 3, None))

    assert page_label(chunk) == "PDF p. 2-3"


def test_a_question_stays_with_its_answer():
    chunks = chunks_of(
        text(words(380)), text("Why does it beep?"), text(f"A door is open. {words(40)}")
    )

    assert [("Why" in c.text, "A door" in c.text) for c in chunks] == [(False, False), (True, True)]


# --- labels and footnotes -------------------------------------------------------------------


def test_steps_that_differ_by_car_stay_in_one_procedure():
    without, with_keyless = ("Models without keyless access",), ("Models with keyless access",)
    chunks = chunks_of(
        text(f"1. Set the brake. {words(150)}"),
        replace(text(f"2. Remove the key. {words(100)}"), labels=without),
        replace(text(f"2. Remove the built-in key. {words(100)}"), labels=with_keyless),
        replace(text(f"3. Push the key in. {words(60)}"), labels=("All models",)),
    )

    [chunk] = chunks
    lines = chunk.text.splitlines()
    assert [line.split(".")[0] for line in lines] == [
        "1",
        *without,
        "2",
        *with_keyless,
        "2",
        "All models",
        "3",
    ]


def test_a_split_procedure_repeats_its_label():
    steps = text(*(f"{i}. {words(90)}" for i in range(1, 11)))

    chunks = chunks_of(replace(steps, labels=("Canadian models",)))

    assert len(chunks) > 1
    assert all(chunk.text.startswith("Canadian models\n") for chunk in chunks)


def test_text_under_a_label_is_never_repeated_without_it():
    labelled = replace(text(f"Press it. {words(380)}. Hold it."), labels=("U.S. models",))

    _, second = chunks_of(labelled, text(words(100, "next")))

    assert second.text.startswith("next0")


def test_each_part_of_a_split_table_has_its_label_header_and_footnotes():
    rows = [
        f"{i} | Fuse {i}{'*1' if i == 1 else '*2' if i == 60 else ''} | 10 A" for i in range(99)
    ]
    table = replace(
        text("Circuit | Amps", *rows, table=True),
        labels=("U.S. models",),
        notes=("*1: 2WD models", "*2: AWD models"),
    )

    chunks = chunks_of(table)

    assert len(chunks) > 1
    assert all(c.text.startswith("U.S. models\nCircuit | Amps\n") for c in chunks)
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    for chunk in chunks:
        assert ("*1: 2WD models" in chunk.text) == ("Fuse 1*1" in chunk.text)
        assert ("*2: AWD models" in chunk.text) == ("Fuse 60*2" in chunk.text)


def test_no_table_passes_the_limit_however_long_its_header_or_footnotes():
    table = replace(
        text(words(700, "head"), words(90, "row"), f"{words(600, 'long')}*1", table=True),
        labels=("U.S. models",),
        notes=(f"*1: {words(600, 'note')}",),
    )

    chunks = chunks_of(table)

    assert max(chunk.token_count for chunk in chunks) <= MAX_TOKENS
    everything = " ".join(chunk.text for chunk in chunks)
    assert all(f"{w}{n}" in everything for w, n in (("head", 699), ("long", 599), ("note", 599)))
