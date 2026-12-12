from pitstop.ingest.page_numbers import assign_printed_pages, number_candidates
from pitstop.ingest.pages import Line, Span, TextBlock

HEIGHT = 420


def block(text: str, top: float, *, vertical: bool = False, extra: str | None = None) -> TextBlock:
    lines = [Line((Span(text, "F", 10, False),), (10, top, 30, top + 10), vertical)]
    if extra:
        lines.insert(0, Line((Span(extra, "F", 7.5, False),), (40, top, 90, top + 8)))
    return TextBlock(lines=tuple(lines), bbox=(10, top, 90, top + 10))


def test_numbers_in_top_or_bottom_margin_are_candidates():
    blocks = [block("12", 400), block("13", 5)]

    assert number_candidates(blocks, HEIGHT) == {12, 13}


def test_numbers_in_the_body_are_ignored():
    assert number_candidates([block("120", 200)], HEIGHT) == set()


def test_rotated_numbers_and_longer_text_are_ignored():
    blocks = [block("12", 400, vertical=True), block("12 psi", 400), block("12345", 400)]

    assert number_candidates(blocks, HEIGHT) == set()


def test_a_number_sharing_a_block_with_a_footer_is_found():
    assert number_candidates([block("399", 400, extra="Continued")], HEIGHT) == {399}


def test_numbers_confirmed_by_a_neighbour_are_kept():
    assert assign_printed_pages([{10}, {11}, {12}]) == ["10", "11", "12"]


def test_an_isolated_number_is_dropped():
    # The cover's "2022" has no neighbour counting with it.
    assert assign_printed_pages([{2022}, set(), set(), {1}, {2}]) == [None, None, None, "1", "2"]


def test_a_page_without_a_number_between_numbered_pages_doesnt_break_them():
    assert assign_printed_pages([{10}, set(), {12}]) == ["10", None, "12"]


def test_the_candidate_that_fits_the_sequence_wins():
    # Page 2 has a stray "300" (say a part number) as well as its page number.
    assert assign_printed_pages([{4}, {5, 300}, {6}]) == ["4", "5", "6"]


def test_numbering_that_restarts_is_followed():
    assert assign_printed_pages([{98}, {99}, {1}, {2}]) == ["98", "99", "1", "2"]


def test_the_number_more_pages_agree_with_wins():
    """Step numbers at the top of a few pages in a row also count up."""
    candidates = [{n} for n in range(297, 301)] + [{1, 301}, {2, 302}, {3, 303}, {304}]

    assert assign_printed_pages(candidates) == [str(n) for n in range(297, 305)]
