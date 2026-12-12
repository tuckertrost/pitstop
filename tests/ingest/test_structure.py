from pitstop.ingest.pages import Bookmark, Line, Page, Span, TextBlock
from pitstop.ingest.structure import build_sections, table_rows

LONG = "Check the pressure of every tire at least once a month, when the tires are cold."


def line(text, x=37.0, y=60.0, *, size=9.0, bold=False, font=None, width=None) -> Line:
    font = font or ("Bold" if bold else "Body")
    width = width or len(text) * size * 0.45
    return Line((Span(text, font, size, bold),), (x, y, x + width, y + size * 1.2))


def block(*lines: Line) -> TextBlock:
    xs, ys = [n for ln in lines for n in ln.bbox[::2]], [n for ln in lines for n in ln.bbox[1::2]]
    return TextBlock(tuple(lines), (min(xs), min(ys), max(xs), max(ys)))


def page(position, *blocks, tables=()) -> Page:
    """Each block is a TextBlock or a single Line."""
    built = tuple(b if isinstance(b, TextBlock) else block(b) for b in blocks)
    printed = str(position + 10)
    return Page(position, "m.pdf", position - 1, printed, 596, 420, built, (), tuple(tables))


def outline(sections) -> dict[str, list[str]]:
    return {" > ".join(s.path): [p.text for p in s.all_passages] for s in sections}


# --- headings -------------------------------------------------------------------------------


def test_larger_headings_contain_smaller_ones_under_the_chapter():
    pages = [
        page(
            1,
            line("Tires", y=20, size=14, font="Roman"),
            line("Checking Tires", y=40, size=13, bold=True),
            line(LONG, y=60),
            line("■Tire Sizes", y=80, size=11, bold=True),
            line("Use the same size.", y=100),
            line("Tire Rotation", y=120, size=13, bold=True),
            line("Rotate the tires.", y=140),
        )
    ]

    assert outline(build_sections(pages, [Bookmark(1, "Maintenance", 1)])) == {
        "Maintenance > Tires > Checking Tires": [LONG],
        "Maintenance > Tires > Checking Tires > Tire Sizes": ["Use the same size."],
        "Maintenance > Tires > Tire Rotation": ["Rotate the tires."],
    }


def test_a_path_carries_onto_the_next_page_and_ends_with_the_chapter():
    pages = [
        page(1, line("Tires", size=13, bold=True, y=20), line(LONG, y=40)),
        page(2, line("Text continued from the page before.")),
        page(3, line("Text at the start of a new chapter.")),
    ]
    bookmarks = [Bookmark(1, "Maintenance", 1), Bookmark(2, "Ignored", 2), Bookmark(1, "Fuel", 3)]

    assert outline(build_sections(pages, bookmarks)) == {
        "Maintenance > Tires": [LONG, "Text continued from the page before."],
        "Fuel": ["Text at the start of a new chapter."],
    }


def test_a_heading_that_comes_up_again_starts_a_new_section():
    """Two chapters for different equipment can have the same headings."""
    pages = [
        page(
            number,
            line("Audio System", y=20, size=14, bold=True),
            line("Phone Setup", y=40, size=13, bold=True),
            line(f"Steps for system {number}. {LONG}", y=60),
            line("» Phone Setup", x=364, y=40, font="Cond"),
            line(f"Note for system {number}.", x=364, y=60),
        )
        for number in (1, 2)
    ]

    first, second = build_sections(pages)

    assert first.path == second.path == ("Audio System", "Phone Setup")
    assert [p.text for p in first.all_passages] == [
        f"Steps for system 1. {LONG}",
        "Note for system 1.",
    ]
    assert {p.position for p in second.all_passages} == {2}


def test_a_heading_shrunk_to_fit_stays_on_its_level():
    headings = [line(f"Topic {n}", y=20, size=13, bold=True) for n in range(10)]
    pages = [page(n + 1, h, line(LONG, y=40)) for n, h in enumerate(headings)]
    shrunk = line("A Topic With a Much Longer Title", y=20, size=12.4, bold=True)
    pages.append(page(11, shrunk, line("Its text.", y=40)))

    assert outline(build_sections(pages))["A Topic With a Much Longer Title"] == ["Its text."]


def test_a_wrapped_heading_is_joined_even_across_blocks():
    pages = [
        page(
            1,
            line("■Power socket in the console", y=20, bold=True),
            block(line("compartment", y=31, bold=True), line(LONG, y=42)),
        )
    ]

    assert outline(build_sections(pages)) == {"Power socket in the console compartment": [LONG]}


def test_warning_labels_and_large_sentences_are_text():
    pages = [
        page(
            1,
            line("Loads", y=20, size=13, bold=True),
            line("⚠ WARNING", y=40, size=14.7, bold=True),
            line("Overloading can cause a crash.", y=60, size=11.5, bold=True),
            line(LONG, y=80),
        )
    ]

    assert list(outline(build_sections(pages))) == ["Loads"]


def test_a_heading_with_nothing_under_it_is_kept_as_text():
    pages = [
        page(
            1,
            line("Refueling", y=20, size=13, bold=True),
            line(LONG, y=40),
            line("■Fuel tank capacity: 14 US gal", y=60, bold=True),
        )
    ]

    assert outline(build_sections(pages))["Refueling > Fuel tank capacity: 14 US gal"] == [
        "Fuel tank capacity: 14 US gal"
    ]


# --- labels saying which cars a heading is for ----------------------------------------------


def test_a_label_above_a_heading_joins_it():
    pages = [
        page(
            1,
            line("Models with keyless remote", y=20, size=7.5),
            line("Starting the Engine", y=32, size=13, bold=True),
            line("■Starting to Drive", y=60, size=11, bold=True),
            line(LONG, y=80),
            line("» Starting the Engine", x=364, y=32, font="Cond"),
            line("A note.", x=364, y=50),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Starting the Engine (Models with keyless remote)": ["A note."],
        "Starting the Engine (Models with keyless remote) > Starting to Drive": [LONG],
    }


def test_a_label_below_a_heading_joins_it_when_the_heading_returns_with_another():
    def chapter(position: int, label: str) -> Page:
        return page(
            position,
            line("Audio System", y=12, size=14, bold=True),
            line(label, y=50, size=7.5),
            line(LONG, y=70),
        )

    pages = [
        chapter(1, "Models with color audio system"),
        chapter(2, "Models with Display Audio"),
    ]

    assert outline(build_sections(pages)) == {
        "Audio System (Models with color audio system)": [LONG],
        "Audio System (Models with Display Audio)": [LONG],
    }


def test_a_label_for_part_of_a_section_stays_in_the_text():
    pages = [
        page(
            1,
            line("Map Lights", y=12, size=13, bold=True),
            line("Models with moonroof", y=40, size=7.5),
            line(LONG, y=60),
            line("Models without moonroof", y=80, size=7.5),
            line("Push the lens.", y=100),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Map Lights": [
            "Models with moonroof",
            LONG,
            "Models without moonroof",
            "Push the lens.",
        ]
    }


# --- matching text to headings --------------------------------------------------------------


def test_indented_subheadings_belong_to_the_heading_above_them():
    """As on the CR-V's page 633, where oil pressure advice was filed under the battery."""
    pages = [
        page(
            1,
            line("If the Oil Indicator Comes On", x=34, y=39, size=13, bold=True),
            line("■What to do", x=79, y=56, bold=True),
            line("Stop the engine.", x=79, y=70),
            line("If the Battery Indicator Comes On", x=34, y=150, size=13, bold=True),
            line("■What to do", x=79, y=167, bold=True),
            line(LONG, x=79, y=181),
        )
    ]

    assert outline(build_sections(pages)) == {
        "If the Oil Indicator Comes On > What to do": ["Stop the engine."],
        "If the Battery Indicator Comes On > What to do": [LONG],
    }


def test_text_just_above_the_next_heading_stays_with_its_own():
    pages = [
        page(
            1,
            line("■Reasons", y=56, bold=True),
            line("The pressure is low.", y=70),
            line("■What to do", y=78, bold=True),
            line(LONG, y=92),
        )
    ]

    assert outline(build_sections(pages))["Reasons"] == ["The pressure is low."]


def test_text_goes_to_the_heading_above_it_whatever_the_pdf_order():
    pages = [
        page(
            1,
            line("■Fuel", y=20, bold=True),
            line("■Washer Fluid", y=100, bold=True),
            line("■Light Bulbs", x=300, y=20, bold=True),
            line("2.6 US qt", y=120),
            line("55 W", x=300, y=40),
            line("14 US gal", y=40),
            line(LONG, x=300, y=60),
        )
    ]

    sections = outline(build_sections(pages))

    assert sections["Fuel"] == ["14 US gal"]
    assert sections["Washer Fluid"] == ["2.6 US qt"]
    assert sections["Light Bulbs"] == ["55 W", LONG]


def test_sidebar_notes_go_after_the_text_of_the_heading_they_name():
    pages = [
        page(
            1,
            line("Fastening a Seat Belt", y=20, size=13, bold=True),
            line("1. Pull the belt out slowly.", y=40),
            line("» Fastening a Seat Belt", x=364, y=20, font="Cond"),
            line("Never insert objects into the buckle.", x=364, y=40),
            line("2. Insert the latch plate.", y=60),
            line(LONG, y=80),
        )
    ]

    [section] = build_sections(pages)

    assert [p.text for p in section.passages][:2] == [
        "1. Pull the belt out slowly.",
        "2. Insert the latch plate.",
    ]
    assert [p.text for p in section.notes] == ["Never insert objects into the buckle."]


def test_a_sentence_split_between_blocks_is_rejoined():
    pages = [page(1, line("2. Make sure the belt is not", y=40), line("twisted.", y=60))]

    [section] = build_sections(pages)

    assert [p.text for p in section.passages] == ["2. Make sure the belt is not twisted."]


# --- text and tables ------------------------------------------------------------------------


def test_wrapped_lines_are_joined_but_list_items_are_not():
    pages = [
        page(
            1,
            block(
                line("Check the tires", y=40),
                line("every month.", y=51),
                line("• Front", y=62),
                line("• Rear", y=73),
            ),
        )
    ]

    [section] = build_sections(pages)

    assert section.passages[0].lines == ("Check the tires every month.", "• Front", "• Rear")


def test_table_rows_keep_each_value_beside_its_label():
    rows = table_rows(
        [
            line("Circuit", x=40, y=100, width=60),
            line("Amps", x=150, y=100, width=30),
            line("Front Fog Lights/", x=40, y=116, width=90),
            line("Lower Shutter Grille", x=40, y=127, width=90),
            line("10 A", x=150, y=121, width=30),
            line("Horn", x=40, y=143, width=40),
            line("15 A", x=150, y=143, width=30),
            line("*1: Canadian models", x=40, y=159, width=90),
        ]
    )

    assert rows == [
        "Circuit | Amps",
        "Front Fog Lights/ Lower Shutter Grille | 10 A",
        "Horn | 15 A",
        "*1: Canadian models",
    ]


def test_stacked_tables_found_as_one_are_split_at_their_headings():
    pages = [
        page(
            1,
            line("■Engine", y=20, bold=True),
            line("■Fuel", y=60, bold=True),
            block(line("Displacement", y=40, width=60), line("1,498 cm3", x=150, y=40)),
            block(line("Capacity", y=80, width=60), line("14 US gal", x=150, y=80)),
            line(LONG, y=200),
            tables=[(36, 18, 300, 100)],
        )
    ]

    sections = {s.path[-1]: s for s in build_sections(pages)}

    assert sections["Engine"].passages[0].lines == ("Displacement | 1,498 cm3",)
    assert sections["Engine"].passages[0].table
    assert sections["Fuel"].passages[0].lines == ("Capacity | 14 US gal",)
