from dataclasses import replace

from pitstop.ingest.pages import Bookmark, Line, Page, Span, TextBlock
from pitstop.ingest.structure import build_sections, paragraphs, table_rows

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
            f"Models with moonroof\n{LONG}",
            "Models without moonroof\nPush the lens.",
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


# --- what some text is for ------------------------------------------------------------------


def legend_page(position, *blocks, tables=()) -> Page:
    """A page with "* Not available on all models" in its bottom margin."""
    footer = line("* Not available on all models", y=400)
    return replace(page(position, *blocks, tables=tables), margin_lines=(footer,))


def test_labels_drawn_last_go_above_the_text_below_them():
    """The CR-V's tire chains (p. 602): the PDF lists both chains, then all three sizes."""
    pages = [
        page(
            1,
            line("Winter Tires", y=20, size=13, bold=True),
            line(LONG, y=40),
            block(line("Chain TC2111MM", x=41, y=90), line("Chain TC2212MM", x=41, y=120)),
            line("Models with 235/65R17 tires", x=39, y=68, size=7.5),
            line("Models with 235/55R19 tires", x=39, y=79, size=7.5),
            line("Models with 235/60R18 tires", x=39, y=109, size=7.5),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Winter Tires": [
            LONG,
            "Models with 235/65R17 tires\nModels with 235/55R19 tires\nChain TC2111MM",
            "Models with 235/60R18 tires\nChain TC2212MM",
        ]
    }


def white(text, y) -> Line:
    """Small white print, as on a dark box."""
    printed = line(text, y=y, size=7.5)
    return replace(printed, spans=(replace(printed.spans[0], light=True),))


def test_light_small_print_is_a_label_whatever_it_says():
    label = white("From the cargo area side", y=48)
    pages = [page(1, line("Seats", y=20, size=13, bold=True), line(LONG, y=60), label)]

    assert outline(build_sections(pages)) == {"Seats": [f"From the cargo area side\n{LONG}"]}


def test_a_label_on_two_lines_is_joined():
    pages = [
        page(
            1,
            line(LONG, y=60),
            white("Models without", y=38),
            white("keyless access system", y=48),
        )
    ]

    [section] = build_sections(pages)
    assert section.passages[0].labels == ("Models without keyless access system",)


def test_a_label_covers_tables_side_by_side_and_their_sidebar_notes():
    """The CR-V prints its maintenance codes once for each country (p. 570 and 571)."""
    pages = [
        page(
            1,
            line("Service Items", y=20, size=13, bold=True),
            line("U.S. models", y=80, size=7.5),
            *(
                line(text, x=x, y=y)
                for x, y, text in (
                    (40, 95, "CODE"),
                    (80, 95, "Main Items"),
                    (40, 110, "A"),
                    (80, 110, "Oil"),
                    (200, 95, "CODE"),
                    (240, 95, "Sub Items"),
                    (200, 110, "1"),
                    (240, 110, "Tires"),
                )
            ),
            line("» Service Items", x=364, y=22, font="Cond"),
            line("Check the idle speed every 160,000 miles.", x=364, y=40),
            tables=[(38, 93, 190, 125), (198, 93, 350, 125)],
        )
    ]

    assert outline(build_sections(pages)) == {
        "Service Items": [
            "U.S. models\nCODE | Main Items\nA | Oil",
            "U.S. models\nCODE | Sub Items\n1 | Tires",
            "U.S. models\nCheck the idle speed every 160,000 miles.",
        ]
    }


def test_footnotes_go_with_the_table_that_points_to_them():
    """Two small tables on a page can each have a "*1"."""
    pages = [
        legend_page(
            1,
            line(LONG, y=40),
            *(
                line(text, x=x, y=y)
                for x, y, text in (
                    (40, 80, "Fluid"),
                    (90, 80, "3.9 qt*1"),
                    (40, 95, "Heater*"),
                    (90, 95, "15 A"),
                    (300, 80, "Size"),
                    (350, 80, "235/65R17*1"),
                    (300, 95, "Spare"),
                    (350, 95, "17"),
                )
            ),
            block(line("*1: 2WD models", x=40, y=120), line("*2: Unused.", x=40, y=132)),
            line("*1: Models with 17 inch wheels", x=300, y=120),
            tables=[(38, 78, 200, 110), (298, 78, 500, 110)],
        )
    ]

    assert outline(build_sections(pages)) == {
        "": [
            LONG,
            "Fluid | 3.9 qt*1\nHeater* | 15 A\n*1: 2WD models\n*: Not available on all models",
            "Size | 235/65R17*1\nSpare | 17\n*1: Models with 17 inch wheels",
            "*2: Unused.",
        ]
    }


def test_stars_and_short_footnotes_are_written_out():
    pages = [
        legend_page(
            1,
            line("Moonroof* or Panoramic Roof*1", y=20, size=13, bold=True),
            line("Press the button* to open it.", y=40),
            line("*1: Canadian models only", y=60),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Moonroof (not available on all models) or Panoramic Roof (Canadian models only)": [
            "Press the button (not available on all models) to open it."
        ]
    }


def test_a_long_footnote_follows_the_text_that_points_to_it():
    note = "*1: Models with the keyless access system have a button instead of an ignition switch."
    pages = [
        page(
            1,
            line("Gauges", y=20, size=13, bold=True),
            line("Turn the ignition switch to ON*1.", y=40),
            line("Fuel", y=60, size=13, bold=True),
            line("Shows the fuel level.", y=80),
            line(note, y=100),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Gauges": ["Turn the ignition switch to ON*1.", note],
        "Fuel": ["Shows the fuel level."],
    }


def test_a_repeated_heading_says_which_one_it_is():
    """The CR-V's two interior fuse boxes (p. 641 and 642) both have a fuse A."""
    names = ["Fuse Box A", "Circuit protected", "Fuse Box B", "Circuit protected"]
    blocks = [line("Fuses", y=10, size=13, bold=True)]
    for i, name in enumerate(names):
        blocks.append(line(f"■{name}", y=40 + 40 * i, bold=True))
        blocks.append(line(f"Text {i}.", y=60 + 40 * i))

    assert list(outline(build_sections([page(1, *blocks, line(LONG * 3, y=300))]))) == [
        "Fuses > Fuse Box A",
        "Fuses > Fuse Box A > Circuit protected",
        "Fuses > Fuse Box B",
        "Fuses > Fuse Box B > Circuit protected",
    ]


def test_text_at_the_top_of_a_column_continues_the_column_before():
    """The CR-V's voice commands (p. 294), in three columns."""
    pages = [
        page(
            1,
            line("■Phone Commands", x=37, y=58, bold=True),
            line("Call by name", x=37, y=80),
            line("■Radio Commands", x=37, y=200, bold=True),
            line("Radio tune", x=37, y=220),
            line("Radio preset", x=300, y=59),
            line("■iPod Commands", x=300, y=100, bold=True),
            line("iPod play", x=300, y=120),
        )
    ]

    assert outline(build_sections(pages)) == {
        "Phone Commands": ["Call by name"],
        "Radio Commands": ["Radio tune", "Radio preset"],
        "iPod Commands": ["iPod play"],
    }


def test_a_square_heading_may_have_a_word_that_isnt_bold():
    spans = (
        Span("■", "Body", 9.0, False),
        Span("iPod", "Italic", 9.0, False),
        Span(" audio Commands", "Bold", 9.0, True),
    )
    heading = replace(line("■iPod audio Commands", y=40), spans=spans)

    assert outline(build_sections([page(1, heading, line(LONG, y=60))])) == {
        "iPod audio Commands": [LONG]
    }


def test_each_answer_follows_its_question():
    """The PDF of the CR-V's questions (p. 33) lists every question, then every answer."""
    pages = [
        page(
            1,
            line("Why is there a beep?", x=69, y=44, bold=True),
            line("Why does it screech?", x=69, y=100, bold=True),
            line("A door is open.", x=261, y=42),
            line("Close it.", x=261, y=60),
            line("The brake pads are worn.", x=261, y=100),
            tables=[(60, 90, 500, 130)],
        )
    ]

    assert outline(build_sections(pages)) == {
        "": [
            "Why is there a beep?",
            "A door is open.",
            "Close it.",
            "Why does it screech?",
            "The brake pads are worn.",
        ]
    }


def test_a_line_to_the_left_of_a_list_item_is_not_part_of_it():
    lines = [
        line("• Mount the tires to all four", x=37, y=40),
        line("wheels.", x=46, y=52),
        line("For tire chains:", x=37, y=64),
    ]

    assert paragraphs(lines) == ["• Mount the tires to all four wheels.", "For tire chains:"]
