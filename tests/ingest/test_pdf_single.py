import pytest
from pdf_builder import Image, Table, Text, manual_page

from pitstop.ingest.loaders import ManualLoadError, load_manual
from pitstop.ingest.loaders.pdf_single import read_bookmarks, read_pdf
from pitstop.ingest.pages import Bookmark
from pitstop.vehicles import ManualConfig


@pytest.fixture
def three_pages(make_pdf):
    return make_pdf(
        [
            [Text(100, 200, "2022 CR-V Owner's Manual", size=20, bold=True)],  # cover
            manual_page(
                1,
                Text(37, 50, "Tire Pressure", size=13, bold=True),
                Text(37, 70, "Check the tire\npressure monthly."),
                Text(14, 150, "Driving", size=8, rotate=90),
                Image((370, 60, 560, 300)),
            ),
            manual_page(2, Text(37, 70, "Use a tire gauge.")),
        ],
        toc=[[1, "Driving", 2]],
    )


def test_reads_pages_in_order_with_their_source(three_pages):
    pages = read_pdf(three_pages, source_file="honda/manual.pdf")

    assert [p.position for p in pages] == [1, 2, 3]
    assert [p.source_index for p in pages] == [0, 1, 2]
    assert {p.source_file for p in pages} == {"honda/manual.pdf"}
    assert (pages[0].width, pages[0].height) == (596, 420)


def test_positions_can_continue_from_an_earlier_file(three_pages):
    pages = read_pdf(three_pages, source_file="part-2.pdf", first_position=101)

    assert [p.position for p in pages] == [101, 102, 103]
    assert [p.source_index for p in pages] == [0, 1, 2]


def test_printed_page_numbers_are_found(three_pages):
    pages = read_pdf(three_pages, source_file="m.pdf")

    assert [p.printed_page for p in pages] == [None, "1", "2"]


def test_text_blocks_keep_size_boldness_and_direction(three_pages):
    page = read_pdf(three_pages, source_file="m.pdf")[1]
    by_text = {block.text: block for block in page.text_blocks}

    heading = by_text["Tire Pressure"]
    assert (heading.font_size, heading.bold) == (13, True)
    body = by_text["Check the tire\npressure monthly."]
    assert (body.font_size, body.bold, body.vertical) == (9, False, False)
    assert by_text["Driving"].vertical
    assert heading.bbox[0] == pytest.approx(37, abs=1)


def test_images_are_listed_without_their_data(three_pages):
    page = read_pdf(three_pages, source_file="m.pdf")[1]

    [image] = page.image_blocks
    assert (image.width, image.height) == (4, 3)
    assert image.xref > 0
    assert 370 <= image.bbox[0] < image.bbox[2] <= 560


def test_bookmarks_are_read(three_pages):
    assert read_bookmarks(three_pages) == [Bookmark(1, "Driving", 2)]


def test_bookmarks_follow_the_first_position(three_pages):
    assert read_bookmarks(three_pages, first_position=101) == [Bookmark(1, "Driving", 102)]


def test_missing_file_is_a_load_error(tmp_path):
    with pytest.raises(ManualLoadError, match="not found"):
        read_pdf(tmp_path / "nope.pdf", source_file="nope.pdf")


def test_a_file_that_isnt_a_pdf_is_a_load_error(tmp_path):
    path = tmp_path / "manual.pdf"
    path.write_text("<html>Sign in to download</html>")

    with pytest.raises(ManualLoadError, match="not a readable PDF"):
        read_pdf(path, source_file="manual.pdf")


def test_an_empty_file_is_a_load_error(tmp_path):
    path = tmp_path / "manual.pdf"
    path.write_bytes(b"")

    with pytest.raises(ManualLoadError, match="not a readable PDF"):
        read_pdf(path, source_file="manual.pdf")


def test_load_manual_reads_the_file_under_the_manuals_folder(tmp_path, make_pdf):
    folder = tmp_path / "honda-2022-cr-v"
    folder.mkdir()
    make_pdf([manual_page(1), manual_page(2)], name="honda-2022-cr-v/owners-manual.pdf")
    manual = ManualConfig(format="pdf_single", files=("honda-2022-cr-v/owners-manual.pdf",))

    loaded = load_manual(manual, tmp_path)

    assert len(loaded.pages) == 2
    assert loaded.pages[0].source_file == "honda-2022-cr-v/owners-manual.pdf"
    assert loaded.bookmarks == ()


def test_pdf_single_needs_exactly_one_file(tmp_path):
    manual = ManualConfig(format="pdf_single", files=("a.pdf", "b.pdf"))

    with pytest.raises(ManualLoadError, match="pdf_multi"):
        load_manual(manual, tmp_path)


def test_formats_without_a_loader_say_so(tmp_path):
    manual = ManualConfig(format="html", files=("tesla/index.html",))

    with pytest.raises(ManualLoadError, match="No loader for manual format 'html'"):
        load_manual(manual, tmp_path)


def test_table_areas_are_found_only_when_asked_for(make_pdf):
    table = Table(40, 100, [["Circuit", "Amps"], ["Horn", "10 A"], ["Wiper", "15 A"]])
    path = make_pdf([[Text(40, 60, "Fuses"), table]])

    [without] = read_pdf(path, source_file="m.pdf")
    [with_tables] = read_pdf(path, source_file="m.pdf", tables=True)

    assert without.table_areas == ()
    [(x0, y0, x1, y1)] = with_tables.table_areas
    inside = [
        line.text.strip()
        for block in with_tables.text_blocks
        for line in block.lines
        if x0 <= sum(line.bbox[::2]) / 2 <= x1 and y0 <= sum(line.bbox[1::2]) / 2 <= y1
    ]
    assert sorted(inside) == ["10 A", "15 A", "Amps", "Circuit", "Horn", "Wiper"]
    assert with_tables.text_blocks == without.text_blocks  # the text stays where it was
