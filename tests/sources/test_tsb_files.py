import io
import zipfile
from datetime import date

import pytest

from pitstop.sources.http import FetchError
from pitstop.sources.tsb_files import file_periods, get_tsbs, load_tsbs


def tsv_row(
    nhtsa_id="10202869",
    document_id="A21-081 ",
    comm_date="20211026",
    comm_type="Service Bulletin/Repair Instructions",
    make="HONDA",
    model="CR-V",
    year="2022",
    components="ELECTRICAL SYSTEM",
    summary="Service Bulletin - The MIL comes on with DTCs P0441.",
):
    """One line in NHTSA's 14-field layout (TSBS.txt)."""
    fields = [
        nhtsa_id, "", "20211102", document_id, comm_date, "", comm_type,
        make, model, year, components, "", "", summary,
    ]  # fmt: skip
    return "\t".join(fields)


def make_zip(path, *lines, inner_name="TSBS_RECEIVED.txt"):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(inner_name, "\r\n".join(lines) + "\r\n")
    return path


def zip_bytes(*lines):
    buffer = io.BytesIO()
    make_zip(buffer, *lines)
    return buffer.getvalue()


# --- which files to download ----------------------------------------------


@pytest.mark.parametrize(
    ("model_year", "expected"),
    [
        (2022, [(2020, 2024), (2025, 2026)]),
        (2013, [(2010, 2014), (2015, 2019), (2020, 2024), (2025, 2026)]),
        (2021, [(2020, 2024), (2025, 2026)]),  # bulletins can arrive in 2020
        (2020, [(2015, 2019), (2020, 2024), (2025, 2026)]),  # ... and in 2019
    ],
)
def test_file_periods(model_year, expected):
    assert file_periods(model_year, today=date(2026, 12, 5)) == expected


def test_latest_period_name_follows_the_current_year():
    assert file_periods(2022, today=date(2027, 1, 2))[-1] == (2025, 2027)
    assert file_periods(2022, today=date(2030, 3, 1))[-1] == (2030, 2030)


# --- reading the files -----------------------------------------------------


def test_only_the_vehicles_rows_are_kept(tmp_path, crv_names):
    path = make_zip(
        tmp_path / "a.zip",
        tsv_row(),
        tsv_row(nhtsa_id="1", year="2021"),
        tsv_row(nhtsa_id="2", model="CIVIC"),
        tsv_row(nhtsa_id="3", make="ACURA"),
    )

    [tsb] = load_tsbs([path], crv_names, 2022)

    assert tsb.nhtsa_id == "10202869"
    assert tsb.document_id == "A21-081"  # NHTSA's trailing space removed
    assert tsb.communication_date == date(2021, 10, 26)
    assert tsb.communication_type == "Service Bulletin/Repair Instructions"
    assert tsb.summary.startswith("Service Bulletin - The MIL")


def test_rows_of_one_bulletin_are_merged(tmp_path, crv_names):
    path = make_zip(
        tmp_path / "a.zip",
        tsv_row(components="ELECTRICAL SYSTEM"),
        tsv_row(components="FUEL SYSTEM, GASOLINE"),
        tsv_row(components="ELECTRICAL SYSTEM"),
    )

    [tsb] = load_tsbs([path], crv_names, 2022)

    assert tsb.components == ("ELECTRICAL SYSTEM", "FUEL SYSTEM, GASOLINE")


def test_bulletins_from_several_files_come_newest_first(tmp_path, crv_names):
    older = make_zip(tmp_path / "a.zip", tsv_row(nhtsa_id="1", comm_date="20211026"))
    newer = make_zip(tmp_path / "b.zip", tsv_row(nhtsa_id="2", comm_date="20250412"))

    tsbs = load_tsbs([older, newer], crv_names, 2022)

    assert [t.nhtsa_id for t in tsbs] == ["2", "1"]


def test_malformed_rows_are_skipped_with_a_warning(tmp_path, crv_names, caplog):
    path = make_zip(tmp_path / "a.zip", tsv_row(), "10202870\tonly\tthree")

    assert len(load_tsbs([path], crv_names, 2022)) == 1
    assert "skipped 1 rows" in caplog.text


def test_matching_ignores_case_and_spaces(tmp_path, crv_names):
    path = make_zip(tmp_path / "a.zip", tsv_row(make="Honda ", model="cr-v"))

    assert len(load_tsbs([path], crv_names, 2022)) == 1


# --- the full fetch --------------------------------------------------------


def test_get_tsbs_downloads_each_period_file(fake_http, crv_names):
    http, api = fake_http(
        {
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": zip_bytes(tsv_row(nhtsa_id="1")),
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip": zip_bytes(
                tsv_row(nhtsa_id="2", comm_date="20250412")
            ),
        }
    )

    snapshot = get_tsbs(http, crv_names, 2022, today=lambda: date(2026, 12, 5))

    assert [t.nhtsa_id for t in snapshot.items] == ["2", "1"]
    assert len(api.requests) == 2


# --- the current period's file ---------------------------------------------

EARLY_2027 = date(2027, 1, 2)


def test_falls_back_to_last_years_name_early_in_the_year(fake_http, crv_names, caplog):
    """On 2 January 2027 NHTSA may still only have 2025-2026, not 2025-2027."""
    http, api = fake_http(
        {
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": zip_bytes(tsv_row(nhtsa_id="1")),
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip": zip_bytes(tsv_row(nhtsa_id="2")),
        }
    )

    snapshot = get_tsbs(http, crv_names, 2022, today=lambda: EARLY_2027)

    assert {t.nhtsa_id for t in snapshot.items} == {"1", "2"}
    assert [r.url.path.rsplit("/", 1)[-1] for r in api.requests] == [
        "TSBS_RECEIVED_2020-2024.zip",
        "TSBS_RECEIVED_2025-2027.zip",
        "TSBS_RECEIVED_2025-2026.zip",
    ]
    assert "using last year's name" in caplog.text


def test_missing_current_file_under_both_names_fails(fake_http, crv_names):
    http, _ = fake_http({"/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": zip_bytes(tsv_row())})

    with pytest.raises(FetchError, match="2025-2026"):
        get_tsbs(http, crv_names, 2022, today=lambda: EARLY_2027)


def test_a_period_starting_this_year_may_have_no_file_yet(fake_http, crv_names, caplog):
    http, _ = fake_http(
        {"/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2029.zip": zip_bytes(tsv_row(year="2029"))}
    )

    snapshot = get_tsbs(http, crv_names, 2029, today=lambda: date(2030, 1, 2))

    assert len(snapshot) == 1
    assert "no TSB file for 2030 yet" in caplog.text


def test_an_html_page_instead_of_a_zip_fails_without_falling_back(fake_http, crv_names):
    http, api = fake_http(
        {
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip": zip_bytes(tsv_row()),
            "/odi/ffdd/tsbs/TSBS_RECEIVED_2025-2026.zip": b"<html>maintenance</html>",
        }
    )

    with pytest.raises(FetchError, match="content check"):
        get_tsbs(http, crv_names, 2022, today=lambda: date(2026, 12, 5))
    assert len(api.requests) == 2


@pytest.mark.parametrize(
    ("sent", "kept"),
    [
        ("The passengerâ\x80\x99s seat", "The passenger’s seat"),
        ('"Service bulletin - Steering."', "Service bulletin - Steering."),
        ('"The ""EPS"" light comes on."', 'The "EPS" light comes on.'),
        ('Says "stop" and "go"', 'Says "stop" and "go"'),
        ('"EPS" light comes on.', '"EPS" light comes on.'),
        ("Café at 20° – fine", "Café at 20° – fine"),
    ],
)
def test_faults_in_the_summaries_are_undone(tmp_path, crv_names, sent, kept):
    [tsb] = load_tsbs([make_zip(tmp_path / "a.zip", tsv_row(summary=sent))], crv_names, 2022)

    assert tsb.summary == kept
