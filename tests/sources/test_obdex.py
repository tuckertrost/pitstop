import logging
from pathlib import Path

import pytest

from pitstop.sources.http import FetchError
from pitstop.sources.obdex import (
    FILES,
    OBDEX_COMMIT,
    get_trouble_codes,
    load_trouble_codes,
    looks_like_yaml_list,
    parse_code,
)

SAMPLE = Path(__file__).parents[1] / "fixtures" / "obdex" / "sample.yaml"


def test_codes_load_with_english_text_only():
    codes = {c.code: c for c in load_trouble_codes([SAMPLE])}

    p0420 = codes["P0420"]
    assert p0420.title == "Catalyst System Efficiency Below Threshold Bank 1"
    assert p0420.description.startswith("The engine module checks")
    assert [c.label for c in p0420.causes] == [
        "Catalyst aged or poisoned (oil consumption, silicone, coolant)",
        "Rear oxygen sensor sluggish, dirty or unsuitable",
    ]
    assert p0420.causes[0].likelihood == "high"
    assert p0420.symptoms == (
        "Check engine light on, otherwise often no change in driving",
        "Emission test failed (higher HC, CO, NOx)",
    )
    assert p0420.related_codes == ("P0430", "P0421")
    assert p0420.check_engine_light is True


def test_repair_costs_are_not_kept():
    [p0420] = [c for c in load_trouble_codes([SAMPLE]) if c.code == "P0420"]

    assert not hasattr(p0420, "repair")


def test_entries_with_few_fields_still_load_and_codes_are_uppercased():
    codes = {c.code: c for c in load_trouble_codes([SAMPLE])}

    p0001 = codes["P0001"]
    assert p0001.causes == () and p0001.symptoms == ()
    assert p0001.description == ""
    assert p0001.check_engine_light is None


def test_bad_entries_are_skipped_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        codes = load_trouble_codes([SAMPLE])

    assert [c.code for c in codes] == ["P0001", "P0420"]  # sorted; P04 and German-only skipped
    assert "'P04'" in caplog.text
    assert "'P0300'" in caplog.text


def test_duplicate_codes_keep_the_first_entry(tmp_path, caplog):
    other = tmp_path / "other.yaml"
    other.write_text("- code: P0420\n  title: {en: A different title}\n")

    with caplog.at_level(logging.WARNING):
        codes = {c.code: c for c in load_trouble_codes([SAMPLE, other])}

    assert codes["P0420"].title.startswith("Catalyst")
    assert "duplicate code P0420" in caplog.text


def test_parse_code_rejects_non_mappings():
    assert parse_code("P0420") is None


def test_get_trouble_codes_downloads_every_file_from_the_pinned_commit(fake_http):
    prefix = f"/foerbsnavi/OBDex/{OBDEX_COMMIT}/data/generic/"
    routes = {prefix + name: b"[]\n" for name in FILES}
    routes[prefix + "P0xxx_enriched.yaml"] = SAMPLE.read_bytes()
    http, api = fake_http(routes)

    snapshot = get_trouble_codes(http)
    again = get_trouble_codes(http)

    assert [c.code for c in snapshot.items] == ["P0001", "P0420"]
    assert len(api.requests) == len(FILES)  # the second call used the downloaded files
    assert len(again) == 2


def test_looks_like_yaml_list(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("# header comment\n\n- code: P0420\n")
    html = tmp_path / "bad.yaml"
    html.write_text("<html><body>Rate limited</body></html>\n")

    assert looks_like_yaml_list(good)
    assert not looks_like_yaml_list(html)


def test_html_error_page_is_not_cached_as_codes(fake_http):
    prefix = f"/foerbsnavi/OBDex/{OBDEX_COMMIT}/data/generic/"
    routes = {prefix + name: b"[]\n" for name in FILES}
    routes[prefix + "P0xxx_enriched.yaml"] = b"<html>Too many requests</html>"
    http, _ = fake_http(routes)

    with pytest.raises(FetchError, match="content check"):
        get_trouble_codes(http)
