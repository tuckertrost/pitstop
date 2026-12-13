from datetime import date

import pytest

from pitstop.sources.nhtsa import (
    get_complaints,
    get_model_names,
    get_recalls,
    get_safety_ratings,
    parse_complaints,
    parse_recalls,
)
from pitstop.vehicles import SourceNames

RECALLS_PATH = "/recalls/recallsByVehicle"
COMPLAINTS_PATH = "/complaints/complaintsByVehicle"
RATINGS_LIST_PATH = "/SafetyRatings/modelyear/2022/make/HONDA/model/CR-V"


# --- recalls ---------------------------------------------------------------


def test_recalls_parse(load_fixture):
    recalls = parse_recalls(load_fixture("nhtsa/recalls_crv.json"))

    assert [r.campaign_id for r in recalls] == ["23V524000", "23V858000", "26V332000"]
    label = recalls[0]
    assert label.component == "EQUIPMENT:OTHER:LABELS"
    assert label.report_date == date(2023, 7, 27)  # API sends '27/07/2023', day first
    assert "certification label" in label.summary
    assert label.consequence and label.remedy
    assert not label.park_it


def test_get_recalls_queries_by_nhtsa_names(fake_http, load_fixture, crv_names):
    http, api = fake_http({RECALLS_PATH: load_fixture("nhtsa/recalls_crv.json")})

    snapshot = get_recalls(http, crv_names, 2022)

    assert len(snapshot) == 3
    assert snapshot.retrieved_on == date(2026, 12, 5)  # the fake client's fixed date
    params = api.requests[0].url.params
    assert (params["make"], params["model"], params["modelYear"]) == ("HONDA", "CR-V", "2022")


def test_no_recalls_gives_an_empty_snapshot(fake_http, crv_names):
    http, _ = fake_http({RECALLS_PATH: {"Count": 0, "Message": "ok", "results": []}})

    assert get_recalls(http, crv_names, 2022).items == ()


def test_recall_without_campaign_number_is_skipped():
    body = {"results": [{"Component": "BRAKES"}, {"NHTSACampaignNumber": "22V001000"}]}

    [recall] = parse_recalls(body)

    assert recall.campaign_id == "22V001000"
    assert recall.report_date is None
    assert recall.summary == ""


# --- complaints ------------------------------------------------------------


def test_complaints_parse(load_fixture):
    complaints = parse_complaints(load_fixture("nhtsa/complaints_crv.json"))

    assert len(complaints) == 4
    first = complaints[0]
    assert first.odi_id == "11781674"
    assert first.components == ("STEERING",)
    assert first.date_filed == date(2026, 12, 2)  # API sends '12/02/2026', month first
    fire = next(c for c in complaints if c.fire)
    assert fire.components == ("ELECTRICAL SYSTEM", "ENGINE", "FUEL/PROPULSION SYSTEM")


def test_complaint_component_names_containing_a_comma_stay_whole():
    body = {"results": [{"odiNumber": 1, "components": "FUEL SYSTEM, GASOLINE,ENGINE"}]}

    [complaint] = parse_complaints(body)

    assert complaint.components == ("FUEL SYSTEM, GASOLINE", "ENGINE")


def test_complaints_do_not_keep_the_vin():
    body = {"results": [{"odiNumber": 1, "vin": "2HKRW2H50NH", "components": "STEERING"}]}

    [complaint] = parse_complaints(body)

    assert not hasattr(complaint, "vin")


def test_unreadable_dates_become_none():
    body = {"results": [{"odiNumber": 1, "dateComplaintFiled": "yesterday"}]}

    [complaint] = parse_complaints(body)

    assert complaint.date_filed is None
    assert complaint.injuries == 0


def test_get_complaints(fake_http, load_fixture, crv_names):
    http, _ = fake_http({COMPLAINTS_PATH: load_fixture("nhtsa/complaints_crv.json")})

    assert len(get_complaints(http, crv_names, 2022)) == 4


# --- safety ratings --------------------------------------------------------


def test_safety_ratings_fetch_the_list_then_each_variant(fake_http, load_fixture, crv_names):
    http, api = fake_http(
        {
            RATINGS_LIST_PATH: load_fixture("nhtsa/ratings_list_crv.json"),
            "/SafetyRatings/VehicleId/16485": load_fixture("nhtsa/rating_16485.json"),
            "/SafetyRatings/VehicleId/16479": load_fixture("nhtsa/rating_16479.json"),
        }
    )

    snapshot = get_safety_ratings(http, crv_names, 2022)

    assert len(api.requests) == 3
    awd = next(r for r in snapshot.items if r.variant.endswith("AWD"))
    assert awd.nhtsa_vehicle_id == 16485
    assert awd.overall == "5"
    assert awd.rollover == "4"
    assert awd.rollover_risk == pytest.approx(0.164)
    assert {r.variant for r in snapshot.items} == {
        "2022 Honda CR-V SUV AWD",
        "2022 Honda CR-V SUV FWD",
    }


def test_no_rated_variants_makes_no_detail_calls(fake_http, crv_names):
    http, api = fake_http({RATINGS_LIST_PATH: {"Count": 0, "Results": []}})

    assert get_safety_ratings(http, crv_names, 2022).items == ()
    assert len(api.requests) == 1


def test_model_names_with_spaces_are_escaped_in_the_url(fake_http):
    names = SourceNames(
        "CHEVROLET", "SILVERADO 1500", "CHEVROLET", "SILVERADO", "Chevrolet", ("x",)
    )
    http, api = fake_http(
        {"/SafetyRatings/modelyear/2022/make/CHEVROLET/model/SILVERADO 1500": {"Results": []}}
    )

    get_safety_ratings(http, names, 2022)

    assert "SILVERADO%201500" in str(api.requests[0].url)


# --- model names -----------------------------------------------------------


def test_get_model_names_lists_each_model_once(fake_http, load_fixture):
    http, api = fake_http(
        {"/products/vehicle/models": load_fixture("nhtsa/models_honda_2022.json")}
    )

    models = get_model_names(http, "HONDA", 2022)

    assert "CR-V" in models and "CR-V HYBRID" in models
    assert len(models) == len(set(models))  # NHTSA lists CR-V twice
    params = api.requests[0].url.params
    assert (params["make"], params["modelYear"]) == ("HONDA", "2022")


def test_the_date_nhtsa_sends_when_it_has_none_is_not_kept():
    body = {"results": [{"odiNumber": 1, "dateOfIncident": "12/31/1969"}]}

    [complaint] = parse_complaints(body)

    assert complaint.incident_date is None
