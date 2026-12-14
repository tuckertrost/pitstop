import inspect
from dataclasses import replace
from datetime import date

import pytest
from conftest import CAR_DATA, FAKE_TODAY, TIRE_LIGHT, TIRE_MESSAGE, TROUBLE_CODES
from fakes import FakeEmbedder

from pitstop.core.car_data import Snapshot, Tsb
from pitstop.core.models import Chunk, Document, Vehicle
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import Store
from pitstop.core.tools import TOOLS, NoDataError, ToolError, Tools, _mentions
from pitstop.sources.vpic import parse_decoded_vin

CRV = "2022-honda-cr-v"
RAV4 = "2021-toyota-rav4"
EXAMPLE_VIN = "1M8GDM9AXKP042788"  # has a right check digit

LIGHT = replace(
    TIRE_LIGHT,
    name="Low Tire Pressure/TPMS Indicator",
    words="!",
    looks="A horseshoe with an exclamation point.",
)
MESSAGE = replace(TIRE_MESSAGE, words="Tire Pressures Low")


@pytest.fixture
def make_tools(tmp_path):
    """Tools for a CR-V with one page of manual, two pictures and one record of each kind."""
    opened = []

    def make(decode_vin=None, *, figures=(LIGHT, MESSAGE), **changes) -> Tools:
        embedder = FakeEmbedder()
        store = SqliteStore.build(tmp_path / "tools.db", embedder.info)
        opened.append(store)
        document = Document(f"{CRV}/owners-manual", CRV, "owners_manual")
        text = "Measure the tire pressure when the tire is cold."
        chunk = Chunk(
            TIRE_LIGHT.chunk_id, CRV, document.document_id, "Tires > Checking", 594, 595,
            "m.pdf", 596, "text", text, 10,
        )  # fmt: skip
        data = replace(CAR_DATA, **changes) if changes else CAR_DATA
        store.replace_vehicle(
            Vehicle(CRV, 2022, "Honda", "CR-V", {"vpic_make": "HONDA", "vpic_model": "CR-V"}),
            [document],
            [chunk],
            embedder.embed([text]),
            list(figures),
            {f.figure_id: embedder.embed([f.search_text])[0] for f in figures},
            data,
        )
        store.replace_vehicle(Vehicle(RAV4, 2021, "Toyota", "RAV4"), [], [], [])
        store.replace_trouble_codes(TROUBLE_CODES)
        for figure in figures:
            path = store.figures_dir / figure.storage_key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"picture of " + figure.figure_id.encode())
        return Tools(store, embedder, decode_vin or no_vins)

    yield make
    for store in opened:
        store.close()


def no_vins(vin):
    raise AssertionError("no VIN should be looked up here")


def decoder(result: dict):
    """A stand-in for vPIC that records what it was asked."""
    asked = []

    def decode(vin):
        asked.append(vin)
        return parse_decoded_vin(result)

    decode.asked = asked
    return decode


# --- all of them ----------------------------------------------------------------------------


def test_every_tool_explains_itself_to_the_model():
    for name in TOOLS:
        assert inspect.getdoc(getattr(Tools, name))
    public = [n for n, _ in inspect.getmembers(Tools, inspect.isfunction) if n[0] != "_"]
    assert sorted(public) == sorted(TOOLS)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search_manual", ["oil"]),
        ("get_figure", ["honda/a1b2c3"]),
        ("get_recalls", []),
        ("get_known_issues", []),
        ("get_specs", []),
    ],
)
def test_an_unknown_car_is_refused_and_the_known_ones_are_listed(make_tools, tool, args):
    with pytest.raises(ToolError, match="no vehicle_id '2020-kia-soul'(.|\n)*2022-honda-cr-v"):
        getattr(make_tools(), tool)("2020-kia-soul", *args)


@pytest.mark.parametrize(
    ("tool", "what"),
    [
        ("get_recalls", "recalls(.|\n)*nhtsa.gov/recalls"),
        ("get_known_issues", "complaints"),
        ("get_specs", "mileage"),
    ],
)
def test_data_that_was_never_loaded_is_an_error_and_not_good_news(make_tools, tool, what):
    with pytest.raises(NoDataError, match=f"no data on {what}"):
        getattr(make_tools(), tool)(RAV4)


# --- which car ------------------------------------------------------------------------------


def test_supported_cars_are_listed(make_tools):
    assert make_tools().list_supported_vehicles().text == (
        "Pitstop has data for:\n"
        "- 2021-toyota-rav4: 2021 Toyota RAV4, gas only\n"
        "- 2022-honda-cr-v: 2022 Honda CR-V, gas only"
    )


@pytest.mark.parametrize("model", ["CR-V", "crv", "CR V", "Honda CR-V"])
def test_a_car_is_found_however_its_name_is_written(make_tools, model):
    text = make_tools().identify_vehicle(year=2022, make="honda", model=model).text

    assert "Supported. vehicle_id: 2022-honda-cr-v" in text
    assert "1.5L 4-cyl turbo All-Wheel Drive" in text


@pytest.mark.parametrize(
    ("year", "make", "model"),
    [
        (2021, "Honda", "CR-V"),
        (2022, "Honda", "CR-V Hybrid"),
        (2022, "Honda", "Civic"),
        (2022, "Toyota", "CR-V"),
    ],
)
def test_a_car_that_is_only_similar_is_not_supported(make_tools, year, make, model):
    text = make_tools().identify_vehicle(year=year, make=make, model=model).text

    assert text.startswith(f"Not supported: {year} {make} {model}.")
    assert "Don't answer from another car's data" in text


@pytest.mark.parametrize("given", [{}, {"year": 2022, "make": "Honda"}, {"vin": " "}])
def test_too_little_to_identify_a_car_is_explained(make_tools, given):
    with pytest.raises(ToolError, match="Give a VIN, or the year, the make and the model"):
        make_tools().identify_vehicle(**given)


def test_a_vin_is_identified_without_sending_its_serial_number(make_tools, load_fixture):
    decode = decoder(load_fixture("vpic/decode_crv_partial.json")["Results"][0])

    text = make_tools(decode).identify_vehicle(vin=EXAMPLE_VIN).text

    assert decode.asked == ["1M8GDM9A*KP"]
    assert "vehicle_id: 2022-honda-cr-v" in text
    assert "From the VIN: EX-L, 1.5L I4 turbo, all-wheel or four-wheel drive." in text
    assert "042788" not in text


def test_the_hybrid_does_not_get_the_gas_cars_manual(make_tools, load_fixture):
    """vPIC calls both a CR-V, but they have different engines, fluids and manuals."""
    decode = decoder(load_fixture("vpic/decode_crv_hybrid.json")["Results"][0])

    text = make_tools(decode).identify_vehicle(vin="5J6RT6H9*NL").text

    assert text.startswith("Not supported: 2022 HONDA CR-V (hybrid), TOURING")
    assert "vehicle_id:" not in text


@pytest.mark.parametrize("vin", ["5J6RW", EXAMPLE_VIN[:-1] + "9"])
def test_a_mistyped_vin_is_not_looked_up(make_tools, vin):
    with pytest.raises(ToolError, match="Ask the owner to check it"):
        make_tools().identify_vehicle(vin=vin)


@pytest.mark.parametrize("fixture", ["decode_no_detail", "decode_crv_partial"])
def test_a_vin_that_cannot_be_decoded_is_explained(make_tools, load_fixture, fixture):
    """vPIC can name a car and still report an error in the VIN, so it may be another car."""
    decode = decoder(load_fixture(f"vpic/{fixture}.json")["Results"][0] | {"ErrorCode": "6,4"})

    with pytest.raises(ToolError, match="couldn't be decoded"):
        make_tools(decode).identify_vehicle(vin=EXAMPLE_VIN)


# --- the manual -----------------------------------------------------------------------------


def test_passages_come_with_their_pages_and_pictures(make_tools):
    result = make_tools().search_manual(CRV, "tire pressure")

    assert result.text == (
        "From the owner's manual of the 2022 Honda CR-V:\n\n"
        "(owner's manual p. 594-595) Tires > Checking\n"
        "Measure the tire pressure when the tire is cold.\n"
        "Pictures: honda/a1b2c3 (Low Tire Pressure/TPMS Indicator: A horseshoe with an "
        "exclamation point.), "
        'honda/d4e5f6 (message "Tire Pressures Low")'
    )
    assert [r.chunk.page_start for r in result.chunks] == [594]
    assert [f.figure_id for f in result.figures] == ["honda/a1b2c3", "honda/d4e5f6"]


def test_each_passage_lists_only_its_own_pictures(store):
    text = Tools(store, FakeEmbedder(), no_vins).search_manual(CRV, "tire fuse oil").text

    with_pictures = [p for p in text.split("\n\n") if "Pictures:" in p]
    assert len(text.split("\n\n")) > 1
    assert len(with_pictures) == 1 and "p. 594" in with_pictures[0]


def test_the_owners_words_are_searched_too(store):
    embedder = FakeEmbedder()

    Tools(store, embedder, no_vins).search_manual(CRV, "tire pressure", "Are my tires flat?")

    assert embedder.texts == ["tire pressure", "Are my tires flat?"]


def test_lights_and_messages_come_with_their_looks(make_tools):
    tools = make_tools(figures=(LIGHT, replace(MESSAGE, looks="A coffee cup.")))

    text = tools.search_manual(CRV, "tire pressure").text

    assert "Indicator: A horseshoe" in text
    assert '(message "Tire Pressures Low": A coffee cup.)' in text


def test_a_searched_word_that_is_in_no_passage_is_pointed_out(make_tools):
    """The torque of a wheel nut was given for a "wheel bearing nut"."""

    def note(question: str) -> str:
        last = make_tools().search_manual(CRV, question).text.split("\n\n")[-1]
        return last if last.startswith("None of these") else ""

    assert "mentions: rotor. If" in note("tire rotor pressure")
    assert note("tires pressures") == ""
    assert note("orange tire") == ""  # the manual is printed in gray
    assert note("horseshoe tire") == ""  # how a picture looks counts too
    assert note("something horrible happened yesterday near some tire shop") == ""


def test_an_empty_question_is_refused(make_tools):
    with pytest.raises(ToolError, match="question is empty"):
        make_tools().search_manual(CRV, "  ")


def test_a_car_without_a_manual_finds_nothing(make_tools):
    result = make_tools().search_manual(RAV4, "tire pressure")

    assert result.text.startswith("Nothing found.")
    assert result.chunks == ()


@pytest.mark.parametrize("asked", ["honda/a1b2c3", "low tire pressure", "Tire pressure light"])
def test_a_light_is_found_by_its_id_or_name(make_tools, asked):
    result = make_tools().get_figure(CRV, asked)

    assert "(owner's manual p. 594) Low Tire Pressure/TPMS Indicator, figure ID honda/a1b2c3" in (
        result.text
    )
    assert "What it looks like: A horseshoe with an exclamation point." in result.text
    assert result.image == b"picture of honda/a1b2c3"
    assert [f.figure_id for f in result.figures] == ["honda/a1b2c3"]


def test_other_pictures_with_the_name_are_offered(make_tools):
    tools = make_tools()

    by_name = tools.get_figure(CRV, "tire pressure light").text
    assert 'Others with that name: honda/d4e5f6 (message "Tire Pressures Low")' in by_name
    assert "Others" not in tools.get_figure(CRV, "honda/a1b2c3").text


def test_what_owners_call_a_light_is_not_mixed_up_with_a_message(make_tools):
    """The check engine light isn't the message about the engine's oil."""
    oil = replace(MESSAGE, figure_id="honda/0f0f0f", words="Check Engine Oil Level")
    tools = make_tools(figures=(LIGHT, oil))

    assert "honda/0f0f0f" in tools.get_figure(CRV, "check engine oil level").text
    for name in ("check engine light", "warning light", "horseshoe"):
        with pytest.raises(ToolError, match="no picture called .* Use search_manual"):
            tools.get_figure(CRV, name)


def test_a_picture_of_another_car_is_not_given(make_tools):
    with pytest.raises(ToolError, match="no picture called"):
        make_tools().get_figure(RAV4, "honda/a1b2c3")


# --- recalls --------------------------------------------------------------------------------


def test_recalls_say_what_to_do_and_to_check_the_vin(make_tools):
    result = make_tools().get_recalls(CRV)

    assert "NHTSA lists 1 recall for the 2022 Honda CR-V, as of 2026-12-05." in result.text
    assert "[recall 23V858000] FUEL SYSTEM, GASOLINE:DELIVERY:FUEL PUMP (2023-12-18)" in result.text
    assert "Risk: The engine can stall." in result.text
    assert "Repair: Dealers will replace it, free of charge." in result.text
    assert "check their VIN at nhtsa.gov/recalls" in result.text
    assert result.records == ("23V858000",)


@pytest.mark.parametrize(
    ("field", "warning"),
    [
        ("park_it", "DO NOT DRIVE"),
        ("park_outside", "FIRE RISK"),
        ("over_the_air", "software update"),
    ],
)
def test_urgent_recalls_stand_out(make_tools, field, warning):
    flags = dict.fromkeys(("park_it", "park_outside", "over_the_air"), False)
    recall = replace(CAR_DATA.recalls.items[0], **flags)

    def text(recall) -> str:
        return make_tools(recalls=Snapshot(FAKE_TODAY, (recall,))).get_recalls(CRV).text

    assert warning not in text(recall)
    assert warning in text(replace(recall, **{field: True}))


def test_no_recalls_still_says_to_check_the_vin(make_tools):
    result = make_tools(recalls=Snapshot(FAKE_TODAY, ())).get_recalls(CRV)

    assert "NHTSA lists no recalls for the 2022 Honda CR-V" in result.text
    assert "check their VIN" in result.text


# --- known issues ---------------------------------------------------------------------------


def complaints(*summaries, components=("STEERING",)):
    one = CAR_DATA.complaints.items[0]
    return Snapshot(
        FAKE_TODAY,
        tuple(
            replace(one, odi_id=str(n), summary=summary, components=components, crash=n == 0)
            for n, summary in enumerate(summaries)
        ),
    )


def bulletins(*rows):
    return Snapshot(
        FAKE_TODAY,
        tuple(
            Tsb(str(n), number, "Service Bulletin", date(2024, 1, 1), (), summary)
            for n, (number, summary) in enumerate(rows)
        ),
    )


def test_an_overview_counts_complaints_by_part(make_tools):
    result = make_tools().get_known_issues(CRV)

    assert "sent NHTSA 1 complaints, as of 2026-12-04. 1 report a crash and 0 a fire" in result.text
    assert "STEERING 1, FUEL SYSTEM, GASOLINE 1." in result.text
    assert "- [bulletin A24-011] (2024-03-01) Newer." in result.text
    assert "aren't verified" in result.text
    assert result.records == ("A24-011", "NHTSA 1")  # the second has no number of its own


def test_complaints_about_a_problem_are_counted_in_any_form_of_its_words(make_tools):
    told = complaints("It sticks.", "Sticky at speed!", "The wheel is stuck.", "Loud brakes.")

    text = make_tools(complaints=told).get_known_issues(CRV, "the steering is sticking").text

    assert "Complaints that mention steering and sticking: 2 of 4." in text
    assert "Each word by itself: steering 4, sticking 2." in text
    assert '- An owner wrote (2026-12-02): "It sticks."' in text
    assert "Loud brakes" not in text


def test_bulletins_about_a_problem_come_best_first_without_weak_matches(make_tools):
    sent = bulletins(
        ("A1", "Loss of power."),
        ("A2", "Coolant loss."),
        ("A3", "Overheating and coolant loss."),
        ("A4", "Brake noise."),
    )

    result = make_tools(tsbs=sent).get_known_issues(CRV, "losing coolant overheating")

    assert result.records == ("A3", "A2")
    nothing = make_tools(tsbs=sent).get_known_issues(CRV, "paint")
    assert nothing.records == ()
    assert "best match first: none." in nothing.text
    assert "try another word" in nothing.text
    assert "try another word" not in result.text
    assert "Complaints that mention paint: 0 of 1." in nothing.text


def test_the_air_conditioning_is_found_by_its_short_name(make_tools):
    sent = bulletins(("A1", "The A/C compressor may leak."), ("A2", "Vitamin C."))

    for problem in ("ac not cold", "A/C"):
        assert make_tools(tsbs=sent).get_known_issues(CRV, problem).records == ("A1",)


def test_a_bulletin_sent_again_is_listed_once(make_tools):
    sent = bulletins(
        ("A1", "Newest text."),
        ("A1", "Older text."),
        ("B2", "Newest  TEXT."),
        ("C3", "Older text."),
        ("D4", "Another."),
    )

    assert make_tools(tsbs=sent).get_known_issues(CRV).records == ("A1", "D4")


def test_long_lists_are_cut_short(make_tools):
    many = bulletins(*((f"A{n}", f"Oil leak {n}.") for n in range(30)))
    told = complaints(*("Oil " + "long " * 100 for _ in range(9)))
    tools = make_tools(tsbs=many, complaints=told)

    assert len(tools.get_known_issues(CRV).records) == 12
    about = tools.get_known_issues(CRV, "oil")
    assert len(about.records) == 6
    assert about.text.count("An owner wrote") == 3
    assert max(map(len, about.text.splitlines())) < 350


# --- specs and codes ------------------------------------------------------------------------


def test_specs_have_mileage_and_crash_tests(make_tools):
    result = make_tools().get_specs(CRV)

    assert "- CR-V AWD: 27 city, 32 highway, 29 combined MPG. 1.5L 4-cyl turbo" in result.text
    assert "AWD: overall 5, front crash 5, side crash 5, rollover 4." in result.text
    assert result.records == ("44434", "2022 Honda CR-V SUV AWD")


def test_missing_specs_are_not_shown_as_numbers(make_tools):
    [rating] = CAR_DATA.safety_ratings.items
    [variant] = CAR_DATA.variants.items
    unrated = replace(rating, overall=None, rollover="Not Rated")
    electric = replace(variant, fuel_type="Electricity", transmission=None)
    tools = make_tools(
        safety_ratings=Snapshot(FAKE_TODAY, (unrated,)), variants=Snapshot(FAKE_TODAY, (electric,))
    )

    text = tools.get_specs(CRV).text
    assert "overall not rated, front crash 5, side crash 5, rollover not rated." in text
    assert "29 combined MPGe." in text
    assert "None" not in text

    nothing = make_tools(safety_ratings=Snapshot(FAKE_TODAY, ()), variants=Snapshot(FAKE_TODAY, ()))
    assert "- none listed" in nothing.get_specs(CRV).text
    assert "- not rated by NHTSA" in nothing.get_specs(CRV).text


def test_what_a_source_leaves_out_is_unknown(make_tools):
    def without(kind: str, **changes) -> Snapshot:
        return Snapshot(FAKE_TODAY, (replace(getattr(CAR_DATA, kind).items[0], **changes),))

    tools = make_tools(
        recalls=without("recalls", report_date=None),
        complaints=without("complaints", date_filed=None),
        tsbs=without("tsbs", communication_date=None),
        variants=without("variants", city_mpg=None, highway_mpg=None, combined_mpg=None),
    )
    word = CAR_DATA.complaints.items[0].summary.split()[-1]

    assert "(unknown)\n" in tools.get_recalls(CRV).text
    assert "unknown city, unknown highway, unknown combined MPG." in tools.get_specs(CRV).text
    issues = tools.get_known_issues(CRV, word).text
    assert "An owner wrote (unknown)" in issues
    assert "] (unknown) " in tools.get_known_issues(CRV).text


@pytest.mark.parametrize(
    ("word", "text"),
    [
        ("batteries", "Replace the battery."),
        ("slipping", "The belt slips."),
        ("stopped", "It won't stop."),
        ("filling", "Fill the tank."),
        ("adding", "Add oil."),
        ("brakes", "The brake squeals while braking."),
    ],
)
def test_a_word_is_found_in_another_form(word, text):
    assert _mentions([word], text) == 1


def test_a_trouble_code_is_explained(make_tools):
    result = make_tools().lookup_trouble_code(" p-0420")

    assert "[code P0420] Catalyst System Efficiency Below Threshold" in result.text
    assert "Worn converter (high); Exhaust leak (unknown)." in result.text
    assert "It turns on the check engine light." in result.text
    assert "not a diagnosis" in result.text
    assert result.records == ("P0420",)
    assert "None" not in make_tools().lookup_trouble_code("U0100").text


@pytest.mark.parametrize(("code", "why"), [("P1456", "maker's own"), ("P0999", "isn't among")])
def test_an_unknown_code_is_not_guessed_at(make_tools, code, why):
    result = make_tools().lookup_trouble_code(code)

    assert result.text.startswith(f"{code} not found.")
    assert why in result.text
    assert "Don't guess" in result.text
    assert result.records == ()


@pytest.mark.parametrize("code", ["", "check engine", "P042", "P0420 P0430", "X0420"])
def test_something_that_is_not_a_code_is_refused(make_tools, code):
    with pytest.raises(ToolError, match="isn't a trouble code"):
        make_tools().lookup_trouble_code(code)


def test_the_tools_only_need_what_every_store_has():
    """So a Postgres store can take SQLite's place without changing the tools."""
    source = inspect.getsource(Tools)
    used = {part.split("(")[0] for part in source.split("self._store.")[1:]}

    assert used <= {name for name in dir(Store) if name[0] != "_"}
