import sqlite3
from dataclasses import replace
from datetime import date

import pytest
from conftest import CAR_DATA, TROUBLE_CODES
from fakes import FakeEmbedder

from pitstop.core.car_data import Snapshot
from pitstop.core.models import Vehicle
from pitstop.core.sqlite_car_data import RECORDS
from pitstop.core.sqlite_store import SqliteStore
from pitstop.core.store import StoreError

CRV = "2022-honda-cr-v"
RAV4 = Vehicle("2021-toyota-rav4", 2021, "Toyota", "RAV4")


def build(path) -> SqliteStore:
    return SqliteStore.build(path, FakeEmbedder().info)


@pytest.mark.parametrize("kind", RECORDS)
def test_records_come_back_exactly_as_they_were_stored(data_path, kind):
    """Dates, lists, yes/no fields and empty ones included, each kind with its own date."""
    with SqliteStore.open(data_path) as store:
        loaded = getattr(store, kind)(CRV)

    assert loaded == getattr(CAR_DATA, kind)
    # 1 == True in Python, so comparing isn't enough to see that a yes/no field is still one.
    assert repr(loaded) == repr(getattr(CAR_DATA, kind))


@pytest.mark.parametrize("code", TROUBLE_CODES.items, ids=lambda code: code.code)
def test_trouble_codes_come_back_exactly_as_they_were_stored(data_path, code):
    with SqliteStore.open(data_path) as store:
        assert repr(store.trouble_code(code.code)) == repr(code)


def test_trouble_codes_can_be_typed_in_any_case(data_path):
    with SqliteStore.open(data_path) as store:
        assert store.trouble_code(" p0420 ").code == "P0420"
        assert store.trouble_code("P1456") is None


@pytest.mark.parametrize("kind", RECORDS)
def test_not_loaded_is_not_the_same_as_none_found(data_path, kind):
    """ "No recalls" is good news. "We never looked" isn't."""
    none_found = replace(CAR_DATA, **{kind: Snapshot(date(2026, 12, 5), ())})
    with build(data_path) as store:
        store.replace_vehicle(RAV4, [], [], [], [], car_data=none_found)
        assert getattr(store, kind)(RAV4.vehicle_id) == Snapshot(date(2026, 12, 5), ())

        store.replace_vehicle(RAV4, [], [], [], [])
        assert getattr(store, kind)(RAV4.vehicle_id) is None
        assert getattr(store, kind)("no-such-car") is None


def test_codes_that_were_never_loaded_are_an_error_and_not_an_unknown_code(store):
    with pytest.raises(StoreError, match="no trouble codes"):
        store.trouble_code("P0420")


def test_storing_a_car_again_replaces_only_its_own_data(data_path):
    fewer = replace(CAR_DATA, tsbs=Snapshot(date(2027, 1, 1), CAR_DATA.tsbs.items[:1]))
    with build(data_path) as store:
        store.replace_vehicle(RAV4, [], [], [], [], car_data=CAR_DATA)
        store.replace_vehicle(RAV4, [], [], [], [], car_data=fewer)

        assert store.tsbs(RAV4.vehicle_id) == fewer.tsbs
        assert store.recalls(RAV4.vehicle_id) == CAR_DATA.recalls
        assert store.tsbs(CRV) == CAR_DATA.tsbs
        assert store.trouble_code("P0420") == TROUBLE_CODES.items[0]


def test_loading_trouble_codes_again_replaces_them_and_keeps_the_cars(data_path):
    with build(data_path) as store:
        store.replace_trouble_codes(Snapshot(date(2027, 1, 1), TROUBLE_CODES.items[1:]))

        assert store.trouble_code("P0420") is None
        assert store.trouble_code("U0100")
        assert store.recalls(CRV) == CAR_DATA.recalls


def test_data_that_cannot_be_stored_leaves_the_old_data_in_place(data_path):
    broken = replace(CAR_DATA.variants.items[0], epa_id=None)
    bad = replace(CAR_DATA, variants=Snapshot(date(2027, 1, 1), (broken,)))
    with build(data_path) as store:
        with pytest.raises(sqlite3.IntegrityError):
            store.replace_vehicle(Vehicle(CRV, 2022, "Honda", "CR-V"), [], [], [], [], car_data=bad)

        assert store.recalls(CRV) == CAR_DATA.recalls
        assert store.variants(CRV) == CAR_DATA.variants
