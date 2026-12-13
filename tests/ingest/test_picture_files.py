"""Saving pictures once each, without mixing up those that only look alike."""

from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFont

from pitstop.ingest.picture_files import PictureFolder


def message(text: str, *, colour: str = "white") -> Image.Image:
    """A dashboard message screen."""
    image = Image.new("RGB", (180, 75), (20, 20, 20))
    ImageDraw.Draw(image).text((40, 30), text, fill=colour)
    return image


@pytest.fixture
def folder(tmp_path) -> PictureFolder:
    return PictureFolder(tmp_path, "Honda")


def files(tmp_path) -> set[str]:
    return {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.webp")}


def test_a_repeated_picture_is_saved_once(tmp_path, folder):
    first = folder.add(message("Hood Open"))
    again = folder.add(message("Hood Open", colour="#e0e0e0"))  # drawn a little differently

    assert first == again
    assert files(tmp_path) == {f"{first}.webp"}
    with Image.open(tmp_path / f"{first}.webp") as saved:
        assert (saved.format, saved.size) == ("WEBP", (180, 75))


def test_a_small_difference_makes_another_picture(tmp_path, folder):
    """One word, one letter or the colour can change what a warning means."""
    different = [
        message("Cruise Cancelled: Speed Too High"),
        message("Cannot Set Cruise: Speed Too High"),
        message("LKAS", colour="#c86400"),  # orange and green that are the same gray
        message("LKAS", colour="#00ca00"),
        message("Position P"),
        message("Position R"),
        Image.new("RGB", (40, 40), "gray"),
        Image.new("RGB", (80, 80), "gray"),  # a figure has one size
    ]

    assert len({folder.add(image) for image in different}) == len(different)
    assert len(files(tmp_path)) == len(different)


@pytest.mark.parametrize(("one", "other"), [("1", "7"), ("3", "8"), ("15 A", "20 A")])
def test_one_small_label_makes_a_large_drawing_another_picture(folder, one, other):
    """Such as the number beside a part, or a fuse's rating."""

    def drawing(label: str) -> Image.Image:
        image = Image.new("RGB", (1024, 700), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((50, 50, 970, 650), outline="black", width=4)
        draw.text((511, 353), label, fill="black", font=ImageFont.load_default(25))
        return image

    assert folder.add(drawing(one)) != folder.add(drawing(other))


def test_pictures_are_shared_with_the_brands_other_vehicles(tmp_path, folder):
    """The saved file is a little blurry, and must still be recognised."""
    stored = folder.add(message("Hood Open"))
    civic = PictureFolder(tmp_path, "Honda", in_use=[stored])
    toyota = PictureFolder(tmp_path, "Toyota", in_use=[stored])

    assert civic.add(message("Hood Open")) == stored
    own = toyota.add(message("Hood Open"))
    assert own.startswith("toyota/")
    assert files(tmp_path) == {f"{stored}.webp", f"{own}.webp"}


def test_only_the_brands_unused_files_are_deleted(tmp_path, folder):
    used, unused = folder.add(message("Hood Open")), folder.add(message("Shift To Park"))
    toyota = PictureFolder(tmp_path, "Toyota").add(message("Hood Open"))

    assert folder.remove_unused({used}) == 1
    assert files(tmp_path) == {f"{used}.webp", f"{toyota}.webp"}
    assert unused not in files(tmp_path)


def test_the_same_picture_gets_the_same_id_every_time(tmp_path):
    """So building again changes nothing, and notes about a picture still match it."""
    copy = BytesIO()
    message("Hood Open").save(copy, "PNG")

    first = PictureFolder(tmp_path / "a", "Mercedes-Benz").add(message("Hood Open"))
    second = PictureFolder(tmp_path / "b", "Mercedes-Benz").add(Image.open(copy))

    assert first == second
    assert first.startswith("mercedes-benz/")
