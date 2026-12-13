"""Saves pictures as small WebP files, once each however often they're printed.

A manual repeats its symbols and message screens, and cars of one brand share many. Those that
look the same share one file, `figures/{brand}/{code}.webp`, so each is also described once.

Two pictures are the same only if no part of one differs from the other by much. An average
over the whole picture, or a perceptual hash, can't tell apart two dashboard messages that
differ by a word. When in doubt, a picture gets its own file: a spare copy does no harm, but a
wrong match would show the wrong warning light.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image

QUALITY = 80  # of the WebP files, out of 100
GRID = 128  # pictures are compared as at least this many squares across and down
SQUARE = 4  # pixels: and no square is bigger than this, or one small label would be averaged away
# How much a square's shade may differ, out of 255. In the CR-V manual, pictures of the same
# size that show different things differ by at least 90.
MAX_DIFFERENCE = 75


def brand_folder(brand: str) -> str:
    """A brand's name as used in file names: "mercedes-benz"."""
    return re.sub(r"[^a-z0-9]+", "-", brand.lower()).strip("-")


class PictureFolder:
    """One brand's picture files. `in_use` are the figure IDs of the brand's other vehicles."""

    def __init__(self, root: Path, brand: str, in_use: Collection[str] = ()) -> None:
        self._root = root
        self._brand = brand_folder(brand)
        self._known: list[tuple[str, tuple[int, int], np.ndarray]] = []
        for figure_id in sorted(in_use):
            path = self._path(figure_id)
            if figure_id.startswith(f"{self._brand}/") and path.exists():
                with Image.open(path) as image:
                    self._remember(figure_id, image)

    def add(self, image: Image.Image) -> str:
        """Save a picture, unless it's here already. Returns its figure ID: "honda/3f9a1c04d2e7"."""
        shades = _shades(image)
        for figure_id, size, known in self._known:
            if size == image.size and _difference(known, shades) <= MAX_DIFFERENCE:
                return figure_id
        code = hashlib.sha256(f"{image.size}".encode() + image.tobytes()).hexdigest()[:12]
        figure_id = f"{self._brand}/{code}"
        path = self._path(figure_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, "WEBP", quality=QUALITY, method=6)
        self._remember(figure_id, image)
        return figure_id

    def remove_unused(self, in_use: Collection[str]) -> int:
        """Delete this brand's files that no vehicle uses any more. Returns how many."""
        unused = [
            path
            for path in (self._root / self._brand).glob("*.webp")
            if f"{self._brand}/{path.stem}" not in in_use
        ]
        for path in unused:
            path.unlink()
        return len(unused)

    def _path(self, figure_id: str) -> Path:
        return self._root / f"{figure_id}.webp"

    def _remember(self, figure_id: str, image: Image.Image) -> None:
        self._known.append((figure_id, image.size, _shades(image)))


def _shades(image: Image.Image) -> np.ndarray:
    """The average colour of each square of the grid. Colour counts: amber isn't green."""
    grid = tuple(max(GRID, ceil(pixels / SQUARE)) for pixels in image.size)
    return np.asarray(image.convert("RGB").resize(grid, Image.Resampling.BOX))


def _difference(a: np.ndarray, b: np.ndarray) -> int:
    """How much the two pictures differ in the square where they differ most."""
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
