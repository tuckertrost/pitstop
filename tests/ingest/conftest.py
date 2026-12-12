"""Fixtures for ingest tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from pdf_builder import Item, build_pdf


@pytest.fixture
def make_pdf(tmp_path) -> Callable[..., Path]:
    """Build a PDF in a temporary folder: make_pdf(pages, toc=..., name=...)."""

    def make(pages: Sequence[Sequence[Item]], *, toc=(), name: str = "manual.pdf") -> Path:
        return build_pdf(tmp_path / name, pages, toc=toc)

    return make
