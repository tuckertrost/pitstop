import io

import pytest
from pdf_builder import Text, manual_page

from pitstop.ingest.cli import main


def test_inspect_prints_the_report(make_pdf):
    path = make_pdf([manual_page(1, Text(37, 60, "Hello")), manual_page(2)])
    out = io.StringIO()

    assert main(["inspect", str(path)], out=out) == 0
    assert "Pages: 2" in out.getvalue()


def test_inspect_of_a_missing_file_fails_with_a_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["inspect", str(tmp_path / "nope.pdf")])

    assert exit_info.value.code == 2
    assert "not found" in capsys.readouterr().err


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 2
