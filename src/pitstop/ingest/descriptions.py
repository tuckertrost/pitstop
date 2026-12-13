"""What each warning light and dashboard message looks like, in words a driver could search for.

Owners ask about "the light that looks like a horseshoe", but the manual only prints the picture.
And a message such as "Shift To Park" is part of its picture, so the manual's text doesn't have
those words at all. So each picture gets a description: the words in it, and how it looks.

A vision model drafts them, and it makes mistakes: it has read words that aren't there. So the
drafts go in a file that is kept in Git, `descriptions/{brand}.yaml`, with `checked: false`.
Someone compares each one with its picture, corrects it and sets `checked: true`. Only checked
ones are stored, so a wrong one can't reach an answer.

Colours are left out, because manuals are often printed in gray. The file has no sentences from the
manual, because the repository is public. The page that `describe` writes shows those.
"""

from __future__ import annotations

import re
from base64 import b64encode
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from html import escape
from io import BytesIO
from pathlib import Path

import httpx
import yaml
from PIL import Image, ImageOps

from pitstop.core.models import Figure

PROMPT = """\
This picture is from a car owner's manual. It shows a warning light or a message screen from the \
car's dashboard. Beside it, the manual says: "{name}"

Answer in exactly two lines:
WORDS: copy the words or letters in the picture exactly, or write "none" if there aren't any. If \
the same words appear twice, copy them once. Leave out the manual's own labels, such as "U.S.", \
"Canada" or "(Red)".
LOOKS: one sentence on what is drawn apart from the words: its shapes, and what everyday things \
they look like to someone who doesn't know the symbol. Write "none" if there is nothing but words.

Use plain words. Don't mention colors or brightness. Don't say what the light or message means."""

ANSWER = re.compile(r"^\W*WORDS\W*:\s*(.*?)\s*^\W*LOOKS\W*:\s*(.*)$", re.S | re.M | re.I)
MAX_NAME = 200  # characters of the table row's text that the model is shown
MODEL_WIDTH = 900  # pixels: small pictures are enlarged to about this for the model
TIMEOUT = 600.0  # seconds: a local model can take a while to load

HEADER = """\
# What the pictures in this brand's manuals look like. `pitstop-ingest describe` adds drafts by a
# vision model. Compare each with its picture, correct it, and set `checked: true`. Only checked
# ones are used. See src/pitstop/ingest/descriptions.py.
#
# words: the words on the light or screen, copied exactly, with " / " between two messages. Leave
# out the manual's own labels, such as "U.S." or "(Amber)".
# looks: what is drawn, without colours. Leave it empty if the picture is too blurry to tell.

"""

Describe = Callable[[Image.Image, str], tuple[str, str]]  # (picture, its name) -> (words, looks)


class DescriptionError(ValueError):
    """The description file has a mistake, or the vision model can't be used."""


@dataclass(frozen=True)
class Description:
    figure: str  # its figure ID, "honda/3f9a1c04d2e7"
    printed: str  # where to find it: "2022-honda-cr-v p. 91"
    words: str = ""
    looks: str = ""
    checked: bool = False


def to_describe(figures: Iterable[Figure]) -> list[Figure]:
    """The pictures that need a description, each once: symbols, and the messages beside them.

    A message is any picture in a table on a page with symbols. Its row's name isn't compared
    with the symbol's, because a tall row can give the two different names.
    """
    figures = list(figures)
    pages = {(f.source_file, f.source_page) for f in figures if f.kind == "symbol"}
    first: dict[str, Figure] = {}
    for figure in figures:
        if figure.name and (figure.source_file, figure.source_page) in pages:
            first.setdefault(figure.figure_id, figure)
    return list(first.values())


def load_descriptions(path: Path) -> dict[str, Description]:
    """Read a brand's file, by figure ID. Empty if there's no file yet."""
    if not path.exists():
        return {}
    try:
        entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise DescriptionError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(entries, list):
        raise DescriptionError(f"{path} must be a list of descriptions")
    found: dict[str, Description] = {}
    for number, entry in enumerate(entries, start=1):
        where = f"{path.name} entry {number}"
        try:
            description = Description(**entry)
        except TypeError as exc:
            raise DescriptionError(f"{where}: {exc}") from None
        texts = {k: v for k, v in asdict(description).items() if k != "checked"}
        if wrong := [key for key, value in texts.items() if not isinstance(value, str)]:
            raise DescriptionError(f"{where}: put quotes around '{wrong[0]}'")
        where = f"{where} ({description.figure})"
        if type(description.checked) is not bool:
            raise DescriptionError(f"{where}: 'checked' must be true or false")
        if description.checked and not (description.words.strip() or description.looks.strip()):
            raise DescriptionError(f"{where}: it's checked, but has no 'words' or 'looks'")
        if description.figure in found:
            raise DescriptionError(f"{where}: this figure is described twice")
        found[description.figure] = description
    return found


def lost_descriptions(
    descriptions: Iterable[Description], figures: Iterable[Figure], vehicle_id: str
) -> list[Description]:
    """This vehicle's checked descriptions whose picture isn't one of its `figures` any more.

    A picture's ID can change: a new version of PyMuPDF may draw it differently, or another
    vehicle's copy may be stored first. Then its description has to be moved to the new ID.
    """
    stored = {figure.figure_id for figure in figures}
    return [
        description
        for description in descriptions
        if description.checked
        and description.printed.split(" ")[0] == vehicle_id
        and description.figure not in stored
    ]


def add_drafts(
    path: Path, figures: Sequence[Figure], picture: Callable[[str], bytes], describe: Describe
) -> int:
    """Draft a description of each figure that has none, at the end of the file. Returns how many.

    Each is written as soon as it's ready, so stopping halfway loses nothing.
    """
    known = load_descriptions(path)
    missing = [figure for figure in figures if figure.figure_id not in known]
    for figure in missing:
        with Image.open(BytesIO(picture(figure.figure_id))) as image:
            words, looks = describe(image, figure.name)
        page = f"p. {figure.page}" if figure.page else f"PDF p. {figure.source_page}"
        draft = Description(figure.figure_id, f"{figure.vehicle_id} {page}", words, looks)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump([asdict(draft)], sort_keys=False, allow_unicode=True, width=96)
        start = HEADER
        if path.exists():  # some editors leave out the newline at the end
            start = "" if path.read_text(encoding="utf-8").endswith("\n") else "\n"
        with path.open("a", encoding="utf-8") as file:
            file.write(f"{start}{text}\n")
    return len(missing)


# --- the vision model -----------------------------------------------------------------------


def vision_model(base_url: str, model: str, client: httpx.Client | None = None) -> Describe:
    """Describe pictures with a model behind an OpenAI-style API, such as a local Ollama."""
    client = client or httpx.Client(timeout=TIMEOUT)

    def describe(image: Image.Image, name: str) -> tuple[str, str]:
        data = b64encode(_for_model(image)).decode()
        content = [
            {"type": "text", "text": PROMPT.format(name=name[:MAX_NAME])},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
        ]
        request = {
            "model": model,
            "temperature": 0,
            "seed": 1,
            "messages": [{"role": "user", "content": content}],
        }
        try:
            response = client.post(f"{base_url.rstrip('/')}/chat/completions", json=request)
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            if not isinstance(answer, str):
                raise TypeError(f"the answer is {answer!r}")
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as exc:
            raise DescriptionError(
                f"the vision model {model} at {base_url} gave no answer ({exc!r}). Is Ollama "
                "running, and is the model downloaded?"
            ) from exc
        return parse_answer(answer)

    return describe


def parse_answer(answer: str) -> tuple[str, str]:
    """The words and looks in the model's answer. One in another form is kept as looks."""
    match = ANSWER.search(answer)
    if not match:
        return "", " ".join(answer.split())
    return _plain(match[1]), _plain(match[2])


def _plain(text: str) -> str:
    text = " ".join(text.split()).strip("*\"' ")
    return "" if text.lower().rstrip(".") == "none" else text


def _for_model(image: Image.Image) -> bytes:
    """A dark screen as dark words on white, and larger. The model misreads dim, small text."""
    gray = ImageOps.autocontrast(image.convert("L"), cutoff=1)
    histogram = gray.histogram()
    if sum(histogram[:128]) > sum(histogram[128:]):
        gray = ImageOps.invert(gray)
    times = max(1, round(MODEL_WIDTH / gray.width))
    gray = gray.resize((gray.width * times, gray.height * times), Image.Resampling.LANCZOS)
    file = BytesIO()
    gray.save(file, "PNG")
    return file.getvalue()


# --- a page to check them on ----------------------------------------------------------------

STYLE = """
body { font: 15px system-ui, sans-serif; margin: 24px auto; max-width: 900px; color: #222;
  background: #fff }
article { display: flex; gap: 20px; padding: 14px 0; border-top: 1px solid #ddd }
.picture { flex: 0 0 240px } img { max-width: 240px; max-height: 180px }
p { margin: 0 0 6px } .name { color: #666; font-size: 13px }
.draft { background: #fff3d6 }
"""


def description_report(
    figures: Sequence[Figure],
    descriptions: dict[str, Description],
    picture: Callable[[str], bytes],
    vehicle_id: str,
) -> str:
    """One web page with each picture beside its description. Unchecked ones are highlighted."""
    entries = []
    for figure in figures:
        found = descriptions.get(figure.figure_id)
        data = b64encode(picture(figure.figure_id)).decode()
        state = "" if found and found.checked else ' class="draft"'
        page = f"p. {figure.page}" if figure.page else f"PDF p. {figure.source_page}"
        words = f"“{escape(found.words)}”" if found and found.words else "no words"
        looks = escape(found.looks) if found and found.looks else "not described"
        entries.append(
            f'<article{state}><div class="picture">'
            f'<img src="data:image/webp;base64,{data}" alt="" loading="lazy"></div><div>'
            f"<p><b>Words:</b> {words}</p><p><b>Looks:</b> {looks}</p>"
            f'<p class="name">{escape(page)}: {escape(figure.name)}</p>'
            f'<p class="name">{escape(figure.figure_id)}</p></div></article>'
        )
    title = f"Descriptions: {escape(vehicle_id)}"
    return "\n".join(
        [
            "<!doctype html>",
            f'<html lang="en"><meta charset="utf-8"><title>{title}</title>',
            f"<style>{STYLE}</style><h1>{title}</h1>",
            f"<p>{len(figures)} pictures. The ones that nobody has checked yet are yellow.</p>",
            *entries,
            "</html>",
            "",
        ]
    )
