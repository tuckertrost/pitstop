"""Loads and checks the gold set: questions whose right answers are already known.

Each vehicle has one file, `evals/gold/{vehicle_id}.yaml`, a list of questions such as:

    - id: crv-001
      vehicle_id: 2022-honda-cr-v
      type: fact
      question: How much oil does it take?
      expected_pages: [649]
      answer_text: ["3.7 US qt"]
      key_facts:
        - 3.7 quarts when the filter is changed too

A search result is right if it's on an expected page and contains one of the `answer_text`
phrases. The page alone isn't enough: one page often covers several topics.

Questions about recalls, known issues, specs and trouble codes are answered by data that isn't in
the manual. They name the records a right answer comes from instead of pages, and only written
answers are scored on them:

    - id: crv-032
      vehicle_id: 2022-honda-cr-v
      type: recall
      question: Will Honda fix the fuel pump for free?
      expected_records: ["23V858000"]
      key_facts:
        - Dealers replace it for free

Practice questions, in `evals/practice/`, use the same format and checks.

`load_gold` checks the file by itself. `check_gold` then checks it against the stored manual,
because a question with a wrong page would count against search forever. The stored manual can't
show an error of a page or so where a chunk covers two pages; an integration test in
tests/evals/test_gold.py checks the pages in the manual itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from pitstop.core.car_data import Snapshot
from pitstop.core.models import Chunk, Figure
from pitstop.core.store import Store

MANUAL_TYPES = ("fact", "procedure", "warning_light", "image", "variant")
DATA_TYPES = ("recall", "known_issue", "spec", "trouble_code")
DECLINE_TYPES = ("unanswerable", "wrong_vehicle")  # nothing Pitstop has holds the answer
TYPES = MANUAL_TYPES + DATA_TYPES + DECLINE_TYPES

MANUAL_FIELDS = ("expected_pages", "answer_text", "key_facts")  # what each type must have
DATA_FIELDS = ("expected_records", "key_facts")
ANSWER_FIELDS = (*MANUAL_FIELDS, "expected_records", "expected_figures")
FIELDS = ("id", "vehicle_id", "type", "question", *ANSWER_FIELDS)


class GoldError(ValueError):
    """A gold set file is missing something or has a wrong value."""


class _Loader(yaml.SafeLoader):
    """Refuses a field written twice in one question. Plain YAML silently keeps the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [self.construct_object(key, deep=True) for key, _ in node.value]
        for key in keys:
            if keys.count(key) > 1:
                where = node.start_mark
                raise yaml.constructor.ConstructorError(None, None, f"{key!r} appears twice", where)
        return super().construct_mapping(node, deep)


@dataclass(frozen=True)
class GoldQuestion:
    """One question and what a right answer looks like."""

    id: str  # "crv-001"
    vehicle_id: str
    type: str  # one of TYPES
    question: str
    expected_pages: tuple[int, ...] = ()  # printed page numbers; any one of them is right
    answer_text: tuple[str, ...] = ()  # short phrases from the manual; any one is enough
    key_facts: tuple[str, ...] = ()  # what a written answer must say, for the M5 evals
    expected_figures: tuple[str, ...] = ()  # words from a right light's name, or from a message
    expected_records: tuple[str, ...] = ()  # IDs of the recalls and so on that have the answer

    @property
    def must_decline(self) -> bool:
        """True if the right answer is "the manual doesn't cover this"."""
        return self.type in DECLINE_TYPES

    @property
    def needs_data(self) -> bool:
        """True if the answer isn't in the manual but in recalls, specs and so on."""
        return self.type in DATA_TYPES

    def on_expected_page(self, chunk: Chunk) -> bool:
        """True if the chunk covers one of the expected pages."""
        if chunk.page_start is None:
            return False
        end = chunk.page_end or chunk.page_start
        return any(chunk.page_start <= page <= end for page in self.expected_pages)

    def is_answered_by(self, chunk: Chunk) -> bool:
        """True if the chunk is on an expected page and contains the answer."""
        return self.on_expected_page(chunk) and any(
            contains(chunk.text, phrase) for phrase in self.answer_text
        )

    def expects_figure(self, figure: Figure) -> bool:
        """True if this is the light or message the question is about.

        A name only counts for symbols. A light's row also has the messages that can come with
        it, and those have the light's name too. A message is known by the words on it. It can be
        on any page: where a light's row runs on to the next page, the light is printed there again.
        """
        return any(
            contains(figure.words, words)
            or (figure.kind == "symbol" and contains(figure.name, words))
            for words in self.expected_figures
        )


def contains(text: str, phrase: str) -> bool:
    """True if the text has this phrase, ignoring case and line breaks.

    Only whole words and numbers count: "5 A" isn't in "15 A" or "7.5 A".
    """
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    return bool(re.search(rf"(?<!\w)(?<!\d[.,]){words}(?!\w)(?![.,]\d)", text, flags=re.IGNORECASE))


def load_gold(path: Path) -> list[GoldQuestion]:
    """Read one vehicle's gold set, in file order. Raises GoldError naming what's wrong."""
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except FileNotFoundError:
        raise GoldError(f"{path} not found") from None
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise GoldError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise GoldError(f"{path} must be a non-empty list of questions")

    questions = [
        _parse(entry, f"{path.name} entry {index}", vehicle_id=path.stem)
        for index, entry in enumerate(data, start=1)
    ]
    for name, values in (
        ("id", [q.id for q in questions]),
        ("question", [q.question.casefold() for q in questions]),
    ):
        repeated = sorted({value for value in values if values.count(value) > 1})
        if repeated:
            raise GoldError(f"{path.name}: {name} {repeated[0]!r} appears more than once")
    return questions


def check_gold(questions: Sequence[GoldQuestion], store: Store) -> list[str]:
    """Compare the questions with the stored manual. Returns the problems found, if any.

    Every expected page must be covered by a chunk that has one of the question's `answer_text`
    phrases, and every phrase must be in a chunk that covers one of its pages. Expected figures
    must be on one of the pages too, and expected records in the data of that vehicle.
    """
    problems = []
    known = {vehicle.vehicle_id for vehicle in store.list_vehicles()}
    for question in questions:
        if question.vehicle_id not in known:
            problems.append(f"{question.id}: {question.vehicle_id} isn't in the database")
            continue
        chunks = {
            page: store.chunks_on_page(question.vehicle_id, page)
            for page in question.expected_pages
        }
        for page, on_page in chunks.items():
            if not on_page:
                problems.append(f"{question.id}: page {page} has no searchable text")
            elif not any(question.is_answered_by(chunk) for chunk in on_page):
                problems.append(f"{question.id}: page {page} has none of its answer_text")
        texts = [chunk.text for on_page in chunks.values() for chunk in on_page]
        missing = [p for p in question.answer_text if not any(contains(t, p) for t in texts)]
        if len(missing) < len(question.answer_text):  # if all are, the pages were reported above
            problems += [f"{question.id}: {p!r} isn't on any of its pages" for p in missing]
        figures = [f for page in chunks for f in store.figures_on_page(question.vehicle_id, page)]
        problems += [
            f"{question.id}: no light or message {words!r} is on its pages"
            for words in question.expected_figures
            if not any(
                replace(question, expected_figures=(words,)).expects_figure(f) for f in figures
            )
        ]
        records = _record_ids(store, question) if question.expected_records else set()
        problems += [
            f"{question.id}: no {question.type} record {record!r} in the database"
            for record in question.expected_records
            if record not in records
        ]
    return problems


def _record_ids(store: Store, question: GoldQuestion) -> set[str | None]:
    """The IDs that a question of this type can name."""

    def items(snapshot: Snapshot | None) -> tuple:
        return snapshot.items if snapshot else ()

    vehicle_id = question.vehicle_id
    if question.type == "recall":
        return {recall.campaign_id for recall in items(store.recalls(vehicle_id))}
    if question.type == "known_issue":
        return {tsb.document_id for tsb in items(store.tsbs(vehicle_id))}
    if question.type == "spec":
        rated = {rating.variant for rating in items(store.safety_ratings(vehicle_id))}
        return rated | {variant.epa_id for variant in items(store.variants(vehicle_id))}
    return {code for code in question.expected_records if store.trouble_code(code)}


def _parse(entry: object, where: str, *, vehicle_id: str) -> GoldQuestion:
    if not isinstance(entry, Mapping):
        raise GoldError(f"{where} must be a mapping of fields (key: value)")
    if isinstance(entry.get("id"), str):
        where = f"{where} ({entry['id']})"

    unknown = [str(key) for key in entry if key not in FIELDS]
    if unknown:
        raise GoldError(f"{where}: unknown field {unknown[0]!r}. Fields: {', '.join(FIELDS)}")

    question = GoldQuestion(
        id=_text(entry, "id", where),
        vehicle_id=_text(entry, "vehicle_id", where),
        type=_text(entry, "type", where),
        question=_text(entry, "question", where),
        expected_pages=_pages(entry, where),
        answer_text=_phrases(entry, "answer_text", where),
        key_facts=_phrases(entry, "key_facts", where),
        expected_figures=_phrases(entry, "expected_figures", where),
        expected_records=_phrases(entry, "expected_records", where),
    )
    if question.vehicle_id != vehicle_id:
        raise GoldError(f"{where}: 'vehicle_id' must match the file name, {vehicle_id!r}")
    if question.type not in TYPES:
        raise GoldError(f"{where}: 'type' must be one of: {', '.join(TYPES)}")
    needed, allowed = MANUAL_FIELDS, (*MANUAL_FIELDS, "expected_figures")
    if question.needs_data:
        needed = allowed = DATA_FIELDS
    elif question.must_decline:
        needed = allowed = ()
    for name in ANSWER_FIELDS:
        filled = bool(getattr(question, name))
        if filled and name not in allowed:
            raise GoldError(f"{where}: a {question.type!r} question can't have '{name}'")
        if not filled and name in needed:
            raise GoldError(f"{where}: missing or empty '{name}'")
    return question


def _text(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GoldError(f"{where}: missing or empty '{key}'")
    return value.strip()


def _pages(entry: Mapping[str, Any], where: str) -> tuple[int, ...]:
    value = entry.get("expected_pages", [])
    if not isinstance(value, list) or not all(type(page) is int and page > 0 for page in value):
        raise GoldError(f"{where}: 'expected_pages' must be a list of page numbers, like [594]")
    return tuple(value)


def _phrases(entry: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise GoldError(f"{where}: '{key}' must be a list of texts (put quotes around numbers)")
    return tuple(phrase.strip() for phrase in value)
