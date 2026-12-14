"""The eight lookups a language model can use to answer questions about a car.

The chat, the demo and the MCP server all offer the same tools, the methods of `Tools`. Their
docstrings are written for the model: it reads them to pick a tool, and to know how to use and
cite what comes back.

A `ToolResult` has the text the model reads, and what that text was made from, so an app can list
its sources and the evals can check them. A `ToolError` is a message for the model too: what was
wrong with the call, and what to do instead.

Data that was never loaded is always an error and never an empty result, so the model can't
report "no recalls" for a car whose recalls weren't checked.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from textwrap import shorten

from pitstop.core.car_data import Complaint, Snapshot, Tsb, Variant
from pitstop.core.embedding import Embedder
from pitstop.core.models import Figure, ScoredChunk, Vehicle
from pitstop.core.search import search_manual
from pitstop.core.store import Store
from pitstop.core.vin import DecodedVin, InvalidVinError, without_serial

TOOLS = (
    "list_supported_vehicles",
    "identify_vehicle",
    "search_manual",
    "get_figure",
    "get_recalls",
    "get_known_issues",
    "get_specs",
    "lookup_trouble_code",
)

CHECK_VIN = (
    "This list is for the model, not for one car. Always tell the owner to check their VIN at "
    "nhtsa.gov/recalls, which shows whether their car is included and still needs the repair."
)
NOT_VERIFIED = (
    "Complaints are owners' own reports and aren't verified. A service bulletin tells dealers how "
    "to find or fix a problem. It isn't a recall, so don't promise a free repair. Owners can be "
    "wrong about recalls: only get_recalls says which ones cover this car."
)
GENERIC_CODES = (
    "This is the general meaning, the same for every make. The causes are likely ones, not a "
    "diagnosis of this car."
)

MAX_PARTS = 8  # parts of the car listed with their number of complaints
MAX_BULLETINS = 6  # when asked about one problem
MAX_BULLETINS_IN_OVERVIEW = 12
MAX_EXAMPLES = 3
EXAMPLE_CHARS = 250
MAX_OTHER_FIGURES = 5
# With the model's wording and the owner's, 10 passages had the answer to 106 of the 111 practice
# questions on the manual. The model's wording alone, with 8, had 97.
MAX_PASSAGES = 10
# A search this short names what it's looking for, so a word that's missing matters: the "bearing"
# in "wheel bearing nut torque". A longer one describes something, and some words always are.
MAX_WORDS_IN_A_NAME = 4
COLORS = {"amber", "blue", "green", "orange", "red", "white", "yellow"}  # manuals are often gray

CODE_PATTERN = re.compile(r"[PBCU][0-3][0-9A-F]{3}")
MAKERS_OWN_CODE = re.compile(r"[PBCU]1|[BCU]2|P30|P31|P32|P33")


class ToolError(Exception):
    """A tool can't do what was asked. The message says why, and what to do instead."""


class NoDataError(ToolError):
    """The data that has the answer was never loaded. Calling the tool another way won't help."""


@dataclass(frozen=True)
class ToolResult:
    """What a tool found."""

    text: str  # for the model to read
    chunks: tuple[ScoredChunk, ...] = ()  # the parts of the manual in it
    figures: tuple[Figure, ...] = ()  # the pictures it names
    records: tuple[str, ...] = ()  # IDs of the recalls, bulletins and so on in it
    image: bytes | None = None  # a WebP picture


class Tools:
    """`decode_vin` looks up a VIN without its serial number. It raises ToolError if it can't."""

    def __init__(
        self, store: Store, embedder: Embedder, decode_vin: Callable[[str], DecodedVin]
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._decode_vin = decode_vin

    # --- which car ---------------------------------------------------------------------------

    def list_supported_vehicles(self) -> ToolResult:
        """List the cars Pitstop has data for, with the vehicle_id the other tools need.

        Use it when the owner asks which cars are covered.
        """
        return ToolResult(f"Pitstop has data for:\n{self._supported()}")

    def identify_vehicle(
        self,
        vin: str | None = None,
        year: int | None = None,
        make: str | None = None,
        model: str | None = None,
    ) -> ToolResult:
        """Find the vehicle_id of the owner's car. Call this first, unless you already have it.

        Give the VIN, or else the year, make and model. Put a word such as "Hybrid" in the model
        if the owner said it, because a hybrid has its own manual. Leave out trim levels such as
        "EX-L". If the car isn't supported, say so, and don't answer from another car's data.
        """
        if vin and vin.strip():
            return self._identify_vin(vin)
        if not (year and make and model):
            raise ToolError("Give a VIN, or the year, the make and the model. Ask the owner.")

        asked = _plain(model).removeprefix(_plain(make))  # "Honda CR-V" given as the model
        for vehicle in self._store.list_vehicles():
            if (
                vehicle.year == year
                and _plain(make) == _plain(vehicle.make)
                and asked == _plain(vehicle.model)
            ):
                return self._found(vehicle)
        return self._unsupported(f"{year} {make} {model}")

    def _identify_vin(self, vin: str) -> ToolResult:
        try:
            decoded = self._decode_vin(without_serial(vin))
        except InvalidVinError as exc:
            raise ToolError(f"{exc} Ask the owner to check it.") from exc
        if not (decoded.is_clean and decoded.year and decoded.make and decoded.model):
            raise ToolError(
                "That VIN couldn't be decoded. Ask the owner to check it, or ask for the year, "
                "make and model."
            )

        details = [decoded.trim, decoded.engine, DRIVES.get(decoded.drive_type or "")]
        known = ", ".join(detail for detail in details if detail)
        for vehicle in self._store.list_vehicles():
            names = vehicle.source_names
            make, model = names.get("vpic_make"), names.get("vpic_model")
            if decoded.matches(vehicle.year, make or vehicle.make, model or vehicle.model):
                if decoded.power in vehicle.power:
                    return self._found(vehicle, f"From the VIN: {known}." if known else "")
        name = f"{decoded.year} {decoded.make} {decoded.model} ({decoded.power})"
        return self._unsupported(name + (f", {known}" if known else ""))

    def _found(self, vehicle: Vehicle, details: str = "") -> ToolResult:
        lines = [f"Supported. vehicle_id: {vehicle.vehicle_id} ({_with_power(vehicle)})", details]
        if variants := self._store.variants(vehicle.vehicle_id):
            engines = dict.fromkeys(_engine_and_drive(variant) for variant in variants.items)
            lines.append(f"Sold with: {'; '.join(engines)}.")
        return ToolResult("\n".join(line for line in lines if line))

    def _unsupported(self, name: str) -> ToolResult:
        return ToolResult(
            f"Not supported: {name}. Tell the owner Pitstop doesn't have this car. Don't answer "
            f"from another car's data.\nPitstop has data for:\n{self._supported()}"
        )

    def _supported(self) -> str:
        vehicles = self._store.list_vehicles()
        return "\n".join(f"- {v.vehicle_id}: {_with_power(v)}" for v in vehicles) or "- no cars"

    def _vehicle(self, vehicle_id: str) -> Vehicle:
        vehicle = self._store.get_vehicle(vehicle_id)
        if vehicle is None:
            raise ToolError(
                f"There is no vehicle_id {vehicle_id!r}. Pitstop has data for:\n{self._supported()}"
            )
        return vehicle

    # --- the manual --------------------------------------------------------------------------

    def search_manual(
        self, vehicle_id: str, question: str, owners_words: str | None = None
    ) -> ToolResult:
        """Search the car's owner's manual. Use it for how things work, warning lights and
        messages, maintenance, fluids and amounts, tires, fuses, bulbs and settings.

        Search in the words a manual would use: "windshield wiper blade replacement" instead of
        "new wipers". To find a light by its looks, describe its shape. If nothing that comes
        back answers the question, search again in other words before you give up.
        `owners_words` is the owner's question exactly as they asked it. It's searched too.

        Each passage starts with its page, such as (owner's manual p. 123). Cite the pages you
        use in that form, and copy numbers exactly. Passages that don't answer the question can be
        ignored.
        """
        vehicle = self._vehicle(vehicle_id)
        if not question.strip():
            raise ToolError("The question is empty. Say what to search for.")
        found = search_manual(
            self._store,
            self._embedder,
            vehicle_id,
            question,
            MAX_PASSAGES,
            other_words=owners_words or "",
        )
        if not found:
            return ToolResult("Nothing found. Search again in other words.")
        figures = self._store.figures_for_chunks([result.chunk.chunk_id for result in found])
        passages = [f"From the owner's manual of the {vehicle.name}:"]
        for result in found:
            chunk = result.chunk
            lines = [f"(owner's manual {chunk.pages}) {chunk.heading_path}", chunk.text]
            pictures = [
                f"{figure.figure_id} ({_label(figure)}{_looks(figure)})"
                for figure in figures
                if figure.chunk_id == chunk.chunk_id
            ]
            if pictures:
                lines.append(f"Pictures: {', '.join(pictures)}")
            passages.append("\n".join(lines))
        read = " ".join(f"{r.chunk.heading_path} {r.chunk.text}" for r in found)
        read += " ".join(f" {figure.name} {figure.looks}" for figure in figures)
        words = _key_words(question)
        absent = [w for w in words if w not in COLORS and not _mentions([w], read)]
        if absent and len(words) <= MAX_WORDS_IN_A_NAME:
            passages.append(
                f"None of these passages mentions: {', '.join(absent)}. If one of those "
                "words names the part in question, they're about another part, so don't give "
                "their numbers or steps for it."
            )
        return ToolResult("\n\n".join(passages), chunks=tuple(found), figures=tuple(figures))

    def get_figure(self, vehicle_id: str, figure: str) -> ToolResult:
        """Get one picture from the car's manual, to show the owner.

        `figure` is a figure ID from search_manual, such as make/0123456789ab, or the name of a
        warning light, or the words of a dashboard message.
        Use it when seeing a light, a message or a drawing helps. The manual is printed in gray,
        so pictures don't show a light's color.
        """
        vehicle = self._vehicle(vehicle_id)
        figures = self._store.figures(vehicle_id)
        matches = [f for f in figures if f.figure_id == figure.strip()] or _named(figures, figure)
        if not matches:
            raise ToolError(
                f"The manual of the {vehicle.name} has no picture called {figure!r}. Use "
                "search_manual to find the light or message, then use the figure ID it gives."
            )
        best = matches[0]
        page = f"p. {best.page}" if best.page is not None else f"PDF p. {best.source_page}"
        lines = [
            f"From the owner's manual of the {vehicle.name}:",
            f"(owner's manual {page}) {_label(best)}, figure ID {best.figure_id}",
        ]
        if best.words:
            lines.append(f"Words in it: {best.words}")
        if best.looks:
            lines.append(f"What it looks like: {best.looks}")
        others = {f.figure_id: _label(f) for f in matches if f.figure_id != best.figure_id}
        if others:
            listed = list(others.items())[:MAX_OTHER_FIGURES]
            names = ", ".join(f"{figure_id} ({label})" for figure_id, label in listed)
            lines.append(f"Others with that name: {names}")
        return ToolResult(
            "\n".join(lines), figures=(best,), image=self._store.figure_bytes(best.figure_id)
        )

    # --- other data --------------------------------------------------------------------------

    def get_recalls(self, vehicle_id: str) -> ToolResult:
        """Get the safety recalls for this model: what's wrong, the risk, and the free repair.

        Use it for any question about recalls or whether a safety defect is repaired for free.
        Cite each recall by its campaign number, such as 30V123000, and say when the data is from.
        It can't tell whether one car is included or was repaired.
        """
        vehicle = self._vehicle(vehicle_id)
        recalls = _loaded(
            self._store.recalls(vehicle_id), "recalls", "Send the owner to nhtsa.gov/recalls."
        )
        count = len(recalls) or "no"
        noun = "recall" if len(recalls) == 1 else "recalls"
        blocks = [
            f"NHTSA lists {count} {noun} for the {vehicle.name}, as of {recalls.retrieved_on}."
        ]
        for recall in recalls.items:
            lines = [
                f"[recall {recall.campaign_id}] {recall.component} ({_known(recall.report_date)})"
            ]
            if recall.park_it:
                lines.append("DO NOT DRIVE: NHTSA says not to drive the car until it's repaired.")
            if recall.park_outside:
                lines.append("FIRE RISK: NHTSA says to park outside until it's repaired.")
            lines += [
                f"Problem: {recall.summary}",
                f"Risk: {recall.consequence}",
                f"Repair: {recall.remedy}",
            ]
            if recall.over_the_air:
                lines.append("The repair is a software update sent to the car.")
            blocks.append("\n".join(lines))
        blocks.append(CHECK_VIN)
        return ToolResult(
            "\n\n".join(blocks), records=tuple(recall.campaign_id for recall in recalls.items)
        )

    def get_known_issues(self, vehicle_id: str, problem: str | None = None) -> ToolResult:
        """Find out whether others have a problem: owner complaints to NHTSA and the maker's
        service bulletins to its dealers.

        `problem` is the part and the symptom in one to three words, such as "wiper noise" or
        "paint peeling". Leave it out for an overview of what goes wrong most on this model.
        Cite bulletins by number, such as 30-123, and complaints as a count.
        """
        vehicle = self._vehicle(vehicle_id)
        complaints = _loaded(self._store.complaints(vehicle_id), "complaints")
        tsbs = _loaded(self._store.tsbs(vehicle_id), "service bulletins")
        bulletins = _without_repeats(tsbs.items)

        parts = Counter(part for c in complaints.items for part in c.components)
        listed = ", ".join(f"{part} {count}" for part, count in parts.most_common(MAX_PARTS))
        lines = [
            f"Owners of the {vehicle.name} sent NHTSA {len(complaints)} complaints, as of "
            f"{complaints.retrieved_on}. {sum(c.crash for c in complaints.items)} report a crash "
            f"and {sum(c.fire for c in complaints.items)} a fire."
        ]
        if listed:
            lines.append(f"By part, where one complaint can name several: {listed}.")

        if words := _key_words(problem or ""):
            lines += _complaints_about(words, complaints.items)
            bulletins = _about(words, bulletins)[:MAX_BULLETINS]
            title = f"Service bulletins about it, best match first: {len(bulletins) or 'none'}."
        else:
            total, bulletins = len(bulletins), bulletins[:MAX_BULLETINS_IN_OVERVIEW]
            title = f"Service bulletins and dealer messages: {total}, newest {len(bulletins)}:"
        lines.append(title)
        lines += [
            f"- [bulletin {_tsb_id(tsb)}] ({_known(tsb.communication_date)}) {tsb.summary}"
            for tsb in bulletins
        ]
        if words and not bulletins:
            lines.append(
                "Before saying there are none, try another word, such as the part's name. For how "
                "to look after the car or repair damage, use search_manual."
            )
        lines.append(NOT_VERIFIED)
        return ToolResult("\n".join(lines), records=tuple(map(_tsb_id, bulletins)))

    def get_specs(self, vehicle_id: str) -> ToolResult:
        """Get the model's engines, drive types, official gas mileage and crash-test ratings.

        If the answer depends on the version and you don't know which one the owner has, give
        each. Fluid amounts, tire pressures and bulb sizes aren't here: use search_manual.
        """
        vehicle = self._vehicle(vehicle_id)
        variants = _loaded(self._store.variants(vehicle_id), "mileage")
        ratings = _loaded(self._store.safety_ratings(vehicle_id), "crash-test ratings")
        lines = [f"EPA mileage of the {vehicle.name} (fueleconomy.gov, {variants.retrieved_on}):"]
        for variant in variants.items:
            unit = "MPGe" if (variant.fuel_type or "").casefold() == "electricity" else "MPG"
            details = [_engine_and_drive(variant), variant.transmission, variant.fuel_type]
            city, highway, combined = (
                _known(mpg) for mpg in (variant.city_mpg, variant.highway_mpg, variant.combined_mpg)
            )
            lines.append(
                f"- {variant.epa_model}: {city} city, {highway} highway, "
                f"{combined} combined {unit}. {', '.join(d for d in details if d)}."
            )
        if not variants.items:
            lines.append("- none listed")
        lines.append(f"Crash-test ratings out of 5 stars (NHTSA, {ratings.retrieved_on}):")
        for rating in ratings.items:
            stars = [
                f"{name} {value if value and value.isdigit() else 'not rated'}"
                for name, value in (
                    ("overall", rating.overall),
                    ("front crash", rating.front_crash),
                    ("side crash", rating.side_crash),
                    ("rollover", rating.rollover),
                )
            ]
            lines.append(f"- {rating.variant}: {', '.join(stars)}.")
        if not ratings.items:
            lines.append("- not rated by NHTSA")
        return ToolResult(
            "\n".join(lines),
            records=(
                *(variant.epa_id for variant in variants.items),
                *(rating.variant for rating in ratings.items),
            ),
        )

    def lookup_trouble_code(self, code: str) -> ToolResult:
        """Look up a code from a code reader, such as P0500: its meaning, causes and symptoms.

        If the code isn't found, say so and never explain it from memory: makers give codes of
        their own different meanings.
        """
        wanted = re.sub(r"[\s-]", "", code).upper()
        if not CODE_PATTERN.fullmatch(wanted):
            raise ToolError(
                f"{code!r} isn't a trouble code. One is a letter (P, B, C or U) and four more "
                "characters, such as P0500. Look up one code at a time."
            )
        found = self._store.trouble_code(wanted)
        if found is None:
            why = (
                "It's one of the maker's own codes, and Pitstop only has the general ones."
                if MAKERS_OWN_CODE.match(wanted)
                else "It isn't among the general codes Pitstop has."
            )
            return ToolResult(
                f"{wanted} not found. {why} Tell the owner you don't know what it means, and that "
                "a dealer or repair shop can look it up. Don't guess."
            )
        lines = [f"[code {found.code}] {found.title}", found.description]
        if found.causes:
            causes = (f"{c.label} ({c.likelihood or 'unknown'})" for c in found.causes)
            lines.append(f"Causes and how likely each is: {'; '.join(causes)}.")
        if found.symptoms:
            lines.append(f"Symptoms: {'; '.join(found.symptoms)}.")
        if found.related_codes:
            lines.append(f"Related codes: {', '.join(found.related_codes)}.")
        if found.check_engine_light is not None:
            turns_on = "turns on" if found.check_engine_light else "doesn't turn on"
            lines.append(f"It {turns_on} the check engine light.")
        lines.append(GENERIC_CODES)
        return ToolResult("\n".join(line for line in lines if line), records=(found.code,))


# --- cars ----------------------------------------------------------------------------------------

# What vPIC calls each drive type, in words that match fueleconomy.gov and the manuals.
DRIVES = {
    "4WD/4-Wheel Drive/4x4": "all-wheel or four-wheel drive",
    "AWD/All-Wheel Drive": "all-wheel drive",
    "4x2": "two-wheel drive",
    "FWD/Front-Wheel Drive": "front-wheel drive",
    "RWD/Rear-Wheel Drive": "rear-wheel drive",
}


def _with_power(vehicle: Vehicle) -> str:
    return f"{vehicle.name}, {' and '.join(vehicle.power)} only"


def _engine_and_drive(variant: Variant) -> str:
    return " ".join(part for part in (variant.engine, variant.drive) if part) or variant.epa_model


def _plain(name: str) -> str:
    """A make or model without case, spaces and dashes, so "crv" is "CR-V"."""
    return re.sub(r"[\W_]", "", name).casefold()


def _known(value: object) -> object:
    """A date or number to show. The sources leave some out."""
    return "unknown" if value is None else value


def _loaded[T](snapshot: Snapshot[T] | None, what: str, instead: str = "") -> Snapshot[T]:
    if snapshot is None:
        raise NoDataError(
            f"Pitstop has no data on {what} for this car. That doesn't mean there's nothing to "
            f"find. Tell the owner you can't check. {instead}".strip()
        )
    return snapshot


# --- pictures ------------------------------------------------------------------------------------

# Words an owner adds to a light's name that the manual may not.
LIGHT_WORDS = frozenset("a an the light lamp indicator symbol icon sign warning message".split())


def _label(figure: Figure) -> str:
    """What to call a picture: a message by its words, a light by its name."""
    if _is_message(figure):
        return f'message "{shorten(figure.words, 80, placeholder=" ...")}"'
    return shorten(figure.name, 80, placeholder=" ...") or "drawing"


def _looks(figure: Figure) -> str:
    """How it looks. Without that, the model can only guess which light in a table is meant."""
    return f": {figure.looks}" if figure.looks else ""


def _is_message(figure: Figure) -> bool:
    """A light can have a word or two in it, such as "BRAKE HOLD", but then it has a name too."""
    return bool(figure.words) and (figure.kind != "symbol" or len(figure.words.split()) > 2)


def _named(figures: Iterable[Figure], name: str) -> list[Figure]:
    """Pictures whose label has all the words of a name, each only once.

    Lights come before messages, because most names are for a light. Then the closest come first.
    A message must be mostly those words. "Check engine" is what owners call a light that the
    manual calls something else, and it isn't the message "Check Engine Oil Level".
    """
    wanted = {_root(word) for word in _words(name) if word not in LIGHT_WORDS}
    if not wanted:
        return []
    found: dict[str, tuple[bool, int, Figure]] = {}
    for figure in figures:
        message = _is_message(figure)
        label = _words(figure.words if message else figure.name)
        words = {_root(word) for word in label if word not in LIGHT_WORDS}
        extra = len(words - wanted)
        if wanted <= words and not (message and extra >= len(wanted)):
            found.setdefault(figure.figure_id, (message, extra, figure))
    return [figure for *_, figure in sorted(found.values(), key=lambda match: match[:2])]


# --- complaints and bulletins --------------------------------------------------------------------

# Words that say nothing about which problem it is.
VAGUE_WORDS = frozenset(
    "a an and any are at but by can car do does driving for from get gets has have i in is issue "
    "issues it its my not of on or other others out people problem problems the this to up "
    "vehicle when while with".split()
)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold().replace("a/c", "ac"))


def _root(word: str) -> str:
    """A word without its usual endings, so "sticky" and "sticking" are both "stick"."""
    for ending in ("ies", "ing", "ed", "es", "s", "y", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.isdigit():
            root = word.removesuffix(ending)
            doubled = len(root) > 3 and root[-1] == root[-2] and root[-1] not in "lsz"
            return root[:-1] if doubled and ending in ("ing", "ed") else root  # "slipping"
    return word


def _key_words(problem: str) -> list[str]:
    return list(dict.fromkeys(word for word in _words(problem) if word not in VAGUE_WORDS))


def _mentions(words: Sequence[str], text: str) -> int:
    """How many of the words are in the text, in any form."""
    roots = {_root(word) for word in _words(text)}
    return sum(_root(word) in roots for word in words)


def _complaints_about(words: Sequence[str], complaints: Sequence[Complaint]) -> list[str]:
    """How many complaints mention a problem, and what some of them say."""
    texts = {c.odi_id: f"{' '.join(c.components)} {c.summary}" for c in complaints}
    about = [c for c in complaints if _mentions(words, texts[c.odi_id]) == len(words)]
    lines = [f"Complaints that mention {' and '.join(words)}: {len(about)} of {len(complaints)}."]
    if len(words) > 1:
        counts = (f"{w} {sum(_mentions([w], text) for text in texts.values())}" for w in words)
        lines.append(f"Each word by itself: {', '.join(counts)}.")
    for complaint in about[:MAX_EXAMPLES]:
        said = shorten(complaint.summary, EXAMPLE_CHARS, placeholder=" ...")
        lines.append(f'- An owner wrote ({_known(complaint.date_filed)}): "{said}"')
    return lines


def _about(words: Sequence[str], tsbs: Sequence[Tsb]) -> list[Tsb]:
    """The bulletins that mention the most of these words, and those that come close."""
    counts = {tsb.nhtsa_id: _mentions(words, _tsb_text(tsb)) for tsb in tsbs}
    best = max(counts.values(), default=0)
    close = [tsb for tsb in tsbs if counts[tsb.nhtsa_id] * 2 > best]
    return sorted(close, key=lambda tsb: -counts[tsb.nhtsa_id])


def _tsb_id(tsb: Tsb) -> str:
    return tsb.document_id or f"NHTSA {tsb.nhtsa_id}"


def _tsb_text(tsb: Tsb) -> str:
    return f"{' '.join(tsb.components)} {tsb.summary}"


def _without_repeats(tsbs: Iterable[Tsb]) -> list[Tsb]:
    """The newest of each bulletin. Makers send the same one again with a new date or number."""
    kept: list[Tsb] = []
    seen: set[str] = set()
    for tsb in tsbs:  # newest first
        marks = {_tsb_id(tsb), " ".join(_words(tsb.summary))}
        if not marks & seen:
            kept.append(tsb)
        seen |= marks
    return kept
