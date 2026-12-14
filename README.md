# Pitstop

Answers questions about a specific car, given its VIN or year, make and model, from that car's
owner's manual and free government data. Stage 1 is a $0 proof of concept.

## Setup

Needs [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the dependencies.

```bash
uv sync
cp .env.example .env   # then fill in values
```

## Everyday commands

```bash
uv run pytest                  # unit tests (offline)
uv run pytest -m integration   # tests that hit real APIs
uv run ruff check              # lint
uv run ruff format             # format
```

## Fetching data

```bash
uv run pitstop-fetch --vehicles 2022-honda-cr-v   # or: all
uv run pitstop-fetch --vehicles all --refresh     # download again, ignoring the cache
```

Fetches recalls, complaints, safety ratings, fuel economy, TSBs and OBD-II trouble codes for
the vehicles in `vehicles.yaml`, and caches the raw responses under `data/raw/` (not in Git).
Later runs read the cache. `pitstop-ingest build` (below) stores this data in the database, so run
`pitstop-fetch` first.

## Manuals

Owner's manuals are copyrighted, so they are never in Git. Download each one from the
`source_url` in `vehicles.yaml` and save it under `data/manuals/` at the path in `files`:

```bash
curl -fL -o data/manuals/honda-2022-cr-v/owners-manual.pdf --create-dirs \
  https://content.services.honda.com/rjanisis/pubs/OM/AH/ATLA2222OM/enu/ATLA2222OM.PDF
```

Before adding a new manual, inspect it. The report shows whether it has a text layer,
bookmarks and printed page numbers, its running headers and footers, and its contents and
index pages:

```bash
uv run pitstop-ingest inspect data/manuals/honda-2022-cr-v/owners-manual.pdf
```

To load and clean a vehicle's manual and write the cleaning report to
`data/reports/{vehicle_id}-cleaning.md` (pages skipped and why, headers and footers removed, unrecognised symbols):

```bash
uv run pitstop-ingest clean --vehicles 2022-honda-cr-v
```

To also split it into chunks, the pieces of text that search will find, and list them all in
`data/reports/{vehicle_id}-chunks.md`:

```bash
uv run pitstop-ingest chunks --vehicles 2022-honda-cr-v
```

To look through the pictures in the manual, open the page this writes to
`data/reports/{vehicle_id}-figures.html`:

```bash
uv run pitstop-ingest figures --vehicles 2022-honda-cr-v
```

To build the database, `data/pitstop.db`, run `build`. It stores the fetched data, does both
steps above, then turns each chunk into an embedding and stores it. The manual's drawings and
warning-light symbols are cut out and saved as small files in `data/figures/`, each linked to
the text it belongs to. It takes about a minute and a half, and the first run downloads the
embedding model (about 65 MB) to `data/models`. Running it again replaces that vehicle's data:

```bash
uv run pitstop-ingest build --vehicles 2022-honda-cr-v
```

`build` also stores what the warning lights and dashboard messages look like. Those descriptions
are kept in `descriptions/{brand}.yaml`. For a new manual, a vision model on your computer can
draft them, about 10 seconds each. Check the drafts against the pictures in
`data/reports/{vehicle_id}-descriptions.html`, correct them, set `checked: true`, and run `build`
again. Drafts that aren't checked aren't used. If `build` prints a `WARNING`, some lights are
missing from the manual's data or have lost their description, and it says which:

```bash
VISION_MODEL=gemma3:27b uv run pitstop-ingest describe --vehicles 2022-honda-cr-v
```

Then search it. This prints the chunks that best match, with their page numbers and headings. Add
`--pictures` to list the file of each picture that belongs to them:

```bash
uv run pitstop-search 2022-honda-cr-v "tire pressure"
```

Use `--full` for whole chunks instead of previews, and `-k 3` for fewer results.

If the cleaning report lists unrecognised symbols, look them up on the page and add them to
`src/pitstop/ingest/glyphs.py`.

Reading manuals needs PyMuPDF, which `uv sync` installs as part of the `ingest` group.
PyMuPDF is AGPL-licensed, so the deployed apps leave it out (`uv sync --no-default-groups`).

## Asking questions

Answers are written by a language model. By default that's one on your own computer, in
[Ollama](https://ollama.com). Set `LLM_MODEL` in `.env` to one that can call tools, such as
`qwen3:14b` (about 9 GB to download, 14 GB of memory to run). Then ask about a car:

```bash
uv run --env-file .env pitstop-chat 2022-honda-cr-v "How do I reset the tire pressure light?"
```

Leave the question out to have a conversation. An answer takes 10 to 75 seconds on a laptop. You
see each lookup as the model makes it, and under the answer the pages and records it read. If the
answer cites a page the model didn't read, there's a warning. Check anything that matters on the
page it cites: the model can still get things wrong.

## Looking things up

The model answers with lookups such as `get_recalls` and `search_manual`. Run one by hand to see
exactly what the model sees:

```bash
uv run pitstop-tool get_recalls 2022-honda-cr-v
```

```bash
uv run pitstop-tool get_known_issues 2022-honda-cr-v --problem "oil leak"
```

`uv run pitstop-tool --help` lists them all. They read the database, so they work offline, except
`identify_vehicle` with a VIN. It asks a government service what kind of car it is, and leaves out
the serial number, so nobody can tell which car you asked about.

## Testing search

`evals/gold/` holds questions with known answers for each vehicle. Once the database is built,
this searches for every question and reports how often the right page and passage come back in
the top five. Questions about recalls, specs and trouble codes are skipped: their answers aren't in
the manual. It takes a few seconds:

```bash
uv run pitstop-eval --suite retrieval
```

It also compares the scores with the saved baseline in `evals/baselines/`, and names every
question that dropped out of the top five or came into it. Each run is saved in `evals/runs/`,
which isn't in Git. To accept a change to search, make its scores the new baseline and commit
the file:

```bash
uv run pitstop-eval --suite retrieval --save-baseline
```

Don't tune search to fit these exact questions, or the scores stop meaning anything. To try
out a change, use the separate practice questions in `evals/practice/`:

```bash
uv run pitstop-eval --suite retrieval --questions practice
```

They have their own baseline, so when you accept a change, run both commands with
`--save-baseline`.

## Testing answers

The answers suite has the model answer every question, and then has a second model judge the
answers: do they say the key facts, do they decline when Pitstop doesn't have the answer, and is
everything they claim in the text the model had read? Set `JUDGE_MODEL` in `.env` to a model other
than the one that answers, such as `gemma3:27b` (a 17 GB download).

```bash
uv run --env-file .env pitstop-eval --suite answers --questions practice --only crv-p01,crv-p02
```

Leave out `--only` to run the whole set, at about a minute and a half per question. The laptop is
slow to use meanwhile. Each run is saved in `evals/runs/`. To judge its answers again, for
instance after a change to the judge's instructions in `evals/judge.md`, add
`--answers-from evals/runs/<the run's folder>`.

On the 40 gold questions, run once at the end of M5 with `qwen3:14b`, the judge called 17 answers
right. A right answer says every key fact and claims nothing the model hadn't read. All 6
questions without an answer were declined. Most wrong answers came from search: the right passage
wasn't among the 10 the model reads.

The judge is a model too, and makes mistakes. The report shows every answer it marked down with
its reason, so you can check them.

## Settings

Commands that need settings read them from environment variables. To load `.env`:

```bash
uv run --env-file .env <command>
```
