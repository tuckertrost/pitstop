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

Commands that need settings read them from environment variables. To load `.env`:

```bash
uv run --env-file .env <command>
```
