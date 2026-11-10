# ukrscisumm

A data pipeline for a Ukrainian scientific summarization benchmark. It collects dissertations and their autoreferats
(author's abstracts) from university DSpace repositories, extracts and structures their text, and checks whether each
document can be used to align dissertation chapters with their summaries.

The data follows a Medallion layout (`bronze` → `silver` → `gold`); see [`data/README.md`](data/README.md) for what
each layer holds. Only the bronze → silver stage exists so far.

## Requirements

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/)
- `pdftotext` from poppler (used by step 2):
  - Debian/Ubuntu: `sudo apt install poppler-utils`
  - macOS: `brew install poppler`

## Setup

```bash
uv sync
```

This creates `.venv/` and installs the dependencies (`pymupdf`, `requests`) plus the `ukrscisumm` package from `src/`.

## Quick start: run everything end to end

```bash
uv run python scripts/run_e2e.py data/handles1.txt
```

This fetches every handle URL listed in the file into `data/bronze/`, runs bronze → silver steps 1–5, and prints a
funnel showing how many documents survive each stage (and why the others were dropped). The report is also saved to
`data/silver/_funnel.md` and `data/silver/_funnel.json`.

Useful options:

| Option          | Effect                                                         |
|-----------------|----------------------------------------------------------------|
| `--skip-fetch`  | Don't download anything; run steps 1–5 on what bronze has      |
| `--report-only` | Run nothing; only recount the funnel from what is on disk      |
| `--root DIR`    | Use a data directory other than `data/`                         |

The handles file has one item URL per line; lines starting with `#` are comments. Both repository handle URLs
(`https://ekhnuir.karazin.ua/handle/123456789/13880`) and global resolver links (`https://hdl.handle.net/...`) work.

## Running the stages separately

### 1. Fetch into bronze

```bash
# single items
uv run python scripts/bronze_injection.py https://ekhnuir.karazin.ua/handle/123456789/13880

# a list of items
uv run python scripts/bronze_injection.py --from-file data/handles1.txt

# a whole collection or community (only list the items with --list-only)
uv run python scripts/bronze_injection.py --collection 123456789/10744 [--list-only] [--via oai]
```

Each item lands in `data/bronze/{repo}-{handle_suffix}/` with the raw API JSON, the original PDFs, and a
`receipt.json`. Requests are paced at 1.5 s apart to be gentle on university servers, so a large collection takes a
while (roughly an hour per 300 items). Run it in the background:

```bash
nohup uv run python scripts/bronze_injection.py --collection 123456789/23532 > fetch.log 2>&1 &
```

Fetching is resumable: items with a `receipt.json` are skipped, so an interrupted run can simply be restarted.

### 2. Bronze → silver

Run the steps in order. Each accepts `--root DIR`.

```bash
uv run python scripts/bronze_to_silver/1_roles.py        # classify files: dissertation / autoreferat / review / other
uv run python scripts/bronze_to_silver/2_texts.py        # extract text page by page, fix broken fonts, detect scans
uv run python scripts/bronze_to_silver/3_meta.py         # collect metadata from the repository and title pages
uv run python scripts/bronze_to_silver/4_structure.py    # parse chapters, conclusions, chapter summaries, etc.
uv run python scripts/bronze_to_silver/5_diagnostics.py  # final checks ("gate") before gold
```

Note that **step 1 rebuilds `silver/` and `quarantine/` from scratch**, so rerun steps 2–5 after it. Steps 2–5 are
safe to rerun on their own, e.g. after changing the structure parser just run steps 4 and 5.

Outputs to look at:

- `data/silver/{doc_id}/` — per-document roles, text, metadata, structure and diagnostics
- `data/quarantine/{doc_id}.json` — documents that can't be used at all, with the reason
- `data/silver/_gate.md` — documents that failed the gate, chapter/summary mismatches first

## Project layout

```
data/                   data layers (bronze/silver/quarantine are local only, git-ignored) + handle lists
scripts/
  bronze_injection.py   fetch DSpace items into bronze
  bronze_to_silver/     steps 1–5
  run_e2e.py            fetch + steps 1–5 + funnel report
src/ukrscisumm/         shared code: PDF/text handling, glyph fixes, degrees, storage, paths
```

## Copyright

Dissertations and autoreferats are copyrighted. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` stay
local and are excluded from Git; don't commit or share them.
