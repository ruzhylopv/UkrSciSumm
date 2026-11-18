# ukrscisumm: data pipeline

Fetches dissertations and autoreferats from DSpace 7 repositories into `bronze/` and turns them into structured `silver/` documents. Every command runs through one CLI:

```bash
uv run ukrscisumm --help
uv run ukrscisumm e2e data/handles1.txt            # fetch, steps 1 to 5, funnel report
uv run ukrscisumm e2e data/handles1.txt --skip-fetch
uv run ukrscisumm e2e data/handles1.txt --report-only
```

All commands take `--root DIR`, the data root holding `bronze/`, `silver/` and `quarantine/`. It defaults to `UKRSCISUMM_DATA_ROOT` from the environment or `.env`, else `data/`.

Requires poppler (`pdftotext`, `pdfinfo`): `apt install poppler-utils` or `brew install poppler`.

## Data layers

The data root follows the Medallion architecture. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze.

| Layer | Contents |
| --- | --- |
| `bronze/` | raw API responses and original files exactly as downloaded, one folder per document (see [Fetch](#fetch-dspace---bronze)). **Immutable:** files are never edited or overwritten |
| `silver/` | normalized text with the recovered document structure: `roles.json`, clean pages, `meta.json` (degree, specialty, field, defense year), `dissertation.json`, `autoreferat.json`, `diagnostics.json` (see [Bronze -> silver](#bronze---silver)). Documents failing the gate stay here, flagged, so the parser can be improved and rerun |
| `gold/` | analysis-ready data built only from documents that pass the gate: `benchmark/pairs.jsonl` with aligned examples (chapter -> summary, chapter -> results, dissertation -> annotation) and quality flags; `analytics/*.parquet` with per-chapter and per-document metrics (length, compression, extractive coverage and density, baseline ROUGE) joined with metadata, **containing no source text** |
| `quarantine/` | documents that cannot be used at all (no dissertation and autoreferat pair, a scanned PDF, too little Cyrillic), one JSON file per document with the reason. Parsing problems are not quarantined: they are reported by the gate |

Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local and private and excluded from Git. Only code, metadata, manual annotations and `gold/analytics` are versioned.

## Configuration

`config/pipeline.toml`, one table per component, all keys required. `UKRSCISUMM_CONFIG` points to another file.

| Table | Keys |
| --- | --- |
| `[fetch]` | `host` (repository of bare handles and uuids), `user_agent`, `pause_seconds` between requests, `page_size`, `timeout_seconds`, `retries` and `backoff_factor` for connection errors, 429 and 5xx |
| `[roles]` | `title_pages` searched for the title page, `min_title_chars`, `autoreferat_pages` range, `min_dissertation_pages` |
| `[texts]` | `min_page_chars` (median below it means a scan), `min_cyrillic`, `edge_lines` and `header_share` for running headers |
| `[meta]` | `title_pages` read for metadata |
| `[structure]` | `front_pages` holding annotations and ToC, `max_title_lines`, `max_preamble` of numbered conclusions |
| `[gate]` | `min_chapters`, `max_candidates` lines listed per mismatch |

## Fetch: DSpace -> bronze

```bash
uv run ukrscisumm fetch https://ekhnuir.karazin.ua/handle/123456789/13880 [more URLs]
uv run ukrscisumm fetch --from-file handles.txt
uv run ukrscisumm fetch --collection 123456789/10744 [--collection ...] [--list-only] [--via oai]
```

Item URLs are repository handle URLs (`.../handle/{prefix}/{suffix}`) or global resolver links (`https://hdl.handle.net/{prefix}/{suffix}`), which are followed to the repository they redirect to. The fetcher uses the DSpace 7 REST API (`/server/api`): `pid/find` resolves the handle, then the item's `owningCollection` and `bundles` links lead to the `ORIGINAL` bitstreams.

`--collection` takes a collection or community: a handle, its handle URL, a `.../collections/{uuid}` or `.../communities/{uuid}` page URL, or a bare uuid. A community is expanded into its collections recursively. Items are listed with a REST discovery search scoped to each collection; with `--via oai`, or if REST fails, with OAI-PMH `ListIdentifiers` for the set `col_{handle}`. REST is the reference: on ekhnuir the OAI index lags (30.10.2026: 16 of the 30 items of 123456789/10744). The deduplicated list is saved to `{root}/handles/{date}_{scope}.txt`, with what is new or gone since the previous list for the same scope: new items are fresh defenses for the test set. `--list-only` stops there; the file works with `--from-file`.

Each item goes to `bronze/{repo}-{handle_suffix}/` as is:

- `item.json`: raw item response (all metadata, every field a list)
- `collection.json`: raw owning collection, whose name holds the council, e.g. «Д 64.051.13 (...)»
- `bitstreams.json`: raw list of files in the ORIGINAL bundle
- the original files, unchanged
- `receipt.json`: what was fetched, from where, when, SHA-256 of each file and whether its MD5 matches the repository checksum

An item counts as fetched only once `receipt.json` is written, so an interrupted run is simply restarted: finished items are skipped and a half-done one is refetched. Requests pause `pause_seconds` and retry transient failures with exponential backoff. A collection of 300 items is about 1500 requests, about an hour; run it in the background:

```bash
nohup uv run ukrscisumm fetch --collection 123456789/23532 > fetch.log 2>&1 &
```

## Bronze -> silver

`uv run ukrscisumm silver` runs steps 1 to 5; each step is also its own command. A step that rejects a document writes `quarantine/{doc_id}.json` with the stage and reason and removes `silver/{doc_id}/`, so later steps never see it. Any other error is logged and recorded in `diagnostics.json`; the document stays in silver. Every step records the outcome per document in `silver/_stages/{step}.json`, which the funnel report reads.

1. **`roles`**: assigns dissertation, autoreferat, review or other to every PDF. Signals, most reliable first, the first that answers wins: title page text («Автореферат дисертації…», «Дисертація на здобуття…», «Кваліфікаційна наукова праця», «ВІДГУК офіційного опонента»), file name (`dis_`, `aref_`, «Відгук»), the bitstream's `dc.description`, page count. A document is quarantined unless it has exactly one dissertation and one autoreferat. As the first step it rebuilds `silver/` and `quarantine/` from scratch. Output: `roles.json`.
2. **`texts`**: `pdftotext -layout` page by page. Pages whose Cyrillic came out at shifted codepoints are repaired (`glyphs.fix_glyphs`). Quarantined: scans (median characters per page below `min_page_chars`) and too little Cyrillic. The clean text drops page numbers, running headers and footers and figure or table debris. Output: `{role}.raw.jsonl` and `{role}.clean.jsonl`, one `{"page", "text"}` line per PDF page.
3. **`meta`**: metadata from the repository (item and collection) and the title pages, every field `{"value", "provenance", "source"}`. When sources disagree one value is chosen by a fixed priority and all candidates go to `conflicts`. Nothing is quarantined. Output: `meta.json`.
4. **`structure`**: dissertation sections (annotations, ToC, introduction, chapters with headings, body, conclusions and references, general conclusions with numbered points, bibliography, appendices) and autoreferat sections (general characteristic with the stated chapter count, chapter summaries, conclusions, publications, annotations). Every section keeps `start`/`end` character offsets into the clean pages joined with `"\n"` (`storage.read_text`) and its page range. Output: `dissertation.json`, `autoreferat.json`.
5. **`gate`**: final checks before gold: structure parsed, at least `min_chapters` chapters, and chapter summaries numbered exactly as the dissertation chapters. Failing documents stay in silver; a chapter mismatch gets a debug report naming the likely culprit parser. Output: `silver/_gate.json`, `silver/_gate.md`, and `inputs`, `versions`, `gate` in `diagnostics.json`.

`e2e` ends with `silver/_funnel.json` and `_funnel.md`: how many documents of a handle list survive each layer (input, bronze, roles, text, structure, gate), and why each lost one was lost.

## Modules

| Module | Contents |
| --- | --- |
| `cli` | typer commands |
| `settings` | `config/pipeline.toml` and environment settings |
| `models` | pydantic models of the files the pipeline itself reads back: receipt, roles, meta fields, structure, gate results |
| `pipeline` | data layers, `run_step`, quarantine, diagnostics |
| `fetch` | DSpace client and collection listing |
| `roles`, `texts`, `meta`, `structure`, `gate`, `funnel` | the steps |
| `document`, `sections`, `dissertation`, `autoreferat` | structure parsing |
| `pdf`, `glyphs`, `text`, `degrees`, `storage` | poppler wrapper, font repair, Ukrainian text helpers, degrees and councils, JSON files |
