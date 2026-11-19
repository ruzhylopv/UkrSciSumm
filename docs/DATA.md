# ukrscisumm: data pipeline

Harvests the metadata of DSpace 7 repositories into `stone/`, fetches the dissertations and autoreferats among them into `bronze/` and turns them into structured `silver/` documents. Every command runs through one CLI:

```bash
uv run ukrscisumm --help
uv run ukrscisumm stone                            # metadata of every repository item
uv run ukrscisumm bronze                           # prefilter, fetch the candidates
uv run ukrscisumm e2e data/handles1.txt            # fetch, steps 1 to 5, funnel report
uv run ukrscisumm e2e data/handles1.txt --skip-fetch
uv run ukrscisumm e2e data/handles1.txt --report-only
```

All commands take `--root DIR`, the data root holding `stone/`, `bronze/`, `silver/` and `quarantine/`. It defaults to `UKRSCISUMM_DATA_ROOT` from the environment or `.env`, else `data/`.

Requires poppler (`pdftotext`, `pdfinfo`): `apt install poppler-utils` or `brew install poppler`.

## Data layers

The data root follows the Medallion architecture. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze.

| Layer         | Contents                                                                                                                                                                                                                                                                                                                                                                                           |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stone/`      | metadata of every item of every repository, no files, one folder per repository (see [Stone](#stone-repository-metadata)). Rebuilt only by harvesting again                                                                                                                                                                                                                                        |
| `bronze/`     | raw API responses and original files exactly as downloaded, one folder per document, and `_prefilter/` with the candidate catalog (see [Bronze](#bronze-prefilter---fetch)). **Immutable:** files are never edited or overwritten                                                                                                                                                                  |
| `silver/`     | normalized text with the recovered document structure: `roles.json`, clean pages, `meta.json` (degree, specialty, field, defense year), `dissertation.json`, `autoreferat.json`, `diagnostics.json` (see [Bronze -> silver](#bronze---silver)). Documents failing the gate stay here, flagged, so the parser can be improved and rerun                                                             |
| `gold/`       | analysis-ready data built only from documents that pass the gate: `benchmark/pairs.jsonl` with aligned examples (chapter -> summary, chapter -> results, dissertation -> annotation) and quality flags; `analytics/*.parquet` with per-chapter and per-document metrics (length, compression, extractive coverage and density, baseline ROUGE) joined with metadata, **containing no source text** |
| `quarantine/` | documents that cannot be used at all (no dissertation and autoreferat pair, a scanned PDF, too little Cyrillic), one JSON file per document with the reason. Parsing problems are not quarantined: they are reported by the gate                                                                                                                                                                   |

Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local and private and excluded from Git. Only code, metadata, manual annotations and `gold/analytics` are versioned.

## Configuration

`config/pipeline.toml`, one table per component, all keys required. `UKRSCISUMM_CONFIG` points to another file.

| Table         | Keys                                                                                                                                                                                                                                                      |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `[fetch]`     | `host` (repository of bare handles and uuids), `user_agent`, `pause_seconds` between requests, `page_size`, `timeout_seconds`, `retries` and `backoff_factor` for connection errors, 429 and 5xx, `workers` repositories harvested or fetched in parallel |
| `[probe]`     | `timeout_seconds` and `retries` of a probe request (override `[fetch]`), `workers` probing repositories in parallel                                                                                                                                       |
| `[roles]`     | `title_pages` searched for the title page, `min_title_chars`, `autoreferat_pages` range, `min_dissertation_pages`                                                                                                                                         |
| `[texts]`     | `min_page_chars` (median below it means a scan), `min_cyrillic`, `edge_lines` and `header_share` for running headers                                                                                                                                      |
| `[meta]`      | `title_pages` read for metadata                                                                                                                                                                                                                           |
| `[structure]` | `front_pages` holding annotations and ToC, `max_title_lines`, `max_preamble` of numbered conclusions                                                                                                                                                      |
| `[gate]`      | `min_chapters`, `max_candidates` lines listed per mismatch                                                                                                                                                                                                |

## Repositories: which serve a DSpace REST API

```bash
uv run ukrscisumm probe-repositories    # manifests/repositories.txt -> dspace-repositories.txt, repository-probes.json
```

Each repository URL of the manifest is probed for a DSpace 7+ REST API. The candidate API roots are the URL itself when it ends in `/api`, then `{url}/api`, `{url}/server/api`, `{origin}/server/api`, `{origin}/api`, and last the `rest.baseUrl` of the Angular UI configuration (`assets/config.json`), which names the API host when it differs from the UI host. A candidate passes when every endpoint the fetcher relies on works without authentication:

01. the root is a HAL document of `type` `root` with a `dspaceVersion`
02. `core/collections` lists at least one collection
03. `discover/search/objects?dsoType=ITEM` finds an item with a handle
04. `pid/find` resolves that handle to an item
05. the item's `bundles` link lists its bundles

The output lists the first passing API root of each repository after redirects, such as `https://ela.kpi.ua/server/api`, one per line in manifest order, so requests are built as `{api_root}/core/collections`. Repositories behind Cloudflare are always left out, even when every check passed, as are those on DSpace 6 or older or unreachable; the report keeps them. Once a host fails with a connection error or timeout, its remaining candidates are skipped.

`manifests/repository-probes.json` keeps the outcome of every repository in manifest order: `url`, `api_root` and `dspace_version` (null when none passed), `failures` (why each tried candidate failed), and two Cloudflare marks for the crawler. `is_behind_cloudflare` is true when any response carried `Server: cloudflare` or a `CF-Ray` header, even if every check passed, since such a host may start challenging later. `is_challenged` is true when Cloudflare answered any request with a bot challenge (`cf-mitigated: challenge`).

## Stone: repository metadata

```bash
uv run ukrscisumm stone [--source manifests/dspace-repositories.txt] [--refresh]
```

Every API root of the manifest is harvested into `stone/{netloc}/`, `workers` repositories at a time, each with its own polite session. Only metadata is fetched, no files and no decisions:

- `collections.json`: every collection with its handle, name and `path` through the community tree, «Університет > Дисертації та автореферати > Д 64.051.13», from `core/communities` and `core/collections` with `embed=parentCommunity`
- `items.jsonl.gz`: one record per item, `uuid`, `handle`, owning `collection`, `modified` and `metadata` as `{field: [values]}` without `dc.description.provenance`, from the discovery search with `embed=owningCollection`
- `receipt.json`: API root, start and end time, items expected by the search and written, collections; written last, so it marks a finished harvest

Items are listed in `dc.date.accessioned` order, so items added during the harvest go to the end and earlier pages stay put. Every page is appended to `items.partial.jsonl` on arrival, so an interrupted harvest continues after its last complete page; finished repositories are skipped unless `--refresh` is given. All 29 repositories hold about 670k items, about 6.7k pages of 100; the largest takes about 1.3 h. Run it in the background:

```bash
nohup uv run ukrscisumm stone > stone.log 2>&1 &
```

## Bronze: prefilter -> fetch

`uv run ukrscisumm bronze` runs both steps; each step is also its own command.

### 1. `prefilter`

Flags the stone items that may be a dissertation or an autoreferat, favouring recall, offline. Server-side filtering cannot reach high recall: only 14 of the 29 repositories have an item type facet, and `dc.type` alone misleads ("Thesis" and "Abstract" mostly mean conference abstracts, many dissertations are typed "Other" or nothing). Every signal is a case-insensitive pattern over Ukrainian, Russian and English spellings:

| Kind      | Signal                                    | Where                                                                                                            |
| --------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| primary   | `type_dissertation`, `type_autoreferat`   | `dc.type`: «Дисертація», «Dissertation», `dc.type.doctorNASU`, «Abstract of Thesis», «Synopsis», «Autoreferates» |
| primary   | `degree_field`                            | any `*degree*` field naming a scientific degree (`thesis.degree.level` = candidate)                              |
| primary   | `title_dissertation`, `title_autoreferat` | `dc.title`, `dc.title.alternative`: «(дисертація)», «[автореф...]», «Реферат дисертації»                         |
| primary   | `degree_phrase`                           | title or citation: «на здобуття наукового ступеня кандидата...», not a master's degree                           |
| secondary | `bibliographic_mention`                   | `dc.identifier.citation`, `dc.description`, `dc.relation*`: «автореф. дис. ... канд.», «на правах рукопису»      |
| secondary | `place_council`                           | collection path: «Дисертації», «Автореферати», «Спеціалізована вчена рада», council codes «Д 41.086.01»          |
| secondary | `place_specialty`                         | a collection named by an old specialty code, «08.06.04 – Бухгалтерський облік»                                   |
| secondary | `abstract_mention`                        | `dc.description.abstract`                                                                                        |
| secondary | `type_abstract`                           | a bare «Abstract» type: autoreferats in some repositories, conference abstracts in others                        |

An item is a candidate when a primary signal fires, or a secondary one fires and neither `excluded_student` (bachelor, master, diploma, graduation or student work in the type or collection path) nor `excluded_conference` (conference abstracts, proceedings, events) does. `excluded_review` (a title starting «Відгук», «Рецензія») drops it either way. `role_guess` is autoreferat or dissertation from the item's own metadata, else from a collection path holding only one of the two kinds, else unknown.

Output in `bronze/_prefilter/`: `catalog.parquet` with every stone item (repository, API root, uuid, handle, title, type, authors, date, language, collection path, one column per signal and exclusion, `signals`, `role_guess`, `is_candidate`; no abstracts), so non-candidates can be audited for recall; `report.json` and `report.md` with candidates per repository and role, per signal how many candidates it fired on and on how many alone, items dropped per exclusion, and unfinished stone harvests.

### 2. `fetch`

```bash
uv run ukrscisumm fetch                     # the prefilter candidates
uv run ukrscisumm fetch https://ekhnuir.karazin.ua/handle/123456789/13880 [more URLs]
uv run ukrscisumm fetch --from-file handles.txt
uv run ukrscisumm fetch --collection 123456789/10744 [--collection ...] [--list-only] [--via oai]
```

Without URLs or collections, every candidate of `catalog.parquet` is fetched by its API root and uuid (`core/items/{uuid}`), `workers` repositories at a time, each with its own polite session, logging the gigabytes downloaded so far. The API root is used as is, since its host can differ from the UI host (`api-ir.dpu.edu.ua` serves `ir.dpu.edu.ua`); the document id comes from its host, skipping labels made only of generic parts (`api-ir.dpu.edu.ua` -> `dpu-…`), and the receipt's `handle_url` is the global resolver link `https://hdl.handle.net/{handle}`.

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

01. **`roles`**: assigns dissertation, autoreferat, review or other to every PDF. Signals, most reliable first, the first that answers wins: title page text («Автореферат дисертації…», «Дисертація на здобуття…», «Кваліфікаційна наукова праця», «ВІДГУК офіційного опонента»), file name (`dis_`, `aref_`, «Відгук»), the bitstream's `dc.description`, page count. A document is quarantined unless it has exactly one dissertation and one autoreferat. As the first step it rebuilds `silver/` and `quarantine/` from scratch. Bronze folders whose name starts with `_`, such as `_prefilter/`, are not documents and are skipped. Output: `roles.json`.
02. **`texts`**: `pdftotext -layout` page by page. Pages whose Cyrillic came out at shifted codepoints are repaired (`glyphs.fix_glyphs`). Quarantined: scans (median characters per page below `min_page_chars`) and too little Cyrillic. The clean text drops page numbers, running headers and footers and figure or table debris. Output: `{role}.raw.jsonl` and `{role}.clean.jsonl`, one `{"page", "text"}` line per PDF page.
03. **`meta`**: metadata from the repository (item and collection) and the title pages, every field `{"value", "provenance", "source"}`. When sources disagree one value is chosen by a fixed priority and all candidates go to `conflicts`. Nothing is quarantined. Output: `meta.json`.
04. **`structure`**: dissertation sections (annotations, ToC, introduction, chapters with headings, body, conclusions and references, general conclusions with numbered points, bibliography, appendices) and autoreferat sections (general characteristic with the stated chapter count, chapter summaries, conclusions, publications, annotations). Every section keeps `start`/`end` character offsets into the clean pages joined with `"\n"` (`storage.read_text`) and its page range. Output: `dissertation.json`, `autoreferat.json`.
05. **`gate`**: final checks before gold: structure parsed, at least `min_chapters` chapters, and chapter summaries numbered exactly as the dissertation chapters. Failing documents stay in silver; a chapter mismatch gets a debug report naming the likely culprit parser. Output: `silver/_gate.json`, `silver/_gate.md`, and `inputs`, `versions`, `gate` in `diagnostics.json`.

`e2e` ends with `silver/_funnel.json` and `_funnel.md`: how many documents of a handle list survive each layer (input, bronze, roles, text, structure, gate), and why each lost one was lost.

## Modules

| Module                                                  | Contents                                                                                                          |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `cli`                                                   | typer commands                                                                                                    |
| `settings`                                              | `config/pipeline.toml` and environment settings                                                                   |
| `models`                                                | pydantic models of the files the pipeline itself reads back: receipt, roles, meta fields, structure, gate results |
| `pipeline`                                              | data layers, `run_step`, quarantine, diagnostics                                                                  |
| `stone`                                                 | harvest of repository metadata                                                                                    |
| `prefilter`                                             | bronze step 1, candidates among the stone items                                                                   |
| `fetch`                                                 | DSpace client, collection listing, bronze step 2                                                                  |
| `repositories`                                          | probe of repositories for a DSpace REST API                                                                       |
| `roles`, `texts`, `meta`, `structure`, `gate`, `funnel` | the steps                                                                                                         |
| `document`, `sections`, `dissertation`, `autoreferat`   | structure parsing                                                                                                 |
| `pdf`, `glyphs`, `text`, `degrees`, `storage`           | poppler wrapper, font repair, Ukrainian text helpers, degrees and councils, JSON files                            |
