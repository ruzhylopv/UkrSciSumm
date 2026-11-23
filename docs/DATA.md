# ukrscisumm: data pipeline

Harvests the metadata of DSpace 7 repositories into `stone/`, fetches the dissertations and autoreferats among them into `bronze/` and turns them into structured `silver/` documents. Every command runs through one CLI:

```bash
uv run ukrscisumm --help
uv run ukrscisumm stone                            # metadata of every repository item
uv run ukrscisumm bronze                           # prefilter, fetch the candidates
uv run ukrscisumm subset                           # .data-dev: symlinks to the development subset
uv run ukrscisumm silver --root .data-dev          # steps 1 to 5 on the subset
uv run ukrscisumm e2e data/handles1.txt            # fetch, steps 1 to 5, funnel report
uv run ukrscisumm e2e data/handles1.txt --skip-fetch
uv run ukrscisumm e2e data/handles1.txt --report-only
```

All commands take `--root DIR`, the data root holding `stone/`, `bronze/`, `silver/` and `quarantine/`. It defaults to `UKRSCISUMM_DATA_ROOT` from the environment or `.env`, else `data/`.

Requires poppler (`pdftotext`, `pdfinfo`): `apt install poppler-utils` or `brew install poppler`.

## Data layers

The data root follows the Medallion architecture. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze.

| Layer         | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stone/`      | metadata of every item of every repository, no files, one folder per repository (see [Stone](#stone-repository-metadata)). Rebuilt only by harvesting again                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `bronze/`     | raw API responses and original files exactly as downloaded, one folder per document, and `_prefilter/` with the candidate catalog (see [Bronze](#bronze-prefilter---fetch)). **Immutable:** files are never edited or overwritten                                                                                                                                                                                                                                                                                                                                                                                         |
| `silver/`     | `documents/{doc_id}/` for every distinct PDF, with `document.json` and, for a dissertation or autoreferat, its raw and clean pages, `text.json` and `diagnostics.json`, and `_catalog.parquet` with every bronze file (see [Units and ids](#units-and-ids)); until steps 3 to 5 work per document, item folders with the recovered document structure: `roles.json`, `meta.json` (degree, specialty, field, defense year), `dissertation.json`, `autoreferat.json`, `diagnostics.json` (see [Bronze -> silver](#bronze---silver)). Documents failing the gate stay here, flagged, so the parser can be improved and rerun |
| `gold/`       | analysis-ready data built only from documents that pass the gate: `benchmark/pairs.jsonl` with aligned examples (chapter -> summary, chapter -> results, dissertation -> annotation) and quality flags; `analytics/*.parquet` with per-chapter and per-document metrics (length, compression, extractive coverage and density, baseline ROUGE) joined with metadata, **containing no source text**                                                                                                                                                                                                                        |
| `quarantine/` | documents that cannot be used at all (an unreadable or scanned PDF, too little Cyrillic, not Ukrainian), one JSON file per document with the stage and reason. A missing partner is not a reason: an item without one dissertation and one autoreferat is only left out of the item-based steps. Parsing problems are not quarantined: they are reported by the gate                                                                                                                                                                                                                                                      |

Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local and private and excluded from Git. Only code, metadata, manual annotations and `gold/analytics` are versioned.

## Configuration

`config/pipeline.toml`, one table per component, all keys required. `UKRSCISUMM_CONFIG` points to another file.

| Table         | Keys                                                                                                                                                                                                                                                                                          |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `[fetch]`     | `host` (repository of bare handles and uuids), `user_agent`, `pause_seconds` between requests, `page_size`, `timeout_seconds`, `retries` and `backoff_factor` for connection errors, 429 and 5xx, `workers` repositories harvested or fetched in parallel                                     |
| `[probe]`     | `timeout_seconds` and `retries` of a probe request (override `[fetch]`), `workers` probing repositories in parallel                                                                                                                                                                           |
| `[pipeline]`  | `workers`, documents processed in parallel processes by the per-document steps                                                                                                                                                                                                                |
| `[roles]`     | `title_pages` searched for the title page, `min_title_chars`, `autoreferat_pages` range, `min_dissertation_pages`                                                                                                                                                                             |
| `[texts]`     | `min_page_chars` (median below it means a scan), `min_cyrillic`, `edge_lines` and `header_share` for running headers, `languages` lingua chooses from (ISO 639-1, with `uk`), `min_language_chars` of a page to label it, `min_ukrainian_pages` share below which a document is not Ukrainian |
| `[meta]`      | `title_pages` read for metadata                                                                                                                                                                                                                                                               |
| `[structure]` | `front_pages` holding annotations and ToC, `max_title_lines`, `max_preamble` of numbered conclusions                                                                                                                                                                                          |
| `[gate]`      | `min_chapters`, `max_candidates` lines listed per mismatch                                                                                                                                                                                                                                    |

## Units and ids

Silver works on documents, one per distinct PDF, not on repository items. A dissertation and its autoreferat are often uploaded to different items, and one PDF can sit in several items, so the item is the unit of bronze only.

- **Document id**: `d-` and the first 12 hex digits of the file's SHA-256 from the bronze receipt, e.g. `d-3fa91c02be41`. It depends on content only, so it survives reruns and later fetches, unlike an id built from item names, which depends on which items happen to be fetched.
- **Ownership**: a PDF held by several items is one document. Its `owner` is the item whose `dc.contributor.author` the title page names (surname and first initial); the others go to `also_in`. Without such an author the owner is the only holder left with one dissertation and one autoreferat, else the earliest fetched. Only the owner contributes repository fields. `document.json` records how the owner was chosen (`owned_by`).
- **Pair id** (gold): `p-` and the first 12 hex digits of the SHA-256 of both documents' hashes. Nothing durable is keyed by it: manual decisions use document ids, frozen test assignments use author keys.
- **Autoreferats are parsed independently** of any dissertation; finding chapter summaries by chapter title needs the paired dissertation and moves to platinum.
- **Identity and quality**: silver checks identity (is this really a dissertation or an autoreferat?) and quarantines on failure; quality (complete, consistently numbered chapters and summaries) only flags, and platinum decides per pair.
- **Stone and bronze fields**: an item's own metadata comes from `bronze/{item}/item.json`, its collection path from `stone/{netloc}/collections.json`; they join on API root and item uuid.
- **Development subset**: every stage is developed on `.data-dev`, a data root of symlinks to the bronze items listed in `manifests/dev-subset.txt` (see [Development subset](#development-subset)). Thresholds and published counts come from full runs only.
- **Language**: detected per page in silver with lingua, the document language being the page majority; a document is quarantined when its share of Ukrainian pages is below `min_ukrainian_pages`. `dc.language` of the item is only reported next to it.

## Development subset

```bash
uv run ukrscisumm subset            # .data-dev from manifests/dev-subset.txt
uv run ukrscisumm subset --draw     # draw the list again from .data (a deliberate change)
```

`manifests/dev-subset.txt` lists about 500 bronze folders: every witness item, every item of the first snapshot (`data/handles1.txt`), the whole collection of council Д 41.086.01 of onua (same-day defenses), and whole author blocks. Blocks are drawn from the fetched prefilter candidates: first-author surnames are taken per repository and `role_guess` in the order of a SHA-256 seeded with 2026, until each stratum has its share of the target, and every candidate with a sampled surname in that repository joins, whatever its role, so cross-item pairs survive. The list only grows by explicitly added witnesses, so metrics stay comparable across runs.

`subset` links `.data-dev/stone` and `.data-dev/bronze/_prefilter` to the full root and adds one relative symlink per listed bronze folder, removing links to folders no longer listed. It never copies files and never changes `.data/`. Every command then runs unchanged with `--root .data-dev`, writing its silver to local disk. When `.data/` is a network mount without a local cache, poppler waits seconds per file; copy the listed items (without videos and archives) to local disk with a parallel `rclone copy` into `.data-local/` and link to it with `subset --source .data-local`. File names longer than 255 bytes cannot be stored on ext4, so such an item folder links back to `.data/`.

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

`uv run ukrscisumm silver` runs steps 1 to 5; each step is also its own command. Steps 1 and 2 work per document; steps 3 to 5 still work per item, on the items holding exactly one dissertation and one autoreferat whose documents both passed step 2, until they are replaced by per-document steps. A step that rejects a document writes `quarantine/{doc_id}.json` with the stage and reason; a document keeps its folder, whose `document.json` says what the file is, and an item leaves `silver/{item}/`, so later steps never see either. Any other error is logged and recorded in `diagnostics.json`; the document stays in silver. Every step records the outcome per document in `silver/_stages/{step}.json`, which the funnel report reads: `ok`, `skipped` (stays in silver, goes no further), `skipped_existing` (output from an earlier run), `quarantined` or `error`.

Per-document steps are incremental: a document whose output exists, or that the step quarantined before, is skipped unless `--refresh` is given; a refreshed document that now passes leaves quarantine. Outputs are written atomically, and documents run in a pool of `[pipeline] workers` processes.

01. **`classify`**: every PDF listed in a bronze receipt is grouped by SHA-256 into a document, read once, given an owner (see [Units and ids](#units-and-ids)) and assigned dissertation, autoreferat, review or other. Signals, most reliable first, the first that answers wins: title page text («Автореферат дисертації…», «Дисертація на здобуття…», «Кваліфікаційна наукова праця», «ВІДГУК офіційного опонента», «РЕЦЕНЗІЯ… на дисертаційну роботу», and «Загальна характеристика роботи» opening an autoreferat without a title page), file name (`dis_`, `Diss`, `Диссер`, `dysertatsiia`, `_KD`, `_DD`; `aref_`, `Ref_`, `AR-`, `avtoref`, `_AKD`, `_ADD`; «Відгук», «Рецензія», `vidhuk`, `retsenz`), the bitstream's `dc.description`, and as a last resort the item's prefilter `role_guess` for its single PDF (vote `repository`). Administrative papers («Висновок кафедри», «Облікова картка», «Рішення… ради», «Протокол», «Стенограма») are `other` before the dissertation patterns are tried. The page count is recorded as a vote that may confirm a role but never decides one, and a PDF below `min_dissertation_pages` is never a dissertation. Every PDF gets `silver/documents/{doc_id}/document.json` with the owner, `also_in`, the title page, the role, the deciding signal and every vote; reviews and other files are recorded as `skipped` and go no further. A document whose holders changed since its `document.json` was written (a later fetch found it in one more item) is classified again. Then `silver/_catalog.parquet` gets one row per bronze file: a PDF with its document, role and owner, a `.doc` or a video with its `format` only, and an item without files as one row of format `none`. Last, the item-based silver is rebuilt for steps 3 to 5: item folders and item quarantine files go, items owning exactly one dissertation and one autoreferat get `silver/{item}/roles.json` with both document ids, and every item's role counts are logged and recorded in `silver/_stages/roles.json`. No item is quarantined for lack of a partner.
02. **`texts`**: every dissertation and autoreferat on its own, `pdftotext -layout` page by page. Pages whose Cyrillic came out at shifted codepoints are repaired (`glyphs.fix_glyphs`). The clean text drops page numbers, running headers and footers, and debris: lines without a word of 3 letters that are lone numbers, axis ticks (evenly spaced numbers), formula fragments or spread over layout columns. Table rows («ЄС 2966 2817 2937», at least two numbers with a decimal separator or two digits, not evenly spaced) are kept. Before indentation is squashed, the lines that start a paragraph are recorded: indented beyond the page's most common indent, or following a blank line unless blank lines separate most lines of the page. Every clean page with at least `min_language_chars` characters is labelled by lingua among `languages`. Quarantined, in this order, each document alone and never its partner: an unreadable PDF (`unreadable_pdf`), a scan (`needs_ocr`, median characters per page below `min_page_chars`), too little Cyrillic (`low_cyrillic`), and fewer Ukrainian pages than `min_ukrainian_pages` (`not_ukrainian`). Output in the document folder: `raw.jsonl` (`{"page", "text"}` per PDF page), `clean.jsonl` (`{"page", "text", "paragraphs", "lang", "lang_uk"}`: indexes of the clean lines that start a paragraph, the page language and the Ukrainian confidence, both null on short pages), `diagnostics.json` and, last, `text.json` (document language as the page majority and the share of labelled pages per language).
03. **`meta`**: metadata from the repository (item and collection) and the title pages, every field `{"value", "provenance", "source"}`. When sources disagree one value is chosen by a fixed priority and all candidates go to `conflicts`. Nothing is quarantined. Output: `meta.json`.
04. **`structure`**: dissertation sections (annotations, ToC, introduction, chapters with headings, body, conclusions and references, general conclusions with numbered points, bibliography, appendices) and autoreferat sections (general characteristic with the stated chapter count, chapter summaries, conclusions, publications, annotations). Every section keeps `start`/`end` character offsets into the clean pages joined with `"\n"` (`storage.read_text`) and its page range. Output: `dissertation.json`, `autoreferat.json`.
05. **`gate`**: final checks before gold: structure parsed, at least `min_chapters` chapters, and chapter summaries numbered exactly as the dissertation chapters. Failing documents stay in silver; a chapter mismatch gets a debug report naming the likely culprit parser. Output: `silver/_gate.json`, `silver/_gate.md`, and `inputs`, `versions`, `gate` in `diagnostics.json`.

`e2e` ends with `silver/_funnel.json` and `_funnel.md`: how many documents of a handle list survive each layer (input, bronze, roles, text, structure, gate), and why each lost one was lost. An item is lost at text when one of its two documents is.

## Modules

| Module                                                     | Contents                                                                                                                     |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `cli`                                                      | typer commands                                                                                                               |
| `settings`                                                 | `config/pipeline.toml` and environment settings                                                                              |
| `models`                                                   | pydantic models of the files the pipeline itself reads back: receipt, documents, roles, meta fields, structure, gate results |
| `pipeline`                                                 | data layers, `run_step`, quarantine, diagnostics                                                                             |
| `stone`                                                    | harvest of repository metadata                                                                                               |
| `prefilter`                                                | bronze step 1, candidates among the stone items                                                                              |
| `fetch`                                                    | DSpace client, collection listing, bronze step 2                                                                             |
| `repositories`                                             | probe of repositories for a DSpace REST API                                                                                  |
| `subset`                                                   | development subset: draw the list, link `.data-dev`                                                                          |
| `classify`, `texts`, `meta`, `structure`, `gate`, `funnel` | the steps                                                                                                                    |
| `document`, `sections`, `dissertation`, `autoreferat`      | structure parsing                                                                                                            |
| `pdf`, `glyphs`, `text`, `degrees`, `storage`              | poppler wrapper, font repair, Ukrainian text helpers, degrees and councils, JSON files                                       |
