# ukrscisumm: data pipeline

Harvests the metadata of DSpace 7 repositories and fetches the dissertations and autoreferats among them into `bronze/`, turns them into structured `silver/` documents, pairs autoreferats with dissertations and aligns the pairs in `silver/`, and exports the benchmark into `gold/`. Every command runs through one CLI:

```bash
uv run ukrscisumm --help
uv run ukrscisumm harvest                          # metadata of every repository item
uv run ukrscisumm bronze                           # prefilter, fetch the candidates
uv run ukrscisumm subset                           # .data-dev: symlinks to the development subset
uv run ukrscisumm batches                          # batch lists from the receipts on the drive
uv run ukrscisumm silver --batch kpi-001           # steps 1 to 5 on one batch, synced with the drive
uv run ukrscisumm run-batches                      # every batch not yet pushed, resumable
uv run ukrscisumm silver --global-only             # catalog, pair, align after the last batch
uv run ukrscisumm silver --root .data-dev          # classify, texts, meta, structure, check, catalog, pair, align
uv run ukrscisumm pairing-eval --root .data-dev    # calibration set and witness cases
uv run ukrscisumm gold --root .data-dev            # licenses, export
uv run ukrscisumm e2e --skip-fetch --root .data-dev   # silver, gold, funnel
uv run ukrscisumm e2e --report-only --root .data-dev  # only the funnel report
```

All commands take `--root DIR`, the data root holding `bronze/`, `silver/`, `gold/` and `quarantine/`. It defaults to `UKRSCISUMM_DATA_ROOT` from the environment or `.env`, else `.data/`. The batch commands also read `UKRSCISUMM_REMOTE` and `UKRSCISUMM_REMOTE_ITEMS` (see [Batches and the shared drive](#batches-and-the-shared-drive)).

Requires poppler (`pdftotext`, `pdfinfo`): `apt install poppler-utils` or `brew install poppler`.

## Data layers

The data root follows the Medallion architecture: bronze is raw data as fetched, silver is cleaned and joined records, gold is the product. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze. Data roots of the first pipeline version (`drive:v1`) use an older layout with `stone/` for the harvested metadata, `gold/` for the pairs, `platinum/` for the alignments and the benchmark, and `licenses/` at the top.

| Layer         | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bronze/`     | raw API responses and original files exactly as downloaded, one folder per repository item (see [Bronze](#bronze-prefilter---fetch)); `_metadata/` with the metadata of every item of every repository, no files, one folder per repository, rebuilt only by harvesting again (see [Harvest](#bronze-harvest)); `_prefilter/` with the candidate catalog; `_licenses/` with the raw license bundles and bitstreams of the items behind aligned pairs, one folder per item, the only network step after fetch. **Immutable:** fetched files are never edited or overwritten                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `silver/`     | `documents/{doc_id}/` for every distinct PDF, with `document.json` and, for a dissertation or autoreferat, its raw and clean pages, `text.json`, `meta.json`, `structure.json`, `check.json` and `diagnostics.json`; `_catalog.parquet` with every bronze file and the match keys of every document; `_batches/{name}.json` with the counts of every batch run (see [Batches](#batches-and-the-shared-drive)); `_funnel.json` and `_funnel.md` (see [Units and ids](#units-and-ids) and [Bronze -> silver](#bronze---silver)); `pairs/` with `edges.parquet` (candidate edges with features and scores), `pairs.parquet` (accepted and review pairs), `unmatched.parquet` (every document without an accepted partner, with a reason), `splits.parquet` (author-grouped splits) and `_pairs.md` (see [Pairs](#silver-pairs)); `alignments/` with the aligned examples with text and the pair list (see [Alignments](#silver-alignments)); `licenses.parquet` with the license of every aligned document |
| `gold/`       | `benchmark/examples.parquet` with source and target text and a manifest, and `analytics/` with the same keys and metrics **without source text** (see [Silver -> gold](#silver---gold))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `quarantine/` | documents that cannot be used at all (an unreadable or scanned PDF, too little Cyrillic, not Ukrainian, not really a dissertation or an autoreferat), one JSON file per document with the stage and reason. A missing partner is not a reason: it is an outcome of the pair step (`unmatched`). Quality problems are not quarantined: they are flagged                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local and private and excluded from Git. Only code, configuration, manual decisions and `gold/analytics/` are versioned.

## Configuration

`config/pipeline.toml`, one table per component, all keys required. `UKRSCISUMM_CONFIG` points to another file.

| Table         | Keys                                                                                                                                                                                                                                                                                          |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `[fetch]`     | `host` (repository of bare handles and uuids), `user_agent`, `pause_seconds` between requests, `page_size`, `timeout_seconds`, `retries` and `backoff_factor` for connection errors, 429 and 5xx, `workers` repositories harvested or fetched in parallel                                     |
| `[probe]`     | `timeout_seconds` and `retries` of a probe request (override `[fetch]`), `workers` probing repositories in parallel                                                                                                                                                                           |
| `[batches]`   | `max_gigabytes`, the largest total size of the PDFs of one batch, in 10^9 bytes; `transfers` and `checkers`, files rclone transfers and checks in parallel; `drive_pacer_min_sleep` and `drive_pacer_burst`, the pacing of Google Drive API calls                                             |
| `[pipeline]`  | `workers`, documents processed in parallel processes by the per-document steps                                                                                                                                                                                                                |
| `[roles]`     | `title_pages` searched for the title page, `min_title_chars`, `autoreferat_pages` range, `min_dissertation_pages`                                                                                                                                                                             |
| `[texts]`     | `min_page_chars` (median below it means a scan), `min_cyrillic`, `edge_lines` and `header_share` for running headers, `languages` lingua chooses from (ISO 639-1, with `uk`), `min_language_chars` of a page to label it, `min_ukrainian_pages` share below which a document is not Ukrainian |
| `[meta]`      | `title_pages` read for metadata                                                                                                                                                                                                                                                               |
| `[structure]` | `front_pages` holding annotations and ToC, `max_title_lines`, `max_preamble` of numbered conclusions                                                                                                                                                                                          |
| `[check]`     | `min_chapters`, `front_pages` searched for the sentence «Дисертацією є рукопис», `max_candidates` lines listed per mismatch report                                                                                                                                                            |
| `[pairing]`   | `year_window`, `accept_score`, `review_score`, `ambiguity_margin`, `near_duplicate` conclusions containment, `weights` of the scored features, `split_seed`, `train_share`, `validation_share`                                                                                                |
| `[align]`     | `min_alignment_similarity` below and `min_compression_ratio` at or below which an example is flagged                                                                                                                                                                                          |

Other human-edited files in `config/`: `pair_overrides.toml` (`[[accept]]` and `[[reject]]` tables with `dissertation`, `autoreferat` document ids and a `note`), `witnesses.toml` (the real cases `pairing-eval` checks) and `licenses.toml` (`[[deposit_license]]` by SHA-256 of `license.txt` and `[[rights_statement]]` patterns).

## Units and ids

Silver works on documents, one per distinct PDF, not on repository items. A dissertation and its autoreferat are often uploaded to different items, and one PDF can sit in several items, so the item is the unit of bronze only.

- **Document id**: `d-` and the first 12 hex digits of the file's SHA-256 from the bronze receipt, e.g. `d-3fa91c02be41`. It depends on content only, so it survives reruns and later fetches, unlike an id built from item names, which depends on which items happen to be fetched.
- **Ownership**: a PDF held by several items is one document. Its `owner` is the item whose `dc.contributor.author` the title page names (surname and first initial); the others go to `also_in`. Without such an author the owner is the only holder left with one dissertation and one autoreferat, else the earliest fetched. Only the owner contributes repository fields. `document.json` records how the owner was chosen (`owned_by`).
- **Pair id** (pair step): `p-` and the first 12 hex digits of the SHA-256 of both documents' hashes. A single dissertation, one without an accepted partner, takes `s-` and the hex digits of its document id in the same `pair_id` column. Nothing durable is keyed by it: manual decisions use document ids, frozen test assignments use author keys.
- **Autoreferats are parsed independently** of any dissertation; finding chapter summaries by chapter title needs the paired dissertation and is done by the align step.
- **Identity and quality**: silver checks identity (is this really a dissertation or an autoreferat?) and quarantines on failure; quality (complete, consistently numbered chapters and summaries) only flags, and the align step decides per pair.
- **Harvested and fetched fields**: an item's own metadata comes from `bronze/{item}/item.json`, its collection path from `bronze/_metadata/{netloc}/collections.json`, joined on the owning collection uuid of `bronze/{item}/collection.json`; the prefilter catalog joins harvested and fetched items on API root and item uuid.
- **Development subset**: every stage is developed on `.data-dev`, a data root of symlinks to the bronze items listed in `manifests/dev-subset.txt` (see [Development subset](#development-subset)). Thresholds and published counts come from full runs only.
- **Language**: detected per page in silver with lingua, the document language being the page majority; a document is quarantined when its share of Ukrainian pages is below `min_ukrainian_pages`. `dc.language` of the item is only reported next to it.

## Development subset

```bash
uv run ukrscisumm subset            # .data-dev from manifests/dev-subset.txt
uv run ukrscisumm subset --draw     # draw the list again from .data (a deliberate change)
```

`manifests/dev-subset.txt` lists about 500 bronze folders: every witness item, every item of the first snapshot (`data/handles1.txt`), the whole collection of council Д 41.086.01 of onua (same-day defenses), and whole author blocks. Blocks are drawn from the fetched prefilter candidates: first-author surnames are taken per repository and `role_guess` in the order of a SHA-256 seeded with 2026, until each stratum has its share of the target, and every candidate with a sampled surname in that repository joins, whatever its role, so cross-item pairs survive. The list only grows by explicitly added witnesses, so metrics stay comparable across runs.

`subset` links `.data-dev/bronze/_metadata` and `.data-dev/bronze/_prefilter` to the full root and adds one relative symlink per listed bronze folder, removing links to folders no longer listed. It never copies files and never changes `.data/`. Every command then runs unchanged with `--root .data-dev`, writing its silver to local disk. When `.data/` is a network mount without a local cache, poppler waits seconds per file; copy the listed items (without videos and archives) to local disk with a parallel `rclone copy` into `.data-local/` and link to it with `subset --source .data-local`. File names longer than 255 bytes cannot be stored on ext4, so such an item folder links back to `.data/`.

## Batches and the shared drive

The full data root does not fit on a laptop, so the per-document silver steps run one batch of raw items at a time, with the drive as the shared store. The data lives in the `UkrSciSumm` folder of a Google Shared Drive: `v1/` is the frozen first pipeline version and holds the only copy of the raw item folders (`v1/bronze/{item}/`, about 155 GB), and `v2/` is the data root of this version, laid out like a local data root without the raw items.

**Setup.** Install rclone (`brew install rclone`) and create a remote named `drive` with `rclone config`: storage `drive`, your own Google OAuth client id and secret (a Desktop app client of a Google Cloud project with the Drive API enabled), scope `drive`, «Configure this as a Shared Drive» with the project's Shared Drive, then `root_folder_id` set to the id of the `UkrSciSumm` folder (the last part of its URL), so paths read `drive:v1/...` and `drive:v2/...`. The remotes default to the values below; set them in `.env` to use others, such as local folders in tests:

```bash
UKRSCISUMM_REMOTE=drive:v2               # data root of this version on the drive
UKRSCISUMM_REMOTE_ITEMS=drive:v1/bronze  # the raw item folders
```

The harvested metadata and the prefilter catalog are finished inputs, copied into v2 once so that v2 never needs the old layer names of v1:

```bash
rclone copy drive:v1/stone drive:v2/bronze/_metadata
rclone copy drive:v1/bronze/_prefilter drive:v2/bronze/_prefilter
```

**Batches.** `batches` pulls the `receipt.json` of every raw item into the local `bronze/`, and cuts the items with a receipt into lists `manifests/batches/{repository}-{n:03d}.txt` of at most `[batches] max_gigabytes` of PDFs, in item order per repository. Items sharing a PDF stay in one batch, since `classify` chooses the owner of a shared document among all its holders; such a group belongs to the repository of its first item, and a group over the limit is a batch of its own. Unfinished items have no receipt and join no batch. The lists are versioned.

**A batch run.** `silver --batch NAME [--refresh]`:

01. pulls `bronze/_metadata/` and `bronze/_prefilter/` from `UKRSCISUMM_REMOTE`, incrementally, and keeps them;
02. pulls the JSON files and the PDFs of the batch's items from `UKRSCISUMM_REMOTE_ITEMS`, with `--drive-acknowledge-abuse`, since Google Drive refuses PDFs it flags as malware or spam otherwise; a PDF whose name is longer than the 255 bytes ext4 allows is stored under a shortened name, its start, a hash of the whole name and `.pdf` (`fetch.stored_name`), while receipts and `document.json` keep the full name; other files, such as videos and archives, stay on the drive;
03. runs `classify`, `texts`, `meta`, `structure` and `check` on the batch's items and documents only, `--refresh` passing to every step;
04. writes `silver/_batches/{name}.json`: items, PDF files, documents, documents per role, dissertations and autoreferats per status (`ok`, `quarantined`, `incomplete`) and quarantined documents per step and reason;
05. mirrors the batch to `UKRSCISUMM_REMOTE` with `rclone sync`: `silver/documents/{doc_id}/` and `quarantine/{doc_id}.json` of each of its documents and its summary end up there exactly as they are locally, deletions included, so a document a rerun moves between silver and quarantine leaves no stale copy; documents of other batches are never touched;
06. deletes the PDFs locally. The JSON files of the items stay, for the global steps;
07. records the finished batch in `silver/_batches/_pushed/{name}.json`, which stays local.

A failure stops the run before the push and leaves the PDFs, so the next run of the batch resumes without downloading them again. One person runs batches at a time; `silver/_stages/` holds the last run only and stays local. A rerun without `--refresh` skips the documents whose outputs exist locally; on a laptop that did not run the batch, they are processed again. After a change to a step, rerun the affected batches with `--refresh`.

**All batches.** `run-batches [--refresh]` runs every list of `manifests/batches/` in name order like `silver --batch`, skipping the batches recorded in `silver/_batches/_pushed/`, so after a stop or a failure the same command resumes with the first unfinished batch. The first failing batch stops the run. The transfers overlap the steps: while one batch is processed, the next is pulled and the previous is pushed, so the PDFs of up to three batches can be on disk at once. A batch is pushed only after the previous push finished; when a push fails, the run stops before the next push, and the batch processed meanwhile keeps its PDFs and outputs for the rerun. With `--refresh` every batch runs again. After the last batch, `silver --global-only` runs steps 6 to 8 (catalog, pair, align) over the silver outputs; plain `silver` would revisit steps 1 to 5, whose PDFs the batches deleted.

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

## Bronze: harvest

```bash
uv run ukrscisumm harvest [--source manifests/dspace-repositories.txt] [--refresh]
```

Every API root of the manifest is harvested into `bronze/_metadata/{netloc}/`, `workers` repositories at a time, each with its own polite session. Only metadata is fetched, no files and no decisions:

- `collections.json`: every collection with its handle, name and `path` through the community tree, «Університет > Дисертації та автореферати > Д 64.051.13», from `core/communities` and `core/collections` with `embed=parentCommunity`
- `items.jsonl.gz`: one record per item, `uuid`, `handle`, owning `collection`, `modified` and `metadata` as `{field: [values]}` without `dc.description.provenance`, from the discovery search with `embed=owningCollection`
- `receipt.json`: API root, start and end time, items expected by the search and written, collections; written last, so it marks a finished harvest

Items are listed in `dc.date.accessioned` order, so items added during the harvest go to the end and earlier pages stay put. Every page is appended to `items.partial.jsonl` on arrival, so an interrupted harvest continues after its last complete page; finished repositories are skipped unless `--refresh` is given. All 29 repositories hold about 670k items, about 6.7k pages of 100; the largest takes about 1.3 h. Run it in the background:

```bash
nohup uv run ukrscisumm harvest > harvest.log 2>&1 &
```

## Bronze: prefilter -> fetch

`uv run ukrscisumm bronze` runs both steps over the harvested metadata; each step is also its own command.

### 1. `prefilter`

Flags the harvested items that may be a dissertation or an autoreferat, favouring recall, offline. Server-side filtering cannot reach high recall: only 14 of the 29 repositories have an item type facet, and `dc.type` alone misleads ("Thesis" and "Abstract" mostly mean conference abstracts, many dissertations are typed "Other" or nothing). Every signal is a case-insensitive pattern over Ukrainian, Russian and English spellings:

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

Output in `bronze/_prefilter/`: `catalog.parquet` with every harvested item (repository, API root, uuid, handle, title, type, authors, date, language, collection path, one column per signal and exclusion, `signals`, `role_guess`, `is_candidate`; no abstracts), so non-candidates can be audited for recall; `report.json` and `report.md` with candidates per repository and role, per signal how many candidates it fired on and on how many alone, items dropped per exclusion, and unfinished harvests.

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
- the original PDFs, unchanged; other files, such as videos and archives, are listed in `bitstreams.json` but not downloaded
- `receipt.json`: what was fetched, from where, when, SHA-256 of each downloaded file and whether its MD5 matches the repository checksum

An item counts as fetched only once `receipt.json` is written, so an interrupted run is simply restarted: finished items are skipped and a half-done one is refetched. Requests pause `pause_seconds` and retry transient failures with exponential backoff. A collection of 300 items is about 1500 requests, about an hour; run it in the background:

```bash
nohup uv run ukrscisumm fetch --collection 123456789/23532 > fetch.log 2>&1 &
```

## Bronze -> silver

`uv run ukrscisumm silver` runs steps 1 to 8: steps 1 to 6 below, then [`pair`](#silver-pairs) and [`align`](#silver-alignments); each step is also its own command. Steps 1 to 5 work per document. A step that rejects a document writes `quarantine/{doc_id}.json` with the stage and reason; the document keeps its folder, whose `document.json` says what the file is. A step lists the documents that are not quarantined, plus those it quarantined itself and those a later step quarantined, which passed it, so a fix upstream can release a document. Any other error is logged and recorded in `diagnostics.json`; the document stays in silver. Every step records the outcome per document in `silver/_stages/{step}.json`: `ok`, `skipped` (stays in silver, goes no further), `skipped_existing` (output from an earlier run), `quarantined` or `error`.

Steps are incremental: a document whose output exists, or that the step quarantined before, is skipped unless `--refresh` is given; a refreshed document that now passes leaves quarantine. After a code change in an earlier step, refresh the later ones too (`check --refresh` rereads the structure). Outputs are written atomically, and documents run in a pool of `[pipeline] workers` processes.

01. **`classify`**: every PDF listed in a bronze receipt is grouped by SHA-256 into a document, read once, given an owner (see [Units and ids](#units-and-ids)) and assigned dissertation, autoreferat, review or other. Signals, most reliable first, the first that answers wins: title page text («Автореферат дисертації…» and «Реферат дисертації…», the autoreferat of the current doctor of sciences procedure, «Дисертація на здобуття…», «Кваліфікаційна наукова праця», «ВІДГУК офіційного опонента», «РЕЦЕНЗІЯ… на дисертаційну роботу», and «Загальна характеристика роботи» opening an autoreferat without a title page), file name (`dis_`, `Diss`, `Диссер`, `dysertatsiia`, `_KD`, `_DD`; `aref_`, `Ref_`, `AR-`, `avtoref`, «реферат», `_AKD`, `_ADD`; «Відгук», «Рецензія», `vidhuk`, `retsenz`), the bitstream's `dc.description`, and as a last resort the item's prefilter `role_guess` for its single PDF (vote `repository`). Administrative papers («Висновок кафедри», «Облікова картка», «Рішення… ради», «Протокол», «Стенограма») are `other` before the dissertation patterns are tried. The page count is recorded as a vote that may confirm a role but never decides one, and a PDF below `min_dissertation_pages` is never a dissertation. Every PDF gets `silver/documents/{doc_id}/document.json` with the owner, `also_in`, the title page, the role, the deciding signal and every vote; reviews and other files are recorded as `skipped` and go no further. A document whose holders changed since its `document.json` was written (a later fetch found it in one more item) is classified again. The role counts of every item are logged; no item is quarantined for lack of a partner.
02. **`texts`**: every dissertation and autoreferat on its own, `pdftotext -layout` page by page. Pages whose Cyrillic came out at shifted codepoints are repaired (`glyphs.fix_glyphs`), and pages of old 8-bit Cyrillic fonts that came out as cp1251 read as cp1252 («ÓÊÐÀ¯ÍÑÜÊÈÉ» for «УКРАЇНСЬКИЙ», most letters in À..ÿ) are read back as cp1251 (`glyphs.recode_cp1251`, listed in `recoded_pages`); text in Hungarian or another Latin script with accents keeps them, and a Latin «i» inside a Cyrillic word, which LaTeX documents typeset with the T2A encoding print in «Змiст» and «роздiлу», becomes the Ukrainian «і» (`glyphs.fix_latin_i`); without it no heading pattern matches. The clean text drops page numbers, running headers and footers, and debris: lines without a word of 3 letters that are lone numbers, axis ticks (evenly spaced numbers), formula fragments or spread over layout columns. Table rows («ЄС 2966 2817 2937», at least two numbers with a decimal separator or two digits, not evenly spaced) are kept. Before indentation is squashed, the lines that start a paragraph are recorded: indented beyond the page's most common indent, or following a blank line unless blank lines separate most lines of the page. Every clean page with at least `min_language_chars` characters is labelled by lingua among `languages`. Quarantined, in this order, each document alone and never its partner: an unreadable PDF (`unreadable_pdf`), a scan (`needs_ocr`, median characters per page below `min_page_chars`), too little Cyrillic (`low_cyrillic`), and fewer Ukrainian pages than `min_ukrainian_pages` (`not_ukrainian`). Output in the document folder: `raw.jsonl` (`{"page", "text"}` per PDF page), `clean.jsonl` (`{"page", "text", "paragraphs", "lang", "lang_uk"}`: indexes of the clean lines that start a paragraph, the page language and the Ukrainian confidence, both null on short pages), `diagnostics.json` and, last, `text.json` (document language as the page majority and the share of labelled pages per language).
03. **`meta`**: metadata of the document's own title pages and of its owner item (`bronze/{owner}/item.json`, the council from the full collection path in `bronze/_metadata/{netloc}/collections.json`), every field `{"value", "provenance", "source"}`. A role reads only the fields it can state: the council, defense date and place of work are on autoreferat title pages only, the title, supervisor, UDC, author, specialty, degree and year on both. When sources disagree one value is chosen by a fixed priority and all candidates go to `conflicts`. `keys` holds the match keys: `author_key` (folded surname and initials: и, і, ы, ї become і; е, є, э, ё become е; ь, ъ and apostrophes are dropped; «Мичурин» and «Мічурін» are equal; initials О and А count as compatible), the same from the title page and from the repository, `title_key` (lowercase, without quotes, punctuation and suffixes like «: дис. … канд.»), `supervisor_key`, `udc` and `udc_key`. Some repositories (`vntu`) spell authors in Latin, so the title page author wins. Nothing is quarantined. Output: `meta.json`.
04. **`structure`**: with the parser of the document's role. A dissertation: annotations, ToC, introduction, chapters with headings, body, conclusions and references, general conclusions with numbered points, bibliography, appendices. An autoreferat, from its own markers only («У першому розділі…», «Розділ перший…», «У розділі 3…»): general characteristic with the stated chapter count, chapter summaries, conclusions, publications, annotations. Every section keeps `start`/`end` character offsets into the clean pages joined with `"\n"` (`storage.read_text`) and its page range. Output: `structure.json`.
05. **`check`**: two levels. *Identity* quarantines: a dissertation has at least `min_dissertation_pages` pages and a ToC or a chapter (`not_a_dissertation`); an autoreferat has a general characteristic, a main content section or the sentence «Дисертацією є рукопис» on its first pages (`not_an_autoreferat`). *Quality* only flags: a dissertation has at least `min_chapters` chapters numbered 1..n, an autoreferat has summaries numbered 1..k and k equal to the stated chapter count; the ToC chapter count is reported, not flagged. Output: `check.json`. The chapter and summary mismatch report needs a pair and is written by `align`.
06. **`catalog`**: `silver/_catalog.parquet`, one row per bronze file: a PDF with its document, owner (`is_owner`), `also_in`, role, status (`ok`, `quarantined` with the stage and reason, `skipped` for reviews and other files, `incomplete`), language and Ukrainian page share, `dc_language`, identity and quality outcome, every match key, title page title, supervisor, UDC, defense year and date, degree, specialty, council, field, collection path and chapter counts; a `.doc` or a video with its `format` only; an item without files as one row of format `none`. The document columns repeat on every holder of a shared PDF.

`e2e` ends with `silver/_funnel.json` and `_funnel.md`: per repository the harvested items, prefilter candidates, bronze items (without files), files and PDFs, documents by role and status, flagged documents, the files by format, the quarantined documents by step and reason and, once `pair` has run, edges, pairs, unmatched documents by reason and examples.

## Silver: pairs

`uv run ukrscisumm pair`, silver step 7, pairs the dissertations and autoreferats that passed the identity check, one row per owner document of the catalog, and writes `silver/pairs/`.

01. **Candidates (blocking)**: an author block joins autoreferats and dissertations on the folded surname, from either key source, with compatible initials and defense years within `year_window` (a missing year passes), across repositories; a title block joins on an equal title or a shared signature of the three longest words, for authors whose names were extracted badly. `edges.parquet` has the pair and the block that found it.
02. **Features**: each metadata feature is agree, disagree or missing. Vetoes: `is_degree_veto` and `is_specialty_veto` (a candidate dissertation and a doctoral autoreferat are two works). Scored, on the evidence of the PDFs only: `title` (character 3-gram overlap or word overlap of the title page titles), `author` (full names), `supervisor`, `udc`, `chapter_titles` (share of dissertation chapter titles found in the autoreferat) and `conclusions` (share of the autoreferat's character 5-grams found in the dissertation's conclusions). Reported only: `is_council_equal`, `defense_year_gap` (within one council many works agree on both), the repository title, `chapters_agree`, and the provenance flags `is_same_item`, `is_same_collection`, `is_same_repository`.
03. **Score**: zero when vetoed, else the weighted mean of the scored features observed on both sides.
04. **Matching**: manual decisions first (`config/pair_overrides.toml`: accepted pairs leave the graph, rejected edges are removed), near duplicates (two versions of one text, conclusions containment of at least `near_duplicate`) fold into the better one as `variants`, then edges are taken in descending score while both endpoints are free. An assigned edge is `accepted` at `accept_score` with a margin of at least `ambiguity_margin` over the best competing edge of either endpoint, `review` from `review_score`, else not a pair. A maximum weight assignment would prefer two mediocre pairs to one excellent pair.
05. **Outputs**: `pairs.parquet` (`pair_id`, `slug`, both document ids, score, margin, decision, `source` score or override, the scored features, `variants`); `unmatched.parquet` with the reason `review`, `vetoed`, `ambiguous`, `below_threshold`, `partner_unsupported_format` (the owner item holds a `.doc` or `.docx`), `partner_not_fetched` (the harvest holds an item of the same repository with a compatible author that bronze lacks; the row names its handle and prefilter signals in `harvested_handle`, `harvested_is_candidate` and `harvested_signals`, so a missed candidate measures prefilter recall) or `no_candidate`, with the best rejected candidate; `singles.parquet` (`pair_id`, `dissertation`) with every unmatched dissertation, which align turns into an example of its own annotation; `splits.parquet` for the accepted pairs and the single dissertations; `_pairs.md` with the counts and the review queue for filling in the overrides. Nothing is fetched as a consequence.
06. **Splits**: all pairs and single dissertations of one folded author key share a split, assigned by a hash of the key with `split_seed`. Authors in `test_authors.toml` of the data root (`is_published` and the frozen test `authors`, folded author keys; kept on the drive as `drive:v2/test_authors.toml`, not in the repository, because the keys name real people) stay in test; once `is_published` is set the hash puts nobody else into test. `pair` and `dataset-release` refuse a data root without the file; copy it with `rclone copy drive:v2/test_authors.toml <data root>/`, or create an unfrozen one (`is_published = false`, `authors = []`) for a development root.

`uv run ukrscisumm pairing-eval` scores the calibration set and the witness cases against `silver/pairs/` and writes `metrics.json` and `report.md`. Known positives are items holding exactly one dissertation and one autoreferat; hard negatives are every other edge of such a document and the crosses of two known positives with the same council and defense year; overrides add labelled edges. Thresholds are set on the full silver catalog only.

## Silver: alignments

`uv run ukrscisumm align`, silver step 8, writes `silver/alignments/`. For every accepted pair, the autoreferat chapter summary k against dissertation chapter k (body and chapter conclusions); when markers are missing or misnumbered, the summary is found by the start of the chapter title (`method` is `title`). The autoreferat conclusions against the dissertation conclusions, as a whole and point by point when both are numbered alike. The dissertation, from the introduction to the general conclusions, against the Ukrainian annotation of the autoreferat (`method` is `section`). Every single dissertation, such as a PhD, which has no autoreferat, gives the same source against its own Ukrainian annotation (`method` is `own_annotation`, `pair_id` its `s-` id); with an accepted pair, the autoreferat's annotation is used, since the two are near copies. Both annotation targets drop the bibliographic reference they open with («Прізвище І. Б. Назва. – Кваліфікаційна наукова праця на правах рукопису. Дисертація на здобуття … – Місто, 2025.») and everything from «Ключові слова» on, which also cuts off an abstract in another language the parser did not separate. A span is serialized from the silver clean text and reflowed: a hyphen at a line break is removed only when the word occurs unbroken elsewhere in the document (so «нормативно-правових» keeps its hyphen), wrapped lines of a paragraph are joined, paragraph starts become blank lines. Offsets and pages refer to the clean text. Per example: lexical similarity, compression ratio, number support (share of target numbers found in the source), the language of both sides (examples with another language are dropped and counted), footnote-like and short debris lines, and `warnings`: `low_similarity` below `min_alignment_similarity` and `low_compression` when `compression_ratio` is at or below `min_compression_ratio`, such as a summary longer than its chapter or a target copied from its source, as autoreferat conclusions usually are; flagged examples are kept. `alignments/pairs.parquet` lists the aligned pairs and single dissertations with their items (`autoreferat`, `summaries` and `is_chapters_match` are null for a single), `_mismatch.md` the pairs whose summaries do not match their chapters.

## Silver -> gold

`uv run ukrscisumm gold` runs two steps; each is also its own command.

01. **`licenses`**: for every item holding a document of an aligned pair or single dissertation, `bronze/_licenses/{item}/` gets `bundles.json` (every bundle with its bitstreams and their metadata), the `LICENSE` and `CC-LICENSE` bitstreams and, last, `receipt.json`; items with a receipt are skipped, `--refresh` fetches again, `--skip-fetch` reads what is on disk. `silver/licenses.parquet` has one row per document: `license_id` (SPDX, `all-rights-reserved` or `unknown`), `license_uri`, `license_source` (`bitstream_metadata`, `cc_bundle`, `item_metadata`, `rights_statement`, `deposit_license` or `none`), `rights_statement`, `deposit_license_sha256`, `allows_redistribution`, `allows_derivatives`, `allows_commercial`, `requires_attribution`, `requires_share_alike`, `license_conflict` and `item_changed`. The most specific source of the owner wins; when sources or items disagree the more restrictive license is kept and the conflict flagged. A deposit agreement grants the public nothing unless `config/licenses.toml` says otherwise. `unknown` is never treated as redistributable. `bronze/_licenses/_report.json` counts licenses per repository and lists each distinct deposit agreement with an example text for review.
02. **`export`**: `gold/benchmark/examples.parquet` (one row per example with source and target text, offsets, flags, split, metadata and both license ids with the five booleans, each the AND of both sides; for a single dissertation the dissertation's license alone decides and the autoreferat license is null), `gold/analytics/examples.parquet` and `gold/analytics/pairs.parquet` (the same keys and metrics, lengths and extractive coverage and density, no text), and `gold/benchmark/manifest.json` with the code revision, config hash, catalog and pairs revisions, poppler versions, the numbers of pairs and single dissertations and the example counts per split, task and license pair. Whether an excerpt under a no-derivatives license is a derivative is a legal question; the flags record the terms and do not answer it.

## Modules

| Module                                                                 | Contents                                                                                                  |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `cli`                                                                  | typer commands                                                                                            |
| `settings`                                                             | `config/pipeline.toml` and environment settings                                                           |
| `models`                                                               | pydantic models of the files the pipeline itself reads back: receipts, documents, meta, structure, checks |
| `pipeline`                                                             | data layers, `run_step`, quarantine, diagnostics                                                          |
| `harvest`                                                              | harvest of repository metadata                                                                            |
| `prefilter`                                                            | candidates among the harvested items                                                                      |
| `fetch`                                                                | DSpace client, collection listing, fetch                                                                  |
| `repositories`                                                         | probe of repositories for a DSpace REST API                                                               |
| `subset`                                                               | development subset: draw the list, link `.data-dev`                                                       |
| `batches`                                                              | batch lists, batch runs and the sync with the drive                                                       |
| `classify`, `texts`, `meta`, `structure`, `check`, `catalog`, `funnel` | the silver steps and the funnel                                                                           |
| `document`, `sections`, `dissertation`, `autoreferat`                  | structure parsing                                                                                         |
| `keys`                                                                 | author, title and UDC match keys                                                                          |
| `edges`, `matching`, `splits`, `calibration`                           | blocking, features, scores; matching and outputs; splits; calibration and witnesses                       |
| `align`, `licenses`, `export`                                          | alignment and the mismatch report; license fetch and normalization; benchmark and analytics               |
| `pdf`, `glyphs`, `text`, `degrees`, `storage`                          | poppler wrapper, font repair, Ukrainian text helpers, degrees and councils, JSON files                    |
