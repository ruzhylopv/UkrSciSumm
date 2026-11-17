# Data

For the initial data mining stage, we use the Medallion architecture for the pipeline. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze.

## /bronze — raw sources

API responses and original files exactly as downloaded, one folder per document: `bronze/{doc_id}/item.json`, `collection.json`, `bitstreams.json`, the original PDFs and `receipt.json`.
`receipt.json` holds the source URL, handle, download time and SHA-256 of each file; degree, specialty, field and defense year are derived in silver (`meta.json`). See `src/ukrscisumm/README.md` for the pipeline commands.
**Immutable:** files are never edited or overwritten.

## /silver — extracted and structured text

Normalized text with the recovered document structure:

- `dissertation.json` — annotation (UK/EN), table of contents, introduction, chapters (`n`, `title`, `headings`, `body`, `conclusions`), general conclusions, bounds of the bibliography and appendices;
- `autoreferat.json` — general characteristic, per-chapter summaries, numbered conclusions, list of publications, annotations (UK/RU/EN);
- every section keeps its bounds: page range and character offsets into the clean pages joined with `\n` (`ukrscisumm.storage.read_text`). Reviews are out of scope for now;
- `diagnostics.json` — extractor/parser versions, SHA-256 of the input PDFs, encoding fixes applied, Cyrillic ratio, what the structure parser found and missed, and the `gate` before gold.

Steps 1 and 2 already guarantee exactly one dissertation and one autoreferat with extracted, non-scanned text; the gate (step 5) then requires a parsed structure, at least 2 chapters and one autoreferat chapter summary per dissertation chapter. Documents that fail stay in silver, flagged, so the parser can be improved and rerun; gold takes only those that pass. `silver/_gate.md` lists the failures, chapter/summary mismatches first, with what was found on each side.

## /gold — analysis-ready data

- `benchmark/pairs.jsonl` — aligned examples (chapter → summary, chapter → results, dissertation → annotation) with quality flags;
- `analytics/*.parquet` — per-chapter and per-document metrics (length, compression, extractive coverage/density, baseline ROUGE) joined with metadata. **Contains no source text.**

## /quarantine

Documents that cannot be used at all (no dissertation/autoreferat pair, a scanned PDF, too little Cyrillic), one JSON file per document with the reason. Parsing problems are not quarantined: see the gate above.

## Copyright

Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local/private and excluded from Git. Only code, metadata, manual annotations and `gold/analytics` are versioned.
