# Data

For the initial data mining stage, we use the Medallion architecture for the pipeline. Each layer is derived only from the previous one, so silver and gold can always be rebuilt from bronze.

## /bronze — raw sources
Original PDFs exactly as downloaded, one folder per document: `bronze/{doc_id}/dis.pdf`, `aref.pdf`, `meta.yaml`.
`meta.yaml` holds the source URL, registration number, degree, specialty, field, defense year, download date and SHA-256 of each file.
**Immutable:** files are never edited or overwritten.

## /silver — extracted and structured text
Normalized text with the recovered document structure:
- `dissertation.json` — annotation (UK/EN), table of contents, introduction, chapters (`n`, `title`, `headings`, `body`, `conclusions`), general conclusions, bounds of the bibliography and appendices;
- `autoreferat.json` — general characteristic, per-chapter summaries, numbered conclusions, list of publications, annotations (UK/RU/EN);
- every section keeps its bounds: page range and character offsets into the clean pages joined with `\n` (`ukrscisumm.storage.read_text`). Reviews are out of scope for now;
- `diagnostics.json` — extractor/parser version, encoding fixes applied, Cyrillic ratio, number of chapters found in each document.

## /gold — analysis-ready data
- `benchmark/pairs.jsonl` — aligned examples (chapter → summary, chapter → results, dissertation → annotation) with quality flags;
- `analytics/*.parquet` — per-chapter and per-document metrics (length, compression, extractive coverage/density, baseline ROUGE) joined with metadata. **Contains no source text.**

## /quarantine
Documents that failed a quality gate (e.g. a scanned PDF, too little Cyrillic, a chapter-count mismatch between the dissertation and the autoreferat), one JSON file per document with the reason.

## Copyright
Dissertations and autoreferats are copyrighted works. `bronze/`, `silver/`, `gold/benchmark/` and `quarantine/` are kept local/private and excluded from Git. Only code, metadata, manual annotations and `gold/analytics` are versioned.