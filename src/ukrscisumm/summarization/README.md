# Scientific section summarization

Summarize extracted Ukrainian dissertation sections through the shared LLM interface.

## Usage

Run on a prepared inference machine; see [LLM setup](../llm/README.md).

```python
from ukrscisumm.llm import create_llm, load_model_config
from ukrscisumm.summarization import (
    create_summarizer,
    load_section,
    load_summarization_config,
)

llm = create_llm(load_model_config("config/lapa.toml"))
llm.load()
section = load_section(
    "data/silver/DOC_ID/dissertation.clean.jsonl",
    start=12000,
    end=34000,
    document_id="DOC_ID:section_1",
)
config = load_summarization_config("config/summarization.toml")
result = create_summarizer(llm, config).summarize(section)
print(result.text)
```

Use offsets from the silver structure JSON. `load_section()` preserves existing text
and page positions. Plain strings are also accepted, without PDF provenance.
`result.source_references` identifies evidence; `result.document.lookup(source_id)`
retrieves it. `result.to_dict()` exports settings, usage and execution metadata.

## Batch command

`ukrscisumm summarize` runs this pipeline over a JSONL request file, one worker per GPU:

```bash
uv run --locked --extra inference ukrscisumm summarize --input requests.jsonl \
  --output-dir runs/summaries --shard-index 0 --shard-count 1
uv run --locked ukrscisumm merge-summaries --input requests.jsonl \
  --output-dir runs/summaries --shard-count 1
```

A request is `{"id": ..., "text": ...}` or a silver span
`{"id": ..., "pages_path": ..., "start": ..., "end": ..., "heading_starts": [...]}` with
`pages_path` relative to the request file. Worker i takes the requests whose position
modulo `--shard-count` equals i and appends one record per request to its own shard file,
recording failures and continuing; `--resume` skips completed requests and retries
failed ones. Each worker writes a manifest with configuration hashes, versions, Git
revision, Slurm allocation, and runtime. `merge-summaries` writes `summaries.jsonl` in
request order and `summaries.report.json`, and exits with 1 when a request failed or has
no record. `--check-only` validates requests, sources, existing shards, and the cached
tokenizer without weights. `--adapter-path` and `--model-id` select a LoRA adapter or a
Full SFT export; `--prompt-version` writes plain summaries with the fine-tuning prompt
instead. Records hold summaries and source locators, never source text. JUPITER
templates are in [docs/JUPITER.md](../../../docs/JUPITER.md).

## Strategies and budgets

- `direct`: one request for the full section; fails if it exceeds the budget.
- `hierarchical`: Chonkie chunks, independent map extractions, recursive reduction.
- `auto`: direct when the full request fits, hierarchical otherwise.

Settings live in [config/summarization.toml](../../../config/summarization.toml).
Chunk size, overlap, map/reduce/final output budgets, retries and reduction levels
are configurable. Defaults are starting values, not measured optima.

Every request uses native tokenization and the model's chat template:

```text
prompt_tokens <= max_input_tokens
prompt_tokens + output_reserve + safety_margin <= min(model_context, max_context_tokens)
```

Input is never silently truncated. JSON output is validated; malformed responses
retry within the configured limit. Each reduction level must decrease prompt size.
For comparisons, keep sections, checkpoint revision, prompts and decoding settings
fixed, changing only `strategy`.

## Prompts and provenance

Current prompts are **examples**, stored as UTF-8 `.txt` files in
[prompt_templates/example-uk-scientific-v1](prompt_templates/example-uk-scientific-v1).
`system.txt` defines the objective/schema; the other files define stage instructions.
Results record `PROMPT_VERSION`; use a new directory/version when changing prompts.

[prompt_templates/example-uk-section-summary-v1](prompt_templates/example-uk-section-summary-v1)
is a separate plain-text section summary instruction used for LoRA training and for
base versus fine-tuned comparisons. `section_summary_messages(document, version)`
builds it; the version is always explicit. See [training](../training/README.md).

Chonkie uses the prepared native tokenizer. Chunks retain verified original offsets,
source IDs and known pages. Overlap reuses source IDs and is omitted when unsafe.
Lossy source decoding fails explicitly. Chunking preserves extracted characters but
cannot reconstruct damaged PDF equations or guarantee indivisible formulas/tables.

## Optional formula extraction

Docling formula enrichment is a separate review step. On the execution machine,
install the extra and prepare artifacts using [Docling's offline setup](https://docling-project.github.io/docling/usage/advanced_options/):

```bash
uv sync --locked --extra ingestion
HF_HUB_OFFLINE=1 uv run --locked --extra ingestion python scripts/extract_docling.py \
  dissertation.pdf .artifacts/docling/pilot-01 --artifacts-path /cache/docling-models \
  --first-page 1 --last-page 20 --device cuda
```

Page bounds are inclusive. Full-page OCR is off unless `--ocr` is supplied.
Outputs include native JSON, formula candidates, crops and PDF page/bbox metadata.
Candidates are `unverified`; empty output is `unrecognized`. Unchanged extraction
has `latex=null`. Review against the PDF before use. Docling offsets are separate
from Poppler offsets; conversion into `DocumentSection` spans is not implemented.

## Tests and limitations

```bash
uv run --locked pytest
uv run --locked ty check src/ukrscisumm/llm src/ukrscisumm/summarization tests
```

Tests use fake backends and require no GPU, network, credentials or model weights.
Real Lapa/Docling quality and GH200 execution remain unverified. Source IDs enable
traceability but do not prove factual support. Execution within a worker is sequential;
batched generation, serving and evaluation metrics are outside this implementation. A trained LoRA adapter
is used by setting `adapter_path` in the model configuration.
