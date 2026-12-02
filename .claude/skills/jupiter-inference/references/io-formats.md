# Inference input and output formats

Implemented in `src/ukrscisumm/inference.py`; command help:
`uv run --locked ukrscisumm summarize --help`.

## Request file

UTF-8 JSONL, one object per line, blank lines ignored, `id` unique. Line order fixes the
shard assignment (worker i takes positions i, i + n, ...) and the merged output order.
Validation errors name the file and line but never echo values.

Text section, used as given:

```json
{"id": "dis-0042:ch2", "text": "РОЗДІЛ 2 ..."}
```

Silver span, read with `summarization.load_section` from clean pages written by the
pipeline, which keeps PDF page locators:

```json
{"id": "dis-0042:ch2", "pages_path": "silver/dis-0042/clean.jsonl", "start": 18234, "end": 61002, "heading_starts": [18234, 30120]}
```

- `pages_path`: absolute, or relative to the request file's directory.
- `start`, `end`: global offsets into the joined clean text (structure parser offsets),
  `0 <= start < end <= length`.
- `heading_starts`: optional global offsets of subsection headings inside the span.

Unknown keys are rejected. A span outside the text fails `--check-only` and is recorded as
a failed request in a run.

## Options that change the task

- Default: scientific summarization with `config/summarization.toml`; `--strategy`
  overrides `direct`, `hierarchical` or `auto`.
- `--prompt-version <v>`: one plain-text summary with the section summary prompt used for
  fine-tuning (`summarization/prompt_templates/`), generated through the backend
  with `config/lapa.toml` decoding; `--max-new-tokens` changes the limit.
- `--adapter-path`, `--model-id`, `--revision`, `--model-config` select the checkpoint;
  `--local-files-only` is always added by the job script.

## Output directory

| File                                   | Writer             | Content                                                                   |
| -------------------------------------- | ------------------ | ------------------------------------------------------------------------- |
| `summaries.shard-XX-of-YY.jsonl`       | worker XX of YY    | one record per attempt, flushed per line                                  |
| `summaries.shard-XX-of-YY.run-ID.json` | each worker launch | manifest: status, configuration, hashes, versions, Slurm, runtime, counts |
| `summaries.jsonl`                      | `merge-summaries`  | latest record per request, in request order                               |
| `summaries.report.json`                | `merge-summaries`  | counts, first failed and missing ids, missing or incomplete shard files   |

`ID` is `SLURM_JOB_ID`, or `local-<UTC time>` outside Slurm.

Record:

```json
{"id": "...", "task": "scientific", "status": "completed", "result": {...}, "error": null,
 "elapsed_seconds": 41.2, "runtime": {"model_id": "...", "device": "cuda:0", "dtype": "torch.bfloat16", "revision": "<commit>", "adapter_path": null},
 "slurm_job_id": "123456", "shard": {"index": 0, "count": 4}}
```

- Scientific `result`: `SummarizationResult.to_dict()` with text, strategy, model and prompt
  versions, document hash, source locators (offsets and PDF pages, never source text),
  configuration, notes, token usage, chunks and invocation steps.
- `section-summary` `result`: text, model id, prompt version and SHA-256, document id and
  SHA-256, source start, token counts, `max_new_tokens`.
- Failed record: `result` is null and `error` holds the exception repr; the job log
  shows only the exception type.

Manifest `status` is `running` while a worker runs, then `completed` or `failed` (worker
stopped early, for example model loading failed). A manifest still `running` after the
job ended means the process was killed (timeout, OOM, node failure).

## Merge semantics

The last record of an id wins, so a retried failure replaces the earlier attempt. A record
in a shard that does not own its id raises an error (edited shards or a changed request
file). `merge-summaries` exits 1 when any request failed or has no record; the batch job
propagates that exit code.
