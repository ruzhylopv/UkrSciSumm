# Summary evaluation

Scores model summaries of the test split of a dataset release against the references with
lemmatized ROUGE-1/2/L, chrF++ and windowed BERTScore. It aggregates them per task with
clustered bootstrap intervals and compares trained models with the base model baseline.
A separate check compares the summaries with their source texts (faithfulness).
The design, refusal rules and reporting protocol are in
[docs/EVALUATION.md](../../../docs/EVALUATION.md). The dataset release that freezes the
train, validation and test files is `ukrscisumm.release`, outside this package.

## Quick start

```bash
uv sync --locked --extra evaluation
```

Cut a release from the existing split assignment (`silver/pairs/splits.parquet`). The
source length limit is counted with the Lapa tokenizer from local files; train and validation
examples whose formatted prompt and summary exceed `max_seq_length` of `--training-config`
(default `config/lora.toml`) are dropped as well:

```bash
uv run --no-sync ukrscisumm dataset-release --root <data root> --version <version> \
  --task chapter_summary --task conclusions --max-source-tokens <n> \
  --output-dir <dir>/<version> --local-files-only
```

Generate predictions for `<dir>/<version>/test/requests.jsonl` with `ukrscisumm summarize`
and `merge-summaries`, then score them on the test split:

```bash
uv run --no-sync ukrscisumm evaluate --dataset <dir>/<version> --predictions <prediction run>
uv run --no-sync ukrscisumm evaluate --dataset <dir>/<version> --predictions <prediction run> \
  --metrics rouge,chrf
uv run --no-sync ukrscisumm evaluate --dataset <dir>/<version> --predictions <prediction run> \
  --check-only --local-files-only
```

Compare trained models with the baseline:

```bash
uv run --no-sync ukrscisumm compare-evaluations --baseline runs/base/evaluation \
  --candidate runs/lora/evaluation --candidate runs/full/evaluation \
  --output-dir .artifacts/jupiter-evaluation/<version>/comparison
```

A trained model whose run directory has no `run.json`, such as a Hub adapter, needs
`--training-release <version>`, recorded as declared in `evaluation.json`. On Modal,
`make modal-score` runs both scorers on one GPU ([docs/MODAL.md](../../../docs/MODAL.md)).

`--no-sync` keeps the evaluation extra installed; a plain `uv run` syncs the default
environment and removes it. On JUPITER, scoring runs through the `evaluation` profile of
`scripts/jupiter/submit.sh` (see `/jupiter-evaluation`).

## Faithfulness

Check the summaries against the source chapters, then compare a trained model with the
baseline:

```bash
uv run --no-sync ukrscisumm evaluate-faithfulness --dataset <dir>/<version> \
  --predictions <prediction run>
uv run --no-sync ukrscisumm compare-faithfulness --baseline runs/base/faithfulness \
  --candidate runs/lora/faithfulness --output-dir .artifacts/evaluation-faithfulness/<version>
```

`numbers` counts summary numbers absent from the source, and `entailment` checks every
summary sentence with an NLI model; `--metrics` selects one of them. Settings are in
`config/faithfulness.toml`: the `[entailment]` table holds the NLI checkpoint, chunking,
threshold, device and batch size, and `[bootstrap]` the interval settings. Results go to
`<prediction run>/faithfulness/` as `scores.jsonl`, `metrics.json` and `faithfulness.json`,
without any text. The method and its limits are in
[docs/EVALUATION.md](../../../docs/EVALUATION.md#faithfulness).

## Configuration

`config/evaluation.toml`, one table per component. Every option has the default shown;
omitted options use it.

| Table         | Option        | Default                          | Meaning                                               |
| ------------- | ------------- | -------------------------------- | ----------------------------------------------------- |
| `[rouge]`     | `rouge_types` | `["rouge1", "rouge2", "rougeL"]` | reported ROUGE variants on lemma sequences            |
| `[chrf]`      | `char_order`  | `6`                              | longest character n-gram                              |
|               | `word_order`  | `2`                              | longest word n-gram; 2 makes chrF into chrF++         |
|               | `beta`        | `2`                              | weight of recall relative to precision                |
| `[bertscore]` | `model_id`    | `"FacebookAI/xlm-roberta-large"` | encoder checkpoint, Hub id or local path              |
|               | `revision`    | none (cached default)            | encoder commit; pin it after staging the encoder      |
|               | `num_layers`  | `17`                             | hidden state index matched (0 is the embedding layer) |
|               | `device`      | `"cuda"`                         | torch device of the encoder                           |
|               | `batch_size`  | `16`                             | windows per forward pass                              |
| `[bootstrap]` | `resamples`   | `1000`                           | group resamples                                       |
|               | `seed`        | `2026`                           | seed of `numpy.random.default_rng`                    |
|               | `confidence`  | `0.95`                           | coverage of the percentile interval                   |

Unknown options are refused. The configuration hash in `evaluation.json` covers every
option except `device` and `batch_size`, which do not change scores; comparisons refuse
evaluations with different hashes.

## Modules

| Module         | Responsible for                                                                                    |
| -------------- | -------------------------------------------------------------------------------------------------- |
| `config`       | pydantic models of the four tables, `load_evaluation_config`, `configuration_hash`                 |
| `lexical`      | NFC, apostrophe and whitespace normalization; lemma tokens with pymorphy3; ROUGE; chrF++           |
| `semantic`     | encoder loading, sentence-aligned windows of at most 510 tokens, greedy token matching             |
| `bootstrap`    | clustered percentile bootstrap of means and of paired differences                                  |
| `scoring`      | prediction and training release checks, per example scores, aggregation, `run_evaluation`, compare |
| `numbers`      | number extraction, canonical forms and lookup in the source                                        |
| `entailment`   | sentence splitting, source chunks, chunk ranking, NLI verdicts                                     |
| `faithfulness` | faithfulness configuration, scores, aggregation, `run_faithfulness`, comparison                    |

## Outputs

`evaluate` writes `<prediction run>/evaluation/` (or `--output-dir`) through a `.partial`
directory, refusing an existing one without `--overwrite`. No file holds source,
reference or summary text.

| File              | Content                                                                                                                                                                                                                                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores.jsonl`    | one row per test example: `id`, `task`, `group_id`, `<variant>_precision`, `<variant>_recall`, `<variant>_f1` per ROUGE variant, `chrf_pp`, `bertscore_precision`, `bertscore_recall`, `bertscore_f1`, `bertscore_prediction_windows`, `bertscore_reference_windows`, `prediction_words`, `reference_words`                                 |
| `metrics.json`    | `{"tasks": {<task or "all">: {"n", "groups", <reported column>: {"mean", "ci_low", "ci_high"}, "chrf_pp_corpus"}}}`; reported columns are the ROUGE F1 values, `chrf_pp`, `bertscore_f1` and the two word counts                                                                                                                            |
| `evaluation.json` | release version, path and `test_hash`; prediction run path and `summaries.jsonl` digest; model, prompt version, `max_new_tokens` and the training run with its `dataset_version`; metrics; configuration values and hash; chrF++ signature; encoder revision, device and dtype; library versions; code revision; Slurm environment; runtime |

`compare-evaluations` labels models by their prediction run directory names and writes
`comparison.json` (means, paired differences with intervals and the share of resamples in
which the candidate is higher, protocol) and `comparison.md` (tables per task).

## Tests

```bash
uv run --locked --extra evaluation pytest tests/evaluation tests/test_release.py
```

The tests use synthetic Ukrainian sentences and a tiny XLM-RoBERTa built offline with
random weights; they need no network or GPU. Without the evaluation extra the tests under
`tests/evaluation/` are skipped at collection.

## Not yet verified

- Scoring with `FacebookAI/xlm-roberta-large` on a GH200 and its runtime.
- Parity of single-window BERTScore with bert-score 0.3.13; the check needs the 2.2 GB
  encoder and is recorded in `.artifacts/evaluation-metrics/bertscore-parity.md` once run.
- Installation of the evaluation extra on JUPITER (aarch64 wheels are in `uv.lock`).
