---
name: evaluation-metrics
description: Implement, change, test and check the UkrSciSumm summary evaluation code locally on CPU, which covers the train, validation and test dataset release cut from the existing author-grouped splits of src/ukrscisumm/splits.py, test-only scoring with lemmatized ROUGE-1/2/L, chrF++, windowed BERTScore, clustered bootstrap intervals and baseline comparison, with the dataset-release, evaluate and compare-evaluations commands and the JUPITER evaluation job script. Use when writing or modifying src/ukrscisumm/release.py, src/ukrscisumm/evaluation, config/evaluation.toml, their tests or CLI commands, or when a metric value looks wrong. Running evaluations on JUPITER is /jupiter-evaluation.
argument-hint: "[implement|metric rouge|chrf|bertscore|statistics|test|review] [details]"
---

# Evaluation metrics

Implements the design in `docs/EVALUATION.md`, which is the contract: component
boundaries, file formats, refusal rules and the reporting protocol. Read it first; this
skill says how to build each part correctly. Metric details and verified pitfalls:

- [references/rouge-lemma.md](references/rouge-lemma.md): normalization, lemmatizing
  tokenizer, ROUGE-1/2/L.
- [references/chrf.md](references/chrf.md): chrF++ with sacrebleu.
- [references/bertscore.md](references/bertscore.md): BERTScore with transformers, windows,
  parity check.
- [references/statistics.md](references/statistics.md): clustered bootstrap, comparison,
  report tables.

Running scoring jobs, staging the encoder and comparing real models belong to
`/jupiter-evaluation`. Generating predictions belongs to `/jupiter-inference`.

## Rules

- Follow `AGENTS.md`: Python 3.14, type annotations, docstrings, no comments, `pathlib`,
  `logging`, typer commands in `src/ukrscisumm/cli.py` that only parse options and call
  package functions, pydantic at boundaries, polars for cross-document tables, numpy as
  `np`.
- Never use private benchmark text in tests, fixtures, logs, artifacts or error messages.
  Tests use short synthetic Ukrainian sentences; errors name ids, never texts.
- Never change a metric setting, tokenizer rule or normalization step to move a number.
  Any change to them changes the configuration hash or the code revision and is reported
  as a protocol change.
- No fallbacks: a missing prediction, a failed record or a hash mismatch is an error, not
  a smaller denominator.
- Splits come only from `silver/pairs/splits.parquet`, written by
  `ukrscisumm.splits.write_splits`. The release never calls `assign_split`, never
  reshuffles and never moves an example between splits; `src/ukrscisumm/splits.py` is not
  changed by this work.
- Metrics are computed on test only: `evaluate` reads the release's `test/` files and has
  no split option. Train and validation files go to training only.
- Do not add bert-score, evaluate, torchmetrics, nltk-based ROUGE or another metric
  library. The locked choices are rouge-score, sacrebleu, pymorphy3 with
  pymorphy3-dicts-uk, transformers and numpy.
- Do not download `FacebookAI/xlm-roberta-large` or other checkpoints locally without
  approval (about 2.2 GB); tests build tiny models offline.
- Never run GPU work, submit jobs or touch cluster state from this skill.

## Implementation order

01. Dependencies: add an optional extra
    `evaluation = ["ukrscisumm[inference]", "numpy", "rouge-score", "sacrebleu", "pymorphy3", "pymorphy3-dicts-uk"]`
    with version bounds like the other extras, then `uv lock` and
    `uv sync --locked --extra evaluation`. `pyproject.toml` and `uv.lock` change together.
    Check that `uv.lock` holds cp314 aarch64 wheels for sacrebleu's `lxml` and for `numpy`;
    a source build on JUPITER would need libxml2 headers. rouge-score 0.1.2 is a source
    distribution and builds as pure Python.
02. `config/evaluation.toml` and `ukrscisumm.evaluation.config` (pydantic, one model per
    table, `load_evaluation_config(path)`, `configuration_hash`).
03. `ukrscisumm.release` and `ukrscisumm dataset-release` (dataset preparation, outside
    `ukrscisumm.evaluation`): join `splits.parquet` to gold on `pair_id`, refuse
    disagreement with the gold `split` column, leakage checks, length limit with the Lapa
    tokenizer (transformers imported inside the function, so the base install does not
    need it; the command runs with `--extra inference`), the five files and the manifest
    of `docs/EVALUATION.md#dataset-release`. Train and validation rows follow the
    training dataset contract; check them with `ukrscisumm.training.data.TrainingExample`
    fields in tests.
04. `ukrscisumm.evaluation.lexical`: normalization, tokenizer, ROUGE, chrF++.
05. `ukrscisumm.evaluation.semantic`: BERTScore.
06. `ukrscisumm.evaluation.bootstrap`: intervals and paired differences.
07. `ukrscisumm.evaluation.scoring`, `ukrscisumm evaluate`, `ukrscisumm compare-evaluations`.
08. JUPITER: profile `evaluation` in `scripts/jupiter/submit.sh` (job arguments
    `DATASET_DIR PREDICTIONS_DIR`, preflight `evaluate --check-only --local-files-only`,
    reject `--check-only` among job arguments), `scripts/jupiter/evaluation.sbatch` modelled
    on `inference.sbatch` with one task and `require_gpu_count 1`, `--extra evaluation`
    in `setup_env.sh` and in `configure_job_environment`, evaluation output in
    `job_status.sh`.
09. Documentation: `src/ukrscisumm/evaluation/README.md` (tables, defaults, commands),
    a launch topology row in `docs/JUPITER.md`, the status line of `docs/EVALUATION.md`.

Write the tests of each step with the step. Keep modules small; do not add a class where a
function does.

## Module map

| Module      | Public functions (proposed)                                                            |
| ----------- | -------------------------------------------------------------------------------------- |
| `config`    | `load_evaluation_config`, `configuration_hash`                                         |
| `release`   | `build_dataset_release`, `load_test_split`, `test_hash` (module `ukrscisumm.release`)  |
| `lexical`   | `normalize_text`, `LemmaTokenizer` (rouge-score protocol), `score_rouge`, `score_chrf` |
| `semantic`  | `load_encoder`, `score_bertscore`                                                      |
| `bootstrap` | `bootstrap_mean`, `bootstrap_difference`                                               |
| `scoring`   | `check_predictions`, `check_training_release`, `run_evaluation`, `compare_evaluations` |

`LemmaTokenizer` subclasses `rouge_score.tokenizers.Tokenizer` because rouge-score requires
that interface; it is the one class the lexical module needs.

## Required tests

Under `tests/evaluation/`, runnable without network or GPU:

- `test_lexical.py`: Cyrillic tokens survive; the three apostrophe forms give one lemma;
  «науково-дослідний» and «94,2» stay single tokens; punctuation and markdown markup
  disappear; identical texts give ROUGE and chrF++ of 1.0 and 100.0; disjoint texts give
  0; an empty prediction gives 0 without raising; the pinned example of
  `references/rouge-lemma.md` and `references/chrf.md` reproduces its values.
- `test_semantic.py`: a tiny XLM-RoBERTa built from a config with random weights and a
  tiny trained tokenizer (pattern: `tests/training/conftest.py`); identical texts give F1
  1.0 within 1e-5; precision of (a, b) equals recall of (b, a); a text longer than the
  window is fully covered (content token count equals the unwindowed tokenization) and
  reports more than one window; special tokens get zero weight; results do not depend
  on batch size.
- `test_bootstrap.py`: the same seed gives the same interval; a single group collapses the
  interval to the mean; an empty input gives mean 0 and `n` 0; the paired difference of a
  run with itself is 0 with interval [0, 0].
- `tests/test_release.py`: splits taken from a synthetic `splits.parquet` built with
  `build_splits` (frozen test author included), not recomputed; refusal when the gold
  `split` column disagrees or a `pair_id` has no split; refusal of a `pair_id`, author,
  source or reference shared between test and train or validation; train and validation
  rows accepted by `TrainingExample`; test files only in `test/`; `example_id` order;
  exclusion counts per split with a fake tokenizer; train-only reference quantiles;
  manifest digests and `test_hash`; refusal of an existing directory.
- `test_scoring.py`: refusal of id mismatch, failed records, `document_sha256` mismatch,
  mixed prompt versions; refusal of a trained model whose `run.json` is missing or has
  another `data.dataset_version`; the base model needs no `run.json`; written files
  contain none of the input texts; comparison refuses different `test_hash` or
  configuration hashes.
- `test_evaluation_cli.py`: `--help` of the three commands, `evaluate --check-only` on a
  synthetic release, `--metrics rouge,chrf` without an encoder.

## Verification

```bash
uv run --locked --extra evaluation pytest tests/evaluation tests/test_release.py
uv run isort --check-only .
uv run black --check .
uv run flake8 src/ tests/
uv run ty check
uv run pytest
bash -n scripts/jupiter/*.sh scripts/jupiter/*.sbatch
uv run --locked --no-sync mdformat --check docs .claude/skills src/ukrscisumm/evaluation/README.md
```

`--extra evaluation` syncs the extra into `.venv`; `uv sync --locked` restores the default
environment afterwards. Report each command's result; a failing check means the task is not
done.

The BERTScore parity check against bert-score 0.3.13 (`references/bertscore.md`) needs the
real encoder and is run once with approval; record it in
`.artifacts/evaluation-metrics/bertscore-parity.md`.

## Reporting

State what was implemented, which tests and checks ran with their results, any
deviation from `docs/EVALUATION.md` (update the document in the same change), and what is
unverified, such as aarch64 wheels or GPU runtime.
