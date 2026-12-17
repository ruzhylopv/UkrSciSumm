# Evaluating UkrSciSumm summaries

Status on 2026-12-17: the base model and the LoRA adapter are scored on the test split of
`chapter-summary-v1` for relevance and faithfulness; the results are in the
[project README](../README.md#results). The BERTScore parity check against bert-score is
still open. Every component below exists in the repository; usage and defaults are in
`src/ukrscisumm/evaluation/README.md`. Library behaviour marked **verified** was checked on Python
3.14 with rouge-score 0.1.2, sacrebleu 2.6.0, pymorphy3 2.0.6, pymorphy3-dicts-uk
2.4.1.1.1663094765 and bert-score 0.3.13 in a scratch environment; the commands and outputs
are in `.artifacts/evaluation-design/library-checks.md` (untracked).

Two Claude Code skills use this page: `/evaluation-metrics` implements and tests the code,
`/jupiter-evaluation` runs it on JUPITER.

## Context

**Goal.** UkrSciSumm builds a Ukrainian scientific summarization benchmark from
dissertations and their autoreferats ([DATA.md](DATA.md)) and fine-tunes Lapa on it.
Evaluation answers two questions under one fixed protocol: how close are a model's
summaries to the reference summaries of the test split, and does a trained model improve
on the base model.

**Workflow.** One dataset release cut from the existing split assignment holds train,
validation and test. The base model is evaluated on test before training (the baseline);
LoRA and Full SFT train on train with validation for evaluation loss and checkpoint
selection; each trained model is then evaluated on the same test files and compared with
the baseline. All metrics in this document are computed on the test split only.

**Benchmark.** `ukrscisumm gold` writes `gold/benchmark/examples.parquet`, one row per
example with `example_id`, `pair_id`, `task`, `split`, `source_text`, `target_text`,
alignment warnings and metadata.

| `task`            | Source                                                | Reference                                                          |
| ----------------- | ----------------------------------------------------- | ------------------------------------------------------------------ |
| `chapter_summary` | dissertation chapter k with its chapter conclusions   | autoreferat summary of chapter k                                   |
| `conclusions`     | dissertation general conclusions                      | autoreferat conclusions                                            |
| `annotation`      | dissertation from the introduction to the conclusions | Ukrainian annotation of the autoreferat, or the dissertation's own |

**Splits.** `src/ukrscisumm/splits.py` assigns every accepted pair and single
dissertation by its folded author key, so all works of one author share a split.
`assign_split` hashes `split_seed` (2026) with the key and compares the position with
`train_share` (0.8) and `validation_share` (0.1) from `[pairing]` in
`config/pipeline.toml`; the rest is test. Authors listed in `test_authors.toml` of the data root
are always in test, and once `is_published = true` the hash puts nobody else into test.
`build_splits` and `write_splits` run in `ukrscisumm pair` and write
`silver/pairs/splits.parquet` (`pair_id`, `author_key`, `split`), which `ukrscisumm export`
joins into the gold `split` column. Evaluation reuses this assignment and never assigns
splits itself.

Source and reference texts are copyrighted: they
never enter Git, `.artifacts/` or test fixtures. Only text-free scores leave private
storage.

**Models.** One base checkpoint, `lapa-llm/lapa-v0.1.3-instruct` (Gemma 3 architecture,
`config/lapa.toml`), in three variants: the base model, a LoRA adapter
(`<run>/adapter`) and a Full SFT export (`<run>/model`). Fine-tuning uses the prompt
`example-uk-section-summary-v1` and `max_seq_length = 65536` (`config/lora.toml`).

**Compute.** GPU work runs on the JUPITER Booster: four GH200 per node, nodes billed whole,
no internet on compute nodes, everything staged under `$PROJECT`. Jobs go through
`scripts/jupiter/` ([JUPITER.md](JUPITER.md)). Claude Code runs on a development machine
and hands cluster commands to the user. Generation already exists as
`ukrscisumm summarize` and `merge-summaries`, run by `/jupiter-inference`.

**Constraints from AGENTS.md.** Baseline and candidates use the same frozen test split,
preprocessing, scoring code and decoding settings; seeds (2026), code and data revisions,
checkpoint ids and metric outputs are recorded; no unmeasured result is reported.

## Metrics

| Metric    | Compared units                                                   | Captures                                    | Misses                               |
| --------- | ---------------------------------------------------------------- | ------------------------------------------- | ------------------------------------ |
| ROUGE-1   | lemma unigrams                                                   | coverage of content words                   | order, paraphrase                    |
| ROUGE-2   | lemma bigrams                                                    | local phrasing, two word terms              | paraphrase                           |
| ROUGE-L   | longest common subsequence of lemmas                             | content in the reference order              | synonyms                             |
| chrF++    | character 1 to 6 grams and word 1 to 2 grams of the surface text | overlap robust to inflection, no lemmatizer | meaning                              |
| BERTScore | contextual token embeddings matched by cosine similarity         | paraphrase and meaning                      | numbers, negation, unsupported facts |

**Why lemmas for ROUGE.** Ukrainian marks case, number and gender on nouns, adjectives
and verbs, so the same content in different grammatical forms shares few surface tokens.
Verified example: reference «Розроблено нову методику оцінювання ґрунтів.», prediction
«Розробили нові методики оцінювання ґрунту.». The surface unigrams share only
«оцінювання»; lemma ROUGE-1 F1 is 0.8, ROUGE-2 F1 0.5 and ROUGE-L F1 0.8.

**Why chrF++ as well.** The lemmatizer makes errors. pymorphy3 has no context and takes the
first dictionary parse, which is wrong for homonyms (verified: «нову» becomes the noun
«нова» while «нові» becomes «новий», which is the one miss in the example above; «мати»
becomes «мата») and guesses out of vocabulary terms from their suffixes. Character n-grams
need no lemmatizer and still match the shared stem «нов». chrF++ is therefore the
cross-check: when ROUGE and chrF++ disagree on a comparison, inspect the lemmas. The same
example scores chrF2++ 48.41.

**Why BERTScore.** Lexical metrics penalize valid paraphrase, which fine-tuned models
produce more often than copying. BERTScore matches tokens by contextual similarity with the
multilingual encoder `FacebookAI/xlm-roberta-large` at layer 17, the layer bert-score
uses for this model (verified in bert-score 0.3.13). Scores are raw: bert-score ships
rescaling baselines for cs, de, en, es, et, fi, fr, it, lv, pt and zh but not Ukrainian
(verified). Raw F1 of unrelated texts is already high, so compare differences between
models, not absolute values.

None of the five metrics checks faithfulness to the source. A summary with invented
numbers can score well, so a separate evaluation compares summaries with their source; see
[Faithfulness](#faithfulness).

## Components

| Component                  | Location                                                                 | Status   | Responsible for                                                                                |
| -------------------------- | ------------------------------------------------------------------------ | -------- | ---------------------------------------------------------------------------------------------- |
| Split assignment           | `ukrscisumm.splits`, run by `ukrscisumm pair`                            | existing | author-grouped train, validation and test in `silver/pairs/splits.parquet`                     |
| Gold benchmark             | `gold/benchmark/examples.parquet`, `ukrscisumm gold`                     | existing | examples with source, reference, task, split and group (`pair_id`)                             |
| Dataset release            | `ukrscisumm.release`, `ukrscisumm dataset-release`                       | existing | freezing train, validation and test files from the split assignment, with leakage checks       |
| Training                   | `scripts/train_sft.py`, `/jupiter-training`                              | existing | LoRA and Full SFT on the release's train file, validation file for evaluation loss             |
| Prediction generation      | `ukrscisumm summarize`, `merge-summaries`, `/jupiter-inference`          | existing | summaries of the test requests by the base, LoRA and Full SFT models                           |
| Normalizer and lemmatizer  | `ukrscisumm.evaluation.lexical`                                          | existing | Unicode and apostrophe normalization, word tokens, lemmas                                      |
| ROUGE-1/2/L                | `ukrscisumm.evaluation.lexical` with rouge-score                         | existing | per example precision, recall and F1 on lemmas                                                 |
| chrF++                     | `ukrscisumm.evaluation.lexical` with sacrebleu                           | existing | per example and corpus chrF++ on normalized surface text                                       |
| BERTScore                  | `ukrscisumm.evaluation.semantic` with transformers                       | existing | per example precision, recall and F1, long texts in windows                                    |
| Scorer                     | `ukrscisumm.evaluation.scoring`, `ukrscisumm evaluate`                   | existing | validating predictions against the test files, computing scores, writing text-free outputs     |
| Aggregation and comparison | `ukrscisumm.evaluation.bootstrap`, `ukrscisumm compare-evaluations`      | existing | means with clustered bootstrap intervals; paired differences between a baseline and candidates |
| Faithfulness               | `ukrscisumm.evaluation.faithfulness`, `numbers`, `entailment`            | existing | comparing summaries with the source chapter: numbers and NLI entailment of every sentence      |
| Configuration              | `config/evaluation.toml`, `ukrscisumm.evaluation.config`                 | existing | metric settings, encoder checkpoint, bootstrap settings                                        |
| JUPITER job                | `scripts/jupiter/evaluation.sbatch`, profile `evaluation` in `submit.sh` | existing | scoring on one GPU offline, with a login node preflight                                        |
| Skills                     | `.claude/skills/evaluation-metrics`, `.claude/skills/jupiter-evaluation` | existing | implementing the code; running the workflow on JUPITER                                         |

Data flow:

```
silver/pairs/splits.parquet  +  gold/benchmark/examples.parquet
  │ ukrscisumm dataset-release                      CPU, wherever gold and the tokenizer are
  ▼
<version>/train.jsonl  validation.jsonl  test/requests.jsonl  test/references.jsonl  manifest.json
  │ rsync to $UKRSCISUMM_WORK/data/<version>        started on the machine that holds it
  ├──────────────────────────────┐
  │ train.jsonl, validation.jsonl│ test/requests.jsonl
  ▼                              ▼
train_sft.py                     ukrscisumm summarize, base model     (baseline, before training)
  │ /jupiter-training            ukrscisumm summarize, LoRA, Full SFT (after training)
  ▼                              ▼  /jupiter-inference, GPU
runs/<run>/adapter, model  ───►  runs/<prediction run>/summaries.jsonl
                                 │ ukrscisumm evaluate                /jupiter-evaluation, one GPU
                                 ▼
                                 runs/<prediction run>/evaluation/  scores.jsonl  metrics.json  evaluation.json
                                 │ ukrscisumm compare-evaluations     CPU, no text
                                 ▼
                                 comparison.json  comparison.md  ->  .artifacts/jupiter-evaluation/<version>/
```

### Dataset release

Dataset preparation, kept outside `ukrscisumm.evaluation` as AGENTS.md requires.

```bash
uv run ukrscisumm dataset-release --root <data root> --version <version> \
  --task chapter_summary --task conclusions --max-source-tokens <n> \
  --output-dir <dir>/<version>
```

- **Split source.** Reads `silver/pairs/splits.parquet` (written by
  `ukrscisumm.splits.write_splits`) and joins it to `gold/benchmark/examples.parquet` on
  `pair_id`. It refuses when a gold example has no split, or when the gold `split` column
  differs from `splits.parquet`, which means gold was exported before the last
  `ukrscisumm pair` (rerun `ukrscisumm gold`). It never calls `assign_split` and never
  reshuffles.
- **Leakage checks.** Refused, with ids: a `pair_id` or `author_key` in two splits, and a
  source text (SHA-256) or reference text that occurs in test and in train or validation.
  The training code additionally rejects shared ids or sources between train and
  validation (`check_split_separation`).
- **Length limit.** Source tokens are counted with the Lapa tokenizer of
  `config/lapa.toml` from local files only. The same `--max-source-tokens` applies to all
  three splits, so test inputs stay within the range the trained models saw. Excluded
  examples are counted per split and task. Whole dissertations (`annotation`) are
  expected to exceed any useful limit; the counts show how many. Train and validation
  examples are also dropped when their full training sequence exceeds `max_seq_length` of
  the training TOML (`--training-config`, default `config/lora.toml`), counted as TRL
  counts it: the chat template renders the training prompt `prompt_version` followed by the
  summary as the assistant turn, tokenized without added special tokens. Training rejects
  such examples instead of skipping them, so a source within the limit with a long summary
  would stop the run. Test examples are selected by source length only, never by their
  reference. Training still checks every sequence; run `train_sft.py --check-only` on the
  release before training.
- **Files**, each sorted by `example_id` (line order fixes inference sharding):

| File                    | Split      | Content                                                                                                                                    |
| ----------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `train.jsonl`           | train      | training dataset contract of `src/ukrscisumm/training/README.md`: `source`, `summary`, `example_id`, `document_id` (`pair_id`), and `task` |
| `validation.jsonl`      | validation | same as train                                                                                                                              |
| `test/requests.jsonl`   | test       | `{"id": example_id, "text": source_text}`, the text section request format of `summarize`                                                  |
| `test/references.jsonl` | test       | `{"id", "task", "group_id": pair_id, "summary": target_text}`                                                                              |
| `manifest.json`         | all        | see below                                                                                                                                  |

- **Manifest.** `version`, creation time, code revision; digests of
  `gold/benchmark/manifest.json`, `silver/pairs/splits.parquet` and
  `test_authors.toml`; `split_seed`, `train_share`, `validation_share` and
  `is_published`; tasks; the length limits (`max_source_tokens`, `max_sequence_tokens`,
  `prompt_version`) with tokenizer id and revision; counts kept and excluded per split and
  task, with excluded ids and, separately, the ids excluded by the sequence limit; quantiles (50, 90, 95, 99 %) and maximum of
  reference token lengths per task **of the train split**; SHA-256 of every file; and
  `test_hash`, the SHA-256 of the two test file digests.
- **Frozen.** The command refuses an existing output directory; any change needs a new
  version. The version is passed to training as `--dataset-version`, which `run.json`
  records as `data.dataset_version`.
- **Use of each split.** Train for fitting, validation for evaluation loss and
  checkpoint selection during training, test only for `evaluate`. Test files are never
  given to training.
- **Stability of test.** `assign_split` is deterministic per author, so new documents do
  not move existing authors, but a changed `split_seed` or share does. Until
  `test_authors.toml` lists the test authors with `is_published = true`, a later
  release can have another test set. Comparisons are only valid within one `test_hash`.

### Prediction generation

Existing; see `/jupiter-inference`. All models run on the release's
`test/requests.jsonl` with `--prompt-version example-uk-section-summary-v1` (the prompt
used in training), the same explicit `--max-new-tokens`, temperature 0.0 from
`config/lapa.toml` and the same base revision. The baseline predictions of the base model
can be made before any training. The configured default of 256 new tokens may cut
references that are longer (unmeasured); choose the limit from the train reference length
quantiles in the release manifest, never from test, and record it. `evaluate` reads `result["text"]` of each record. Model output is
scored as generated: no preamble stripping or other post-processing.

### Normalizer and lemmatizer

Applied identically to predictions and references:

01. Unicode NFC.
02. Apostrophes U+2019, U+02BC and U+0060 become U+0027. pymorphy3 accepts each variant
    but keeps it in the lemma («м'який», «м’який», «мʼякий» are three lemmas; verified), so
    without this step equal words do not match.
03. Runs of whitespace become one space; leading and trailing whitespace is removed.

Lexical tokens for ROUGE: words of letters and digits with inner apostrophes or hyphens
(«науково-дослідний» is one token) and numbers with a decimal comma or point («94,2»);
punctuation and markup are dropped. Each token is lowercased and replaced by
`MorphAnalyzer(lang="uk").parse(token)[0].normal_form`, cached per token. Numbers stay as
they are, Latin words are lowercased. No stop word removal and no stemming.

### ROUGE-1/2/L

- rouge-score `RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=<lemmatizing tokenizer>)`.
  The default tokenizer keeps only `[a-z0-9]` and scores Ukrainian text 0.0 (verified).
  With a custom tokenizer `use_stemmer` has no effect.
- `scorer.score(reference, prediction)`: the reference comes first; swapping the
  arguments swaps precision and recall.
- ROUGE-L is `rougeL`, the longest common subsequence over the whole summary, not
  `rougeLsum`, which needs a sentence splitter.
- Precision, recall and F1 are kept per example; F1 is reported.

### chrF++

- sacrebleu `CHRF(char_order=6, word_order=2, beta=2)` on normalized surface text,
  case-sensitive (sacrebleu defaults), no lemmas.
- Per example: `sentence_score(prediction, [reference])`. Reported value: the mean of
  per example scores, like the other metrics, with a bootstrap interval. Recorded as well:
  `corpus_score(predictions, [references])`, computed from pooled n-gram statistics, for
  comparison with machine translation literature. The two differ in general.
- The signature (verified format `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`)
  is stored in the outputs.

### BERTScore

Implemented with transformers instead of the bert-score package: bert-score 0.3.13
truncates every text to the encoder's 512 positions (verified in its source), which drops
most of a long annotation, and it was written for older transformers releases.

For a prediction with L2-normalized token embeddings x and a reference with y:

```
P  = mean over prediction tokens i of  max over reference tokens j of  x_i · y_j
R  = mean over reference tokens j  of  max over prediction tokens i of  x_i · y_j
F1 = 2 P R / (P + R),  and 0 when a side has no tokens
```

- Embeddings: `hidden_states[17]` of `FacebookAI/xlm-roberta-large` (index 0 is the
  embedding layer), float32, evaluation mode.
- Special tokens: kept as match candidates with weight 0 in the averages, as bert-score
  does without idf. No idf weighting, no baseline rescaling.
- Windows: a text longer than the encoder limit (512 positions minus two special tokens)
  is split into consecutive windows of at most 510 tokens, each cut after the last sentence
  end inside the window, or at 510 tokens when there is none. Each window is encoded with
  its own special tokens; the content embeddings are concatenated. The number of windows
  per side is stored per example. For texts that fit one window the result equals
  bert-score; a one-off parity check against bert-score 0.3.13 is part of the
  implementation.
- The encoder is staged in `$HF_HOME` with `scripts/jupiter/stage_model.sh` and its
  revision is pinned in `config/evaluation.toml`.

### Scorer

```bash
uv run ukrscisumm evaluate --dataset <dir>/<version> --predictions <prediction run> \
  [--output-dir <prediction run>/evaluation] [--metrics rouge,chrf,bertscore] \
  [--config config/evaluation.toml] [--local-files-only] [--check-only] [--overwrite]
```

It reads only `test/` and `manifest.json` of the release; there is no option to score
another split. It refuses to score, naming the ids and never their texts, when:

- the set of prediction ids differs from the set of test reference ids;
- a record is not `completed` (fix the run with `--resume` instead of scoring a subset);
- a record's `result.document_sha256` differs from the SHA-256 of the request text, which
  means the predictions belong to another release;
- records disagree on task, prompt version, `max_new_tokens` or model;
- the model is a trained artifact (`runtime.adapter_path`, or a local `model_id`
  directory) whose run directory has no `run.json`, or whose `data.dataset_version`
  differs from the release version: such a model may have been trained on this test set.
  Without `run.json`, as for an adapter downloaded from the Hub, `--training-release`
  declares the training release; it must equal the release version and `evaluation.json`
  records it with `"is_declared": true`.

`--check-only` runs these checks and confirms the encoder and tokenizer are cached
without loading weights. `--metrics` selects a subset, for example lexical metrics on CPU.
An existing output directory is refused unless `--overwrite` is given.

Outputs, all without text:

| File              | Content                                                                                                                                                                                                                                                                                                                                                          |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores.jsonl`    | per example, flat keys: `id`, `task`, `group_id`; `rouge1_precision`, `rouge1_recall`, `rouge1_f1` and the same for `rouge2` and `rougeL`; `chrf_pp`; `bertscore_precision`, `bertscore_recall`, `bertscore_f1`, `bertscore_prediction_windows`, `bertscore_reference_windows`; `prediction_words`, `reference_words`                                            |
| `metrics.json`    | `{"tasks": {...}}`, per task and for `all`: `n`, `groups`, and for each reported column (ROUGE F1, `chrf_pp`, `bertscore_f1`, word counts) `mean`, `ci_low`, `ci_high`; `chrf_pp_corpus`                                                                                                                                                                         |
| `evaluation.json` | release version and `test_hash`, training `dataset_version` of trained models, prediction run with the digest of `summaries.jsonl`, model id, revision, adapter path, prompt version and decoding from the records; metric configuration and its hash; library versions, chrF++ signature, encoder revision, device and dtype; code revision, Slurm job, runtime |

### Aggregation and comparison

- Interval: clustered percentile bootstrap. Examples of one `group_id` (a dissertation
  with its autoreferat) are correlated, so groups are resampled with replacement, 1000
  times, with `numpy.random.default_rng(2026)`; the 95 % interval is the 2.5 and 97.5
  percentiles of the resampled means. Computed per task and for all examples. An empty
  selection has mean 0 and `n` 0.
- `ukrscisumm compare-evaluations --baseline <evaluation dir> --candidate <dir> [--candidate <dir>] --output-dir <dir>`
  refuses evaluations with different `test_hash` values, metric configuration hashes,
  tasks, prompt versions, `max_new_tokens` or metric sets. The baseline is the base model
  evaluation; the candidates are trained models. Models are labelled by the name of the
  prediction run directory that holds each `evaluation/` directory, so the names must
  differ. Per candidate, metric and task it reports both means, the
  paired difference (candidate minus baseline) with its clustered bootstrap interval
  using the same resampled groups for both models, and the share of resamples in which
  the candidate is higher. Writes `comparison.json` and `comparison.md`.
- An interval that excludes 0 is reported as such; no further significance claims. With
  five metrics and several tasks, single wins are not evidence on their own.

### Faithfulness

```bash
uv run ukrscisumm evaluate-faithfulness --dataset <dir>/<version> --predictions <prediction run>
uv run ukrscisumm compare-faithfulness --baseline <base run>/faithfulness \
  --candidate <trained run>/faithfulness --output-dir <dir>
```

It compares each summary with its source text, not with the reference, and is independent of
`evaluate`: it has its own command, configuration (`config/faithfulness.toml`) and output
directory, `<prediction run>/faithfulness/`. The release, prediction and training checks are
those of the scorer.

- **Numbers.** Numbers of the summary are brought to one form (`84,20` and `84.2` match) and
  looked up in the source. `numbers_precision` is the share found; summaries without numbers
  are left out of its mean. List numbering is ignored. Number words, derived values and
  rounding are not recognized.
- **Entailment.** The source is split into chunks of whole sentences, up to 400 tokens. Each
  summary sentence is paired with the 3 chunks that share most lemmas with it and scored by
  `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`. A sentence is supported when a
  chunk entails it with probability of at least 0.5, and contradicted when it is not supported
  and a chunk contradicts it with at least 0.5. Reported are the mean entailment and the
  supported and contradicted shares.
- **Intervals and comparison** use the same clustered bootstrap as the relevance metrics.
  Comparisons pair the examples for which both models define a score.
- **Compute.** The NLI model runs on CPU or GPU; device and batch size are outside the
  configuration hash. `make kaggle-push` scores runs on a Kaggle GPU.

### Configuration

`config/evaluation.toml`, loaded into pydantic models; one table per component:

```toml
[rouge]
rouge_types = ["rouge1", "rouge2", "rougeL"]

[chrf]
char_order = 6
word_order = 2
beta = 2

[bertscore]
model_id = "FacebookAI/xlm-roberta-large"
revision = "<commit printed by stage_model.sh>"  # added once the encoder is staged
num_layers = 17
device = "cuda"
batch_size = 16

[bootstrap]
resamples = 1000
seed = 2026
confidence = 0.95
```

Changing a value changes the configuration hash, and comparisons across hashes are
refused. `device` and `batch_size` are excluded from the hash because they do not change
scores. Until `revision` is pinned, the cached default revision is used and recorded in
`evaluation.json`. The component README (`src/ukrscisumm/evaluation/README.md`) documents tables and
defaults.

### JUPITER job

- Profile `evaluation` in `submit.sh`: one task, one GPU, 72 CPUs, booster partition.
  Job arguments: `DATASET_DIR PREDICTIONS_DIR [evaluate options]`. The preflight runs
  `evaluate --check-only --local-files-only` on the login node.
- `scripts/jupiter/evaluation.sbatch` calls `configure_job_environment`,
  `require_gpu_count 1` and `uv run --locked --offline --no-sync ukrscisumm evaluate ...`.
- `setup_env.sh` and the environment check in `environment.sh` sync
  `--extra training --extra evaluation`; the pymorphy3 dictionaries are wheels, so nothing
  besides the encoder needs staging.
- `job_status.sh` prints `evaluation/metrics.json` when present. [JUPITER.md](JUPITER.md)
  gets a row in the launch topology table.
- Lexical scoring is cheap, BERTScore needs the GPU. A job bills the whole node, so score
  several prediction runs in one allocation when they are ready together.

## Reporting

Test split only. One table per task, plus `all`; values are means with 95 % intervals:

| Model           | n   | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | chrF++ | BERTScore F1 |
| --------------- | --- | ---------- | ---------- | ---------- | ------ | ------------ |
| base (baseline) |     |            |            |            |        |              |
| LoRA            |     |            |            |            |        |              |
| Full SFT        |     |            |            |            |        |              |

Followed by the paired differences of each trained model against the baseline. Each
report also states the release version and `test_hash`, excluded counts, the split
settings and whether the test authors are published, checkpoints and revisions, prompt version, `max_new_tokens`, mean prediction and reference lengths in
words, and the location of the `evaluation/` directories. Text-free outputs go to
`.artifacts/jupiter-evaluation/<version>/`; summaries do not.

## Decisions

The code implements the proposed column. `max_new_tokens`, `--max-source-tokens` and
the test set freeze are chosen when the workflow runs and recorded in its report.

| Decision              | Proposed                                                                                                                           | Alternative                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Lemmatizer            | pymorphy3 first parse: offline wheels, fast                                                                                        | Stanza Ukrainian: contextual, needs model staging and a GPU or slow CPU |
| ROUGE-L variant       | `rougeL` over the whole summary                                                                                                    | `rougeLsum` with a Ukrainian sentence splitter                          |
| `max_new_tokens`      | from train reference length quantiles, recorded                                                                                    | `auto` (remaining context, up to 4096)                                  |
| `--max-source-tokens` | training `max_seq_length` minus prompt and output tokens, same for all splits                                                      | no limit, with failed long requests                                     |
| Test set freeze       | list the test authors in `test_authors.toml` of the data root and set `is_published = true` before the first final test evaluation | keep hashing; test may change with split settings                       |
| BERTScore encoder     | `FacebookAI/xlm-roberta-large`, layer 17                                                                                           | a Ukrainian encoder, without bert-score's layer tuning                  |
| chrF++ case           | case-sensitive (sacrebleu default)                                                                                                 | lowercase                                                               |

## Limitations

- The NLI model is not validated on scientific Ukrainian. It labels 17 % of the sentences as
  contradicted even in LoRA summaries that are 99 % copied from the source, so the supported
  and contradicted shares are not exact error rates. Long summaries also score lower.
- Lemmas come from the first parse without context; homonyms and unknown terms are
  lemmatized inconsistently. chrF++ bounds the effect but does not remove it.
- References are author-written autoreferat text. Autoreferat conclusions often copy the
  dissertation (alignment warning `low_compression`), which rewards extractive output.
  Flagged examples are kept, as in the benchmark.
- Raw BERTScore has a high floor; differences of a few hundredths can still matter.
- One reference per example; valid alternative summaries are penalized by all metrics.
