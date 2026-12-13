---
name: jupiter-evaluation
description: Evaluate UkrSciSumm summaries on the test split on JUPITER, for the base Lapa model before training (baseline) and for LoRA or Full SFT models after training, which covers cutting the train, validation and test dataset release from the existing author-grouped splits, generating test predictions through /jupiter-inference, scoring them with lemmatized ROUGE-1/2/L, chrF++ and BERTScore in a Slurm job, and comparing trained models against the baseline with bootstrap intervals. Use when the user wants to prepare the dataset release for training and evaluation, evaluate or compare models, check an evaluation job, or report evaluation results.
argument-hint: "[release|baseline|trained|score|status|compare|report] [details]"
---

# JUPITER evaluation

Runs the evaluation protocol of `docs/EVALUATION.md` (read it first: workflow, split
reuse, formats, refusal rules) on JUPITER GH200 nodes with `scripts/jupiter/`. Cluster
facts and storage layout are in `docs/JUPITER.md`. Failures:
[references/troubleshooting.md](references/troubleshooting.md).

The protocol in one line: one dataset release from `silver/pairs/splits.parquet` (built by
`src/ukrscisumm/splits.py`) gives train, validation and test; the base model is scored on
test before training, trained models are scored on the same test files after training,
and each trained model is compared with the baseline. Metrics are computed on test only.

Generating summaries is `/jupiter-inference`, training is `/jupiter-training`; this skill
decides which runs are needed and hands over the commands. Writing or changing the code is
`/evaluation-metrics`. This skill never assigns splits, edits metric settings, the gold
benchmark, `test_authors.toml` of the data root or prediction records.

## Safety rules

Invoking this skill is not permission to allocate or change anything. Without explicit
approval for the specific action in this conversation, never:

- submit a job (`sbatch`, `submit.sh --submit`), start `salloc` or `srun`, or cancel,
  hold, release or requeue jobs;
- download checkpoints (`stage_model.sh --download`), run `setup_env.sh`, transfer
  benchmark data, or change remote configuration;
- delete or overwrite dataset releases, prediction runs or `evaluation/` directories
  (`--overwrite` included);
- upload, print or log tokens; put an account, username or absolute project path into a
  tracked file.

Also: no model loading or CUDA work on login nodes (`evaluate --check-only` loads no
weights); never retry a failed job automatically; never claim a job ran or a metric value
without showing `sacct` output or the `metrics.json` it came from; never invent metric
values, module names, accounts or Slurm options; never score validation or train data or
give test files to training. Source, reference and summary texts are copyrighted: never
copy them into `.artifacts/`, the conversation or a tracked file; quote ids instead.

## Short commands

Give the user these `make` lines instead of the `submit.sh` calls of steps 5 to 7, which
they wrap (`scripts/jupiter/evaluate.sh`). `make evaluate` submits directly:
run it yourself only with `DRY_RUN=1` unless the user approved the allocation.

```bash
make evaluate RUN=base
make evaluate RUN=<training run>    # waits for a training job that is queued or running
```

## Step 1: find out where you are

Run `${CLAUDE_SKILL_DIR}/scripts/context.sh` (read-only). It reports `mode` (`local`,
`jupiter-login`, `jupiter-job`, with the same meaning as in `/jupiter-inference`), whether
the commands exist, the dataset releases and the prediction runs. If `dataset-release` or
`evaluate` is missing, stop: the code is not implemented yet; offer `/evaluation-metrics`.

## Step 2: collect the parameters

Ask for anything missing; never guess the account or a model path.

| Parameter           | Notes                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| `<budget>`          | Slurm account (`jutil user projects`, `jutil user cpuquota`)                                           |
| release             | existing `<version>` under `$UKRSCISUMM_WORK/data/`, or tasks and `--max-source-tokens` for a new one  |
| models              | base with `<commit>` (baseline); LoRA `<run>/adapter`; Full SFT `<run>/model`, trained on this release |
| prompt and decoding | `--prompt-version example-uk-section-summary-v1`, one explicit `--max-new-tokens <n>` for all models   |
| encoder             | `FacebookAI/xlm-roberta-large` at the revision pinned in `config/evaluation.toml`                      |

## Step 3: cut the dataset release (once, before training)

Where the data root and the Lapa tokenizer are available (development machine, or a login
node holding a copy under `$PROJECT`). The split assignment is the one in
`silver/pairs/splits.parquet`, written by the last `ukrscisumm pair`; gold must have been
exported after it (`ukrscisumm gold`), and the command refuses when the two disagree.

```bash
uv run --locked ukrscisumm dataset-release --root <data root> --version <version> \
  --task chapter_summary --task conclusions --max-source-tokens <n> \
  --output-dir <dir>/<version>
```

Show the manifest to the user: counts kept and excluded per split and task, the split
settings, whether `is_published` is true, the train reference length quantiles and
`test_hash`. If the test authors are not published, say that a later release may have a
different test set; publishing them is the user's decision. Never rebuild a release under
an existing version.

The user copies the release with `rsync -a`, started on the machine that holds it, to
`$UKRSCISUMM_WORK/data/<version>` (JUPITER cannot open outgoing SSH), then runs
`chmod -R go-rwx` on it because project directories are shared. Hand
`train.jsonl`, `validation.jsonl` and `--dataset-version <version>` to `/jupiter-training`.

## Step 4: stage the encoder (once, approval)

```bash
scripts/jupiter/stage_model.sh FacebookAI/xlm-roberta-large <commit>              # dry run
scripts/jupiter/stage_model.sh FacebookAI/xlm-roberta-large <commit> --download   # approval
```

The commit must equal `revision` in `config/evaluation.toml`. If the configuration has no
pinned revision yet, the change to the configuration is a protocol decision for the user.

## Step 5: baseline predictions (base model, before training)

Choose `<n>` for `--max-new-tokens` from the train reference length quantiles in the
manifest, never from test, and use it for every model. Hand over to `/jupiter-inference`:

```bash
scripts/jupiter/submit.sh inference-batch --account <budget> --time <HH:MM:SS> --nodes 1 \
  --job-name test-<version>-base -- "$UKRSCISUMM_WORK/data/<version>/test/requests.jsonl" \
  "$UKRSCISUMM_RUNS/test-<version>-base" --revision <commit> \
  --prompt-version example-uk-section-summary-v1 --max-new-tokens <n>
```

Run a smoke test with a few lines of the request file first, as `/jupiter-inference`
describes, into its own output directory.

## Step 6: trained model predictions (after training)

Before generating, check each trained run on the cluster:

```bash
uv run --locked --offline --no-sync ukrscisumm checkpoints "$UKRSCISUMM_RUNS/<train-run>"
```

`status` must be `completed` with `adapter` or `model` among the final artifacts, and
`data.dataset_version` in `<train-run>/run.json` must equal `<version>`; otherwise stop,
because the model may have been trained on other splits (`evaluate` refuses it as well).
Then the same command as step 5 with a new output directory and:

- LoRA: `--adapter-path "$UKRSCISUMM_RUNS/<lora-run>/adapter"` plus `--revision` of the
  adapter's base model.
- Full SFT: `--model-id "$UKRSCISUMM_RUNS/<full-run>/model"` and no `--revision`.

Wait for `summaries.report.json` with no failed or missing requests; resume incomplete
runs with `--resume` through `/jupiter-inference`. Do not score an incomplete run.

## Step 7: score

`submit.sh` without `--submit` runs `evaluate --check-only --local-files-only` on the
login node and prints the `sbatch` command. Show it with account, profile and wall time,
ask for approval, then add `--submit`.

```bash
scripts/jupiter/submit.sh evaluation --account <budget> --time 00:30:00 --job-name score-<version>-base -- \
  "$UKRSCISUMM_WORK/data/<version>" "$UKRSCISUMM_RUNS/test-<version>-base"
```

The job writes `$UKRSCISUMM_RUNS/test-<version>-base/evaluation/`. For large test sets
use a longer `--time <HH:MM:SS>`, sized from a measured run (runtime in
`evaluation.json`), never from a guess. Score the baseline as soon as its predictions
exist; trained models follow after training.

## Step 8: monitor

```bash
scripts/jupiter/job_status.sh <jobid> "$UKRSCISUMM_RUNS/test-<version>-base"
```

Report the actual Slurm state. `COMPLETED` counts only with `evaluation/metrics.json`
present and the log free of tracebacks.

## Step 9: compare with the baseline

The comparison reads only text-free `evaluation/` directories and needs no GPU. Run it on
a login node with `nice`, or on the development machine after the user copies the
`evaluation/` directories (only those) with `rsync`, started locally, to
`.artifacts/jupiter-evaluation/<version>/<prediction run>/evaluation/`. Models are
labelled by the name of the directory that holds `evaluation/`, so keep the prediction
run names:

```bash
uv run --locked ukrscisumm compare-evaluations --baseline <base>/evaluation \
  --candidate <lora>/evaluation --candidate <full>/evaluation \
  --output-dir .artifacts/jupiter-evaluation/<version>/comparison
```

A refusal (different `test_hash`, metric configuration, prompt version or
`max_new_tokens`) means the runs are not comparable; report it, do not work around it.

## Reporting

Use the table format of `docs/EVALUATION.md#reporting` with values copied from
`metrics.json` and `comparison.json`, never retyped from memory. State that all numbers
are test split results, the release version and `test_hash`, excluded counts, split
settings and whether test authors are published, checkpoints and revisions, the training
`dataset_version` of each trained model, decoding, job ids with verified states, and what
remains unverified. Keep notes, commands and comparison files in
`.artifacts/jupiter-evaluation/<version>/`. Describe a difference as an improvement only
when its interval excludes 0, and mention how many metrics and tasks were compared.
