---
name: jupiter-inference
description: Prepare, validate, launch, monitor and resume UkrSciSumm batch inference (scientific summarization or fine-tuning prompt summaries with the base Lapa model, a LoRA adapter or a Full SFT export) on the JUPITER Booster at JSC through Slurm. Use when the user wants to run summaries or an inference smoke test on JUPITER, check such a job, or fix a failed inference job there.
argument-hint: "[smoke|batch|status|resume] [details]"
---

# JUPITER inference

Runs `ukrscisumm summarize` on JUPITER GH200 nodes with the repository's scripts. Shared
facts, storage layout and the remote checklist are in `docs/JUPITER.md`; read the
sections you need before giving cluster commands. Request and output formats are in
[references/io-formats.md](references/io-formats.md), failures in
[references/troubleshooting.md](references/troubleshooting.md).

Training is a different skill (`/jupiter-training`). This skill never trains, never
creates datasets or request files, and never adds serving frameworks.

## Safety rules

Invoking this skill is not permission to allocate or change anything. Without an explicit
approval for the specific action in this conversation, never:

- submit a job (`sbatch`, `submit.sh --submit`), start `salloc`/`srun` allocations, or
  cancel, hold, release or requeue jobs;
- download checkpoints (`stage_model.sh --download`), run `setup_env.sh` (it installs
  several GB), transfer large data, or change remote configuration;
- delete or overwrite run directories, shard files, checkpoints, adapters or data;
- upload, print or log tokens; put an account, username or absolute project path into a
  tracked file.

Also: no model loading or CUDA work on login nodes (preflights read only configuration and
tokenizer files); never retry a failed GPU job automatically; never claim a job was
submitted, started or finished without showing `squeue`/`sacct` output for it; never
invent module names, accounts, paths or Slurm options beyond `docs/JUPITER.md`.

## Step 1: find out where you are

Run `${CLAUDE_SKILL_DIR}/scripts/context.sh`. It is read-only and reports one of:

- `local`: a development machine. Claude Code normally runs here: the cluster is reached
  only by the user over SSH. Validate locally, then hand over exact commands for the
  user to run on a login node, marking every user-specific value as `<placeholder>`.
- `jupiter-login`: a JUPITER login node with `$PROJECT` active. You may run the read-only
  status commands and the dry runs below yourself; everything in the safety list still
  needs approval.
- `jupiter-job`: inside an allocation. Do not start further work from here.

## Step 2: collect the run parameters

Ask for anything missing; never guess the account.

| Parameter  | Notes                                                                                                        |
| ---------- | ------------------------------------------------------------------------------------------------------------ |
| `<budget>` | Slurm account; `jutil user projects` / `jutil user cpuquota` show options                                    |
| requests   | prepared JSONL under `$UKRSCISUMM_WORK/data` (format in io-formats.md)                                       |
| output dir | new directory under `$UKRSCISUMM_RUNS`, or the old one with `--resume`                                       |
| model      | base (default `config/lapa.toml`), `--adapter-path <run>/adapter`, or `--model-id <run>/model`               |
| `<commit>` | checkpoint revision printed by `stage_model.sh`; pass `--revision <commit>`                                  |
| task       | scientific (default, `--strategy direct\|hierarchical\|auto`) or `--prompt-version <version>`                |
| size       | smoke (1 GPU, booster, `--time 00:30:00`) first; batch with `--nodes N` and `--time HH:MM:SS` (at most 12 h) |

Relative paths are resolved against the repository root on the cluster. Prefer
`$UKRSCISUMM_WORK/...` and `$UKRSCISUMM_RUNS/...` in commands.

## Step 3: validate locally

```bash
uv run --locked pytest tests/test_inference.py
uv run --locked ukrscisumm summarize --help
bash -n scripts/jupiter/*.sh scripts/jupiter/*.sbatch
```

Report failures before continuing. Do not run `summarize --check-only` locally unless the
tokenizer is already cached: it would otherwise download from the Hub. The cluster
preflight in step 5 performs the same validation offline.

## Step 4: prepare the cluster (user or approved)

Once per checkout and model, on a login node after `jutil env activate -p <project>`:

```bash
nice scripts/jupiter/setup_env.sh            # approval: installs packages under $PROJECT
scripts/jupiter/stage_model.sh lapa-llm/lapa-v0.1.3-instruct <commit>              # dry run
scripts/jupiter/stage_model.sh lapa-llm/lapa-v0.1.3-instruct <commit> --download   # approval
```

Adapters, Full SFT exports and data are copied with `rsync` started from the machine that
holds them (JUPITER cannot open outgoing SSH). A LoRA adapter also needs its base
checkpoint staged at the base revision recorded in the adapter's `run.json`.

## Step 5: preflight and submit

`submit.sh` without `--submit` runs `summarize --check-only` offline on the login node and
prints the `sbatch` command; that is always safe. Show the command, the profile, nodes,
wall time and account to the user and ask for approval; only then add `--submit`.

Smoke test (one GPU on the booster partition; `--devel` would use the develbooster
reservation, whose nodes were unavailable on 2026-12-12 while booster nodes were free):

```bash
scripts/jupiter/submit.sh inference-smoke --account <budget> --time 00:30:00 -- \
  "$UKRSCISUMM_WORK/data/<smoke>.jsonl" "$UKRSCISUMM_RUNS/<smoke-run>" --revision <commit>
```

Batch (four workers per node, one GPU each):

```bash
scripts/jupiter/submit.sh inference-batch --account <budget> --time <HH:MM:SS> --nodes 1 \
  --job-name <name> -- "$UKRSCISUMM_WORK/data/<requests>.jsonl" "$UKRSCISUMM_RUNS/<run>" \
  --revision <commit> --strategy auto
```

Model variants, appended after the output directory:

- LoRA: `--adapter-path "$UKRSCISUMM_RUNS/<lora-run>/adapter"` (base from `config/lapa.toml`).
- Full SFT: `--model-id "$UKRSCISUMM_RUNS/<full-run>/model"` (no `--revision`).
- Fine-tuning prompt instead of scientific summarization:
  `--prompt-version example-uk-section-summary-v1`, optionally with
  `--max-new-tokens <n|auto>` (default from `config/lapa.toml`; record any change).

Run a smoke test with the same model options before the first batch of a new model.
Wall time for a batch must come from a measured smoke run (elapsed seconds per request in
the records), never from a guess presented as fact.

## Step 6: monitor

```bash
scripts/jupiter/job_status.sh <jobid> "$UKRSCISUMM_RUNS/<run>"
```

It shows `squeue`, `sacct` with job steps, the log tail, the LLview job report link and
per-shard record counts. Report the actual state; `PENDING` is not running and
`COMPLETED` with failed records is not success. The batch step exits non-zero when
`merge-summaries` finds failed or missing requests; `summaries.report.json` lists them.

## Step 7: resume or rerun

A timeout, node failure or failed requests are resumed by resubmitting the identical
command plus `--resume` after the output directory arguments, with the same `--nodes`
(shard files encode the worker count). Completed requests are skipped, failed ones
retried and a truncated final line dropped. Ask before resubmitting. Never delete shard
files to "start clean"; choose a new output directory instead.

To rebuild the merged file without GPUs (login node):

```bash
uv run --locked --offline --no-sync ukrscisumm merge-summaries --input <requests> \
  --output-dir <run> --shard-count <workers> --overwrite
```

## Reporting

Summarize: what was validated locally (commands and results), what the user must run,
which values are placeholders, job ids with their verified state, counts from
`summaries.report.json`, and anything unverified. Put longer notes in
`.artifacts/jupiter-inference/`.
