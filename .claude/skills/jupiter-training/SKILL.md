---
name: jupiter-training
description: Prepare, validate, launch, monitor and safely resume UkrSciSumm supervised fine-tuning of Lapa (LoRA on one GPU or DDP, Full SFT with FSDP2 on four GPUs) on the JUPITER Booster at JSC through Slurm. Use when the user wants to train or smoke-test LoRA or Full SFT on JUPITER, inspect training checkpoints there, resume an interrupted run, or debug a failed training job.
argument-hint: "[lora-smoke|lora-ddp|full-fsdp2|status|resume] [details]"
---

# JUPITER training

Runs `scripts/train_sft.py` (the public `ukrscisumm.training` API) on JUPITER GH200 nodes
through `scripts/jupiter/`. Shared facts, storage layout and the remote checklist are in
`docs/JUPITER.md`; the training contract is `src/ukrscisumm/training/README.md`. Details:
[references/launch-topology.md](references/launch-topology.md),
[references/checkpoints.md](references/checkpoints.md),
[references/troubleshooting.md](references/troubleshooting.md).

Inference with the trained artifacts belongs to `/jupiter-inference`. This skill never
creates or edits datasets, never implements new training methods (no DAPT, QLoRA,
DeepSpeed) and never upgrades the ML stack.

## Safety rules

Invoking this skill is not permission to allocate or change anything. Without an explicit
approval for the specific action in this conversation, never:

- submit a job (`sbatch`, `submit.sh --submit`), start `salloc`/`srun` allocations, or
  cancel, hold, release or requeue jobs;
- run `setup_env.sh`, download checkpoints, transfer large data, or change remote
  configuration;
- delete, move or overwrite checkpoints, run directories, adapters, exported models or
  datasets, including "cleaning up" incomplete checkpoints;
- upload, print or log tokens; put an account, username or absolute project path into a
  tracked file.

Scientific settings are not infrastructure knobs: do not change learning rate, batch
size, accumulation, sequence length, epochs, LoRA rank, precision, seed or
`save_total_limit` in `config/lora.toml` or `config/full_sft.toml` to make a job fit or
finish. Smoke tests may override only `--max-steps` and `--output-dir`, labelled as
smoke runs. If memory or time does not fit, report it and propose options.

Also: no model loading or CUDA work on login nodes (`--check-only` loads neither model
nor tokenizer); never retry a failed GPU job automatically; never claim a job was
submitted, started or finished without showing `squeue`/`sacct` output; never invent
module names, accounts, paths or Slurm options beyond `docs/JUPITER.md`.

## Step 1: find out where you are

Run `${CLAUDE_SKILL_DIR}/scripts/context.sh` (read-only):

- `local`: the usual case. Validate locally and hand the user exact commands for a login
  node, with user-specific values as `<placeholder>`.
- `jupiter-login`: `$PROJECT` active on a login node. You may run read-only status
  commands and dry runs; everything in the safety list still needs approval.
- `jupiter-job`: inside an allocation; do not start further work.

## Step 2: collect the run parameters

| Parameter           | Notes                                                                                     |
| ------------------- | ----------------------------------------------------------------------------------------- |
| `<budget>`          | Slurm account; ask, never guess (`jutil user projects`, `jutil user cpuquota`)            |
| method and profile  | LoRA: `lora-single` (smoke) or `lora-ddp`; Full SFT: `full-fsdp2`                         |
| configuration       | `config/lora.toml` or `config/full_sft.toml`, or a reviewed copy for a new experiment     |
| `--train-data`      | prepared split (JSONL, JSON, Parquet or `save_to_disk` dir) under `$UKRSCISUMM_WORK/data` |
| `--eval-data`       | separate validation split; overlap with train is rejected                                 |
| `--dataset-version` | dataset release recorded in `run.json`                                                    |
| `--output-dir`      | new directory under `$UKRSCISUMM_RUNS`; overrides `training.output_dir`                   |
| `--time HH:MM:SS`   | production at most 12:00:00; `--devel` defaults to 00:30:00, at most 02:00:00             |

Always pass `--output-dir` under `$UKRSCISUMM_RUNS`: the configured `outputs/...` default
would write into the repository checkout. The base checkpoint (`[model] model_id`, and
`revision` if set) must be staged in `$HF_HOME`; see `docs/JUPITER.md#staging`.

## Step 3: validate locally

```bash
uv run --locked pytest tests/training/test_cli.py tests/training/test_artifacts.py
uv run --locked --extra training pytest tests/training     # CPU, tiny Gemma 3, no downloads
uv run --locked python scripts/train_sft.py --help
bash -n scripts/jupiter/*.sh scripts/jupiter/*.sbatch
```

The second command syncs the training extra into the local `.venv`; run
`uv sync --locked` afterwards to restore the default environment. With local copies of
the splits, `python scripts/train_sft.py --config ... --train-data ... --check-only`
(training extra) validates records, prompt rendering, split separation, the output
directory and the resume target without any model.

## Step 4: preflight and submit

Give the user the short `make` lines, not `submit.sh` calls, unless a run needs options
they lack. After `source scripts/jupiter/login.sh <project>`:

```bash
make train-smoke METHOD=full        # or lora: 4 steps on the 8 longest examples
make watch                          # newest job, or JOB=<jobid>
make runs                           # compare runs by examples seen, loss, memory, hours
make train METHOD=full STEPS=<n>    # the same line again resumes an interrupted run
make push RUN=<run> REPO=<user>/<name> CHECKPOINTS=<step>   # Hugging Face, approval needed
```

These targets submit directly, so run them yourself only with `DRY_RUN=1` unless the user
approved the allocation. They call `scripts/jupiter/train.sh`, which wraps `submit.sh`:

`submit.sh` without `--submit` checks that the profile matches `method` in the
configuration, runs `train_sft.py --check-only` on the login node and prints the `sbatch`
command. Show it with the profile, wall time and account, ask for approval, then rerun
with `--submit`.

LoRA smoke test on one GPU (development reservation):

```bash
scripts/jupiter/submit.sh lora-single --account <budget> --time 00:30:00 --job-name lora-smoke -- \
  --config config/lora.toml --train-data "$UKRSCISUMM_WORK/data/<train>.jsonl" \
  --eval-data "$UKRSCISUMM_WORK/data/<validation>.jsonl" \
  --output-dir "$UKRSCISUMM_RUNS/<lora-smoke>" --max-steps 2
```

LoRA with DDP on four GPUs:

```bash
scripts/jupiter/submit.sh lora-ddp --account <budget> --time <HH:MM:SS> --job-name <name> -- \
  --config config/lora.toml --train-data "$UKRSCISUMM_WORK/data/<train>.jsonl" \
  --eval-data "$UKRSCISUMM_WORK/data/<validation>.jsonl" --dataset-version <version> \
  --output-dir "$UKRSCISUMM_RUNS/<lora-run>"
```

Full SFT with FSDP2 on four GPUs: same arguments with `full-fsdp2` and
`--config config/full_sft.toml`. Run it first with `--time 00:30:00 --max-steps 2` and a smoke
output directory, then the production job with a measured `--time`.

DDP changes the effective batch size (per-device batch times accumulation times four);
`run.json` records the world size and effective batch size. Comparisons need the same world size or an explicit,
recorded adjustment by the user.

## Step 5: monitor

```bash
scripts/jupiter/job_status.sh <jobid> "$UKRSCISUMM_RUNS/<run>"
```

Shows `squeue`, `sacct` with steps, the log tail (rank 0 logs only), the LLview link and
`ukrscisumm checkpoints` output: run status, final artifacts, every checkpoint with its
completeness and the newest complete one. Training finished only when `run.json` says
`completed` and `adapter/` (LoRA) or `model/` (Full SFT) exists.

## Step 6: resume

Read [references/checkpoints.md](references/checkpoints.md) first. After a timeout or
failure, inspect the run, then resubmit the identical command plus
`--resume-from-checkpoint latest`, which selects the newest complete checkpoint and
refuses to start if none is complete. The preflight resolves and prints the same
checkpoint. To queue the resume behind a running job, add
`--dependency afterany:<jobid>` (approval needed like any submission). Never resume into
a directory that already has a final artifact; never delete an incomplete checkpoint.

## Step 7: verify the artifact

Hand over to `/jupiter-inference` with `--adapter-path <run>/adapter` (LoRA, base model
staged) or `--model-id <run>/model` (Full SFT) and a smoke request file.

## Reporting

State what ran locally and its results, the exact cluster commands with placeholders,
job ids with their verified state, `run.json` status, global step and checkpoint
completeness, and what remains unverified. Put longer notes in
`.artifacts/jupiter-training/`.
