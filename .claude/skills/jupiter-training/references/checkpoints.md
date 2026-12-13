# Checkpoints, inspection and safe resume

## Layout of a run directory

```
<run>/
  run.json              configuration, dataset fingerprints, versions, Git, Slurm, status
  metrics.json          written when training completes
  checkpoint-<step>/    every save_steps; rotated by save_total_limit
  adapter/              final LoRA adapter (method lora)
  model/                final Full SFT export (method full)
```

Trainer checkpoint contents (Transformers 5.23):

- LoRA: adapter weights and config, `optimizer.pt`, `scheduler.pt`, RNG state files,
  `trainer_state.json`.
- Full SFT with FSDP2: `pytorch_model_fsdp_0/` and `optimizer_0/` as sharded distributed
  checkpoints (each with `.metadata`), `scheduler.pt`, RNG state files,
  `trainer_state.json`.

## Completeness

The trainer writes the model, then optimizer and scheduler, then RNG state, and
`trainer_state.json` last; rotation of older checkpoints happens only after that. A job
killed while saving (wall time, node failure) leaves a newest checkpoint without
`trainer_state.json`. Transformers' own `get_last_checkpoint` does not check this, and a
resume silently restarts the optimizer or scheduler when their files are missing.

`ukrscisumm.training.artifacts.find_missing_resume_state` therefore requires
`trainer_state.json` with `global_step` equal to the directory step, `scheduler.pt`, and
`optimizer.pt` or `optimizer_0/.metadata`. Inspect a run without loading weights:

```bash
uv run --locked --offline --no-sync ukrscisumm checkpoints "$UKRSCISUMM_RUNS/<run>"
```

The JSON lists `status`, `method`, `global_step`, `final_artifacts`, every checkpoint with
`step`, `is_complete`, `missing` and `bytes`, and `latest_complete_checkpoint`.

## Resume semantics (`scripts/train_sft.py`)

| `--resume-from-checkpoint` | Behaviour                                                                                   |
| -------------------------- | ------------------------------------------------------------------------------------------- |
| omitted                    | new run; fails if the output directory already has checkpoints                              |
| `latest`                   | newest complete checkpoint; newer incomplete ones are skipped with a warning; fails if none |
| `<run>/checkpoint-<step>`  | that checkpoint; fails if it is incomplete                                                  |

Any run whose output directory already holds `adapter/` or `model/` is refused. `run.json`
records the resolved checkpoint as `resume_from_checkpoint`. The preflight
(`--check-only`, also run by `submit.sh`) resolves the same checkpoint on the login node.

Resume requirements:

- identical configuration, datasets, profile (world size) and output directory; a
  different world size changes data order and effective batch size;
- the same `--max-steps` as the original run unless the user decides to extend it.

## Rotation and deletion

LoRA keeps every checkpoint: `save_steps = 64` hits the end of each 512-step epoch of
chapter-summary-v1 at batch 8. For Full SFT `save_total_limit = 1` makes Transformers delete older
checkpoints, sorted by modification time, after each successful save; an incomplete
checkpoint left by an interrupted save is removed or overwritten by later saves of the
resumed run. That is library behaviour driven by the scientific configuration. The
scripts and this skill never delete checkpoints; ask the user before any manual
removal, and keep final artifacts under `$PROJECT`.

Checkpoint sizes: Full SFT optimizer state is roughly twice the float32 weights (Adam)
on top of the sharded weights; check `bytes` from `ukrscisumm checkpoints` and
`jutil project dataquota -p <project>` before long runs.
