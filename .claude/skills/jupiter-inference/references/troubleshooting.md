# Inference troubleshooting

Start with `scripts/jupiter/job_status.sh <jobid> <run_dir>`, then the shared table in
`docs/JUPITER.md#troubleshooting`. Diagnose from logs and records; do not resubmit
without approval.

| Symptom                                                   | Likely cause                                                      | Action                                                                                            |
| --------------------------------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Preflight `FileExistsError: Shard files exist`            | output directory reused                                           | add `--resume` to continue it, or choose a new output directory; never delete shards              |
| Preflight lists `invalid_requests`                        | span offsets outside the clean text, missing pages file           | fix the request file upstream; this skill does not edit datasets                                  |
| Preflight `LocalEntryNotFoundError` or offline error      | checkpoint or revision not staged in `$HF_HOME`                   | `stage_model.sh <model> <commit>` dry run, then download with approval                            |
| `PROJECT is not set` in the job log                       | job submitted from a shell without an active project              | `jutil env activate -p <project>` and resubmit with approval                                      |
| `The environment is outdated` at job start                | `.venv` differs from `uv.lock` (pull without setup)               | `nice scripts/jupiter/setup_env.sh` on a login node with approval                                 |
| `Task N sees CUDA_VISIBLE_DEVICES=...`                    | Slurm GPU binding differs from the GPU documentation              | stop; report the line and `sacct` output; adjust `#SBATCH` lines only after checking the GPU page |
| Manifest stays `running` after the job ended              | worker killed: wall time, host OOM, node failure                  | `sacct` State and the LLview report; resume with `--resume` and the same `--nodes`                |
| Manifest `failed`, zero records                           | model loading failed (missing shard, adapter base mismatch, CUDA) | read the traceback in the log; check the adapter's base model and revision                        |
| Records `failed` with `BudgetError` or `Retry cannot fit` | section exceeds the configured context budgets                    | report ids; budgets are scientific settings, change them only on request and record the change    |
| Records `failed` with output validation errors            | model output did not match the structured notes schema            | report the rate; retry with `--resume` only with approval; do not loosen validation               |
| `CUDA out of memory`                                      | long hierarchical inputs, large `max_new_tokens`                  | report the request ids and peak memory; propose smaller budgets for approval                      |
| Merge `holds request ... of another shard`                | request file changed or shard files edited after the run          | rerun with the original request file; otherwise start a new output directory                      |
| Merge reports `missing_shards`                            | a worker never started, or a different `--shard-count`            | use the worker count of the run (shard file names end with `-of-YY`)                              |
| Records show `device: cpu`                                | `device` overridden or CUDA unavailable                           | `config/lapa.toml` requests `cuda`, which fails loudly; check for overrides                       |

Elapsed time per request is in each record (`elapsed_seconds`) and the manifest has total
counts; use them to size the next batch's wall time and node count.
