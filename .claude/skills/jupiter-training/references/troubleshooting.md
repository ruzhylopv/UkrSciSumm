# Training troubleshooting

Start with `scripts/jupiter/job_status.sh <jobid> <run_dir>`, then the shared table in
`docs/JUPITER.md#troubleshooting`. Diagnose from logs, `run.json` and `ukrscisumm checkpoints`; resubmit only with approval and never change scientific settings to make a
job pass.

| Symptom                                            | Likely cause                                                  | Action                                                                                               |
| -------------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Preflight `already contains checkpoints`           | output directory reused without resume                        | add `--resume-from-checkpoint latest`, or use a new `--output-dir`                                   |
| Preflight `contains no complete checkpoint`        | every checkpoint interrupted while saving                     | inspect with `ukrscisumm checkpoints`; a new output directory restarts the run                       |
| Preflight `already contains a final ... artifact`  | run finished                                                  | use a new output directory; never overwrite `adapter/` or `model/`                                   |
| `DatasetValidationError`                           | invalid records, split overlap by id, source or document      | fix the dataset upstream; this skill does not edit datasets                                          |
| `exceeds max_seq_length=N` at trainer setup        | examples longer than the configured length (no truncation)    | report counts; sequence length is a scientific setting                                               |
| `submit.sh: ... needs a configuration with method` | profile and configuration disagree                            | LoRA with `lora-*`, Full SFT with `full-fsdp2`                                                       |
| `Task 0 sees CUDA_VISIBLE_DEVICES=...`             | GPU binding differs from the documented single-task behaviour | stop; report the line; review the GPU page before editing `train_sft.sbatch`                         |
| `torchrun` rejected: one process sees several GPUs | `single` with more visible devices                            | use `lora-ddp`, or keep `single` with one device                                                     |
| Full SFT `requires FSDP2 on GPUs`                  | full method launched with torchrun or several plain processes | use `full-fsdp2`                                                                                     |
| `Could not find the transformer layer class`       | FSDP wrap classes do not match the checkpoint architecture    | check the model class; changing the wrap list needs approval                                         |
| `CUDA out of memory`                               | sequence length, batch size, FSDP host or device memory       | report peak memory from the log or `run.json`; propose options, do not edit hyperparameters silently |
| Host OOM or killed while loading Full SFT          | each rank reads a full float32 copy into host memory          | check LLview memory; report before changing loading options                                          |
| NCCL timeout, hang after "Initializing"            | rank failed early, interface or plugin mismatch               | find the first failing rank in the log; rerun only with approval and `NCCL_DEBUG=INFO`               |
| Job ends at wall time                              | `max_steps` larger than the allocation                        | resume with `latest`; queue it with `--dependency afterany:<jobid>` after approval                   |
| `run.json` status `running` after the job ended    | process killed (timeout, OOM, node)                           | `sacct` State and LLview; resume with `latest`                                                       |
| Loss is NaN or not finite                          | numerics or data problem                                      | report the step and examples; do not resume blindly                                                  |
