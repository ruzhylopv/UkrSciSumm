# Running UkrSciSumm on JUPITER

Operational reference for batch inference and supervised fine-tuning on the JUPITER
Booster at JSC. The `/jupiter-inference` and `/jupiter-training` Claude Code skills use
this page and the scripts in `scripts/jupiter/`. Nothing here has been executed on
JUPITER yet; the [remote validation checklist](#remote-validation-checklist) lists what
must be confirmed on the system.

JUPITER documentation states that the system is in an Early-Access phase and that the
documentation may be out of sync with the system. Facts below were read on 2026-12-02;
recheck the linked page when a command or limit disagrees with the system.

## Verified facts

| Topic              | Fact used by the scripts                                                                                                                                                                                                                                 | Source                                                                                                                                                                                                                        |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Node               | 4 GH200 superchips: Grace (Arm Neoverse-V2), 72 cores and 120 GB LPDDR5X each; Hopper GPU with 96 GB HBM3. RHEL 9. Login nodes are GH200 (Arm) too                                                                                                       | [configuration](https://apps.fz-juelich.de/jsc/hps/jupiter/configuration.html#jupiter-booster-design)                                                                                                                         |
| Partition          | `booster`: default 1 h, maximum 12 h; nodes are exclusive; charged nodes multiplied by wall time, independent of requested GPUs                                                                                                                          | [batch system](https://apps.fz-juelich.de/jsc/hps/jupiter/batchsystem.html#available-partitions)                                                                                                                              |
| Development        | `--reservation=develbooster` inside `booster`: at most 4 nodes per job, 4 nodes and 4 submitted jobs per user, 120 minutes per job                                                                                                                       | [batch system](https://apps.fz-juelich.de/jsc/hps/jupiter/batchsystem.html#develbooster-reservation)                                                                                                                          |
| GPUs               | GRES is typed `gpu:gh200` (`sinfo -p booster -o "%G"`, 2026-12-12); an untyped `--gpus-per-task=1` is refused ("Invalid GRES specification"), so jobs request `--gres=gpu:gh200:N`; "Production workloads must use all available GPU resources per node" | [batch system](https://apps.fz-juelich.de/jsc/hps/jupiter/batchsystem.html#generic-resources-features-and-topology-aware-allocations)                                                                                         |
| GPU binding        | One GPU per task through `CUDA_VISIBLE_DEVICES`; a single task also sees one GPU and must export `CUDA_VISIBLE_DEVICES=0,1,2,3` before `srun`, which then keeps the value                                                                                | [GPU computing](https://apps.fz-juelich.de/jsc/hps/jupiter/gpu-computing.html#gpu-visibility-affinity)                                                                                                                        |
| CPU binding        | `srun` does not inherit `--cpus-per-task`; export `SRUN_CPUS_PER_TASK`. Affinity options belong to `srun`. SMT is off. GPU i has affinity to cores 72i to 72i+71                                                                                         | [affinity](https://apps.fz-juelich.de/jsc/hps/jupiter/affinity.html)                                                                                                                                                          |
| Network            | Internet on login nodes only (ports such as 80/443); download files there and use offline mode in jobs                                                                                                                                                   | [batch system](https://apps.fz-juelich.de/jsc/hps/jupiter/batchsystem.html#internet-access)                                                                                                                                   |
| SSH                | Outgoing SSH from JSC systems is not allowed, so transfers start on the other machine                                                                                                                                                                    | [access](https://apps.fz-juelich.de/jsc/hps/jupiter/access.html#restrictions), [environment](https://apps.fz-juelich.de/jsc/hps/jupiter/environment.html#transferring-files-with-scp-rsync-etc)                               |
| Project            | `jutil env activate -p <project>` exports `$PROJECT`; `jutil user projects` and `jutil user cpuquota` list projects and budgets                                                                                                                          | [environment](https://apps.fz-juelich.de/jsc/hps/jupiter/environment.html#active-project), [JSC tools](https://apps.fz-juelich.de/jsc/hps/jupiter/jsctools.html)                                                              |
| Storage            | `$HOME` 20 GB and 80k files; `$PROJECT` 20 TB and 4M files, backed up; `$SCRATCH` not backed up, files deleted 90 days after last modification and access; `$FSCRATCH` after 30 days                                                                     | [file systems](https://apps.fz-juelich.de/jsc/hps/jupiter/filesystems.html), [FAQ](https://apps.fz-juelich.de/jsc/hps/jupiter/faq.html#what-data-quotas-do-exist-and-how-to-list-usage)                                       |
| Software           | Stage 2026 provides `Python/3.13.5` and `CUDA/13` (13.0.0 on JUPITER); there is no PyTorch module listed                                                                                                                                                 | [stages changelog](https://software-team.pages.jsc.fz-juelich.de/stages-changelog/)                                                                                                                                           |
| Distributed launch | One task per node runs `torchrun` (or `accelerate launch`) with `NCCL_SOCKET_IFNAME=ib0`, `GLOO_SOCKET_IFNAME=ib0`, `NCCL_NET_PLUGIN=none` on JUPITER, no `i` hostname suffix                                                                            | [PyTorch at JSC recipe](https://gitlab.jsc.fz-juelich.de/sdlaml/pytorch-at-jsc), commit `c25a276`, files `README.md`, `modules.sh`, `apptainer/run.sbatch`                                                                    |
| Containers         | Apptainer needs the `container` group from JuDoor; `--nv` binds the host CUDA driver; images must match aarch64                                                                                                                                          | [container runtime](https://apps.fz-juelich.de/jsc/hps/jupiter/container-runtime.html)                                                                                                                                        |
| Monitoring         | `squeue`, `sacct -j`, `scontrol show job`; job report at `llview.fz-juelich.de/jupiter/<jobid>`; `sgoto <jobid> <node>` opens a shell on an allocated node                                                                                               | [batch system](https://apps.fz-juelich.de/jsc/hps/jupiter/batchsystem.html#slurm-commands), [JSC tools](https://apps.fz-juelich.de/jsc/hps/jupiter/jsctools.html), [FAQ](https://apps.fz-juelich.de/jsc/hps/jupiter/faq.html) |

## Documentation conflicts

- Default partition: the batch system page names `booster` and, in its option table,
  `batch`; the templates there use `--partition=all`. The scripts always pass
  `--partition=booster`, the only partition the page lists.
- Compute node file systems: the file system table lists `$SCRATCH` and `$DATA` on compute
  nodes, while a FAQ warning says only `$HOME` and `$PROJECT` are mounted there. All job
  inputs, caches, and outputs therefore live under `$PROJECT`.
- `$FSCRATCH` appears in the file system table, but the build-up page says it is still in
  acceptance. It is not used.
- The GPU page writes `--gpus-per-tasks=1` in prose and `--gpus-per-task=1` in examples;
  the scripts use the example spelling.
- The container page says images cannot be built on JUPITER and, later, that rootless
  builds work. Containers are not the primary path (see below).
- The login node count is 12 on the configuration page and `login01` to `login10` on the
  access page. Use `login.jupiter.fz-juelich.de`.
- Login node limits (20 processes, 25 % of memory) come from a summarized part of the
  access page; treat them as approximate and run heavy setup with `nice`.
- The single-task GPU note says the behaviour "will soon be modified". Every job task
  checks how many GPUs it sees and fails instead of running on the wrong devices.

## Environment strategy

Primary: native `uv` on the host. The project requires Python 3.14 (`.python-version`
pins 3.14.8) and `uv.lock` pins torch 2.15.0, whose `cp314 manylinux_2_28_aarch64` wheel
pulls the CUDA 13.2 runtime, cuDNN, and NCCL 2.30.7 as PyPI wheels. RHEL 9 satisfies
`manylinux_2_28`. The Stage 2026 Python module is 3.13.5, so modules cannot provide the
interpreter; `uv` installs a managed CPython 3.14 under `$PROJECT` instead
(`UV_PYTHON_PREFERENCE=only-managed`). No module is loaded; the GPU driver comes from the
host.

Not used: Apptainer. JSC images and the NGC PyTorch images used in the recipe ship
Python 3.12 and another torch build, so the locked stack would still need its own
interpreter and wheels inside the image, image builds on JUPITER are documented
inconsistently, and access requires a separate JuDoor grant. Conda is not used.

Installing `uv`: if `command -v uv` fails on a login node, install the standalone binary
into your user space (for example `~/.local/bin`) following the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/), or
copy the aarch64 Linux binary from another machine. Do not install software globally.

## Storage layout

`scripts/jupiter/environment.sh` derives every location from `$PROJECT` and `$USER`;
override any variable before sourcing it.

| Variable                | Default                              | Content                                                     |
| ----------------------- | ------------------------------------ | ----------------------------------------------------------- |
| `UKRSCISUMM_ROOT`       | repository containing the script     | clone of this repository under `$PROJECT`, with its `.venv` |
| `UKRSCISUMM_WORK`       | `$PROJECT/$USER/ukrscisumm`          | work root                                                   |
| `UKRSCISUMM_RUNS`       | `$UKRSCISUMM_WORK/runs`              | inference outputs, checkpoints, final adapters and models   |
| `UKRSCISUMM_LOGS`       | `$UKRSCISUMM_WORK/logs`              | Slurm logs `<job name>-<job id>.out`                        |
| `HF_HOME`               | `$UKRSCISUMM_WORK/cache/huggingface` | staged checkpoints (`hub/`) and dataset caches              |
| `HF_TOKEN_PATH`         | `$HOME/.cache/huggingface/token`     | optional token, kept in `$HOME`, never in the project       |
| `UV_CACHE_DIR`          | `$UKRSCISUMM_WORK/cache/uv`          | wheel cache                                                 |
| `UV_PYTHON_INSTALL_DIR` | `$UKRSCISUMM_WORK/python`            | managed CPython 3.14                                        |

Final adapters and Full SFT exports stay under `$PROJECT`, which is backed up. Never keep
the only copy of a trained model on `$SCRATCH` or `$FSCRATCH`. Project directories are
writable by all project members; set restrictive permissions on private data.

## One-time setup on a login node

```bash
ssh <user>@login.jupiter.fz-juelich.de
jutil env activate -p <project>
mkdir -p "$PROJECT/$USER" && cd "$PROJECT/$USER"
git clone <repository-url> UkrSciSumm && cd UkrSciSumm
nice scripts/jupiter/setup_env.sh
```

After every later login, one line prepares the shell: it activates the project, puts
`uv` on `PATH`, exports the locations below and changes to the repository. `$PROJECT` is
not set yet at that point, so give the clone's full path, or define an alias for this line
in `~/.bashrc`:

```bash
source <clone>/scripts/jupiter/login.sh <project>
```

`setup_env.sh` refuses to run inside a job or on a non-aarch64 machine, installs the
managed interpreter, runs `uv sync --locked --extra training --extra evaluation` (both
extras include the inference extra), verifies the environment against `uv.lock`, and
imports the ML and metric libraries without touching CUDA. `scripts/jupiter/setup_env.sh --check` only
verifies. The first run downloads several GB of wheels.

## Staging

Compute nodes have no internet access, so everything a job reads must exist under
`$PROJECT` before submission.

- Model: `scripts/jupiter/stage_model.sh lapa-llm/lapa-v0.1.3-instruct <commit>` lists
  the files and sizes; add `--download` to fetch them into `$HF_HOME`. The script prints
  the snapshot commit; pass it to inference with `--revision <commit>`. Gated models
  need `hf auth login` beforehand (run by the user; the token stays in `$HOME`).
- Adapters and Full SFT exports trained elsewhere: copy the whole `adapter/` or `model/`
  directory, started from the source machine because JUPITER cannot open outgoing SSH,
  for example `rsync -a runs/lora/adapter <user>@login.jupiter.fz-juelich.de:<dest>`.
  LoRA inference also needs the base checkpoint staged at the adapter's base revision.
- Data: copy request files, silver page files, and training splits the same way into
  `$UKRSCISUMM_WORK/data`. Silver spans reference page files relative to the request
  file, so keep that layout.

Jobs set `HF_HUB_OFFLINE=1`, pass `--local-files-only` to inference, and use
`uv run --locked --offline --no-sync`, so a missing artifact fails immediately instead of
downloading.

## Launch topology

| Workload        | Profile           | Tasks per node | GPUs per task | CPUs per task | Launcher                                                                 |
| --------------- | ----------------- | -------------- | ------------- | ------------- | ------------------------------------------------------------------------ |
| Inference smoke | `inference-smoke` | 1              | 1             | 72            | `srun` runs one `ukrscisumm summarize` worker                            |
| Inference batch | `inference-batch` | 4              | 1             | 72            | `srun` runs one worker per GPU; worker i takes request positions i mod n |
| LoRA, one GPU   | `lora-single`     | 1              | 1 used        | 288           | `python scripts/train_sft.py`                                            |
| LoRA, DDP       | `lora-ddp`        | 1              | 4             | 288           | `torchrun --standalone --nproc-per-node 4`                               |
| Full SFT, FSDP2 | `full-fsdp2`      | 1              | 4             | 288           | `accelerate launch --config_file config/accelerate_fsdp2.yaml`           |
| Evaluation      | `evaluation`      | 1              | 1             | 72            | `srun` runs one `ukrscisumm evaluate` on the test split                  |

Inference runs independent model replicas: Lapa in BF16 needs about 24 GB, which fits one
96 GB GPU, so four workers use the whole node, as the billing rule expects, without
tensor parallelism. The batch script unsets `CUDA_VISIBLE_DEVICES` before `srun` so that
Slurm binds one GPU per task; each task fails if it sees a different number. After the
workers finish, the batch step merges the shard files and exits non-zero if any request
failed or has no record. Shard files are named after the worker count, so resume with
the same number of nodes.

Training uses one node, matching the project allocation of four GPUs. The training
script exports `CUDA_VISIBLE_DEVICES` (one or four devices) before `srun`, as the GPU page
requires for single-task jobs, and launches the same commands as
`src/ukrscisumm/training/README.md`. On one node `torchrun --standalone` and Accelerate's
local rendezvous need no `MASTER_ADDR`; the JSC network variables are exported anyway.
Multi-node training is not templated.

Both job scripts verify the environment with `uv sync --locked --offline --check` and
log the node list, GPU names, driver version, and Git commit. The check skips
`nvidia-cusparselt-cu13` (`--inexact --no-install-package`): its aarch64 wheel records
the platform tag `manylinux2014_sbsa`, which uv does not recognize, so uv reports the
installed package as mismatched after every reinstall (checked on JUPITER 2026-12-12).
Every other locked package is still checked. `submit.sh` adds
`--account`, `--time`, `--output`, `--chdir`, and, for development, the reservation.

## Training and evaluation shortcuts

After `source scripts/jupiter/login.sh <project>`, `make` fills in the paths, the budget
and the job arguments, runs the preflight, and submits:

```bash
make train-smoke METHOD=full        # 4 steps on the 8 longest training examples
make watch                          # follow the log of your newest job
make runs                           # status, examples seen, losses, peak memory, hours
make train METHOD=full STEPS=501    # one epoch; the same line again resumes an interrupted run
make evaluate RUN=<run>             # summaries of the test split, then their scores
make hf-login                       # once, before the first upload
make push RUN=<run> REPO=<user>/<name> CHECKPOINTS=512
```

`METHOD` is `full` (FSDP2) or `lora` (DDP), both on one node with four GPUs. Full SFT has a
shorter `max_seq_length` than the release, so the first run writes
`$UKRSCISUMM_WORK/data/<release>-max45056` without the longer training and validation examples;
one epoch is then 501 steps instead of 512. The test split is the same for both.
`AFTER=<job id>` starts the job only if that one succeeded, such as its smoke test. `DRY_RUN=1`
prints the `sbatch` command without submitting. `STEPS` defaults to `max_steps` of the
configuration and `TIME` to 12:00:00 (01:00:00 for the smoke test); `RELEASE`, `NAME` and
`ACCOUNT` are optional. The budget is `UKRSCISUMM_ACCOUNT`, which `login.sh` sets to the
project unless it is exported already. The run directory is
`$UKRSCISUMM_RUNS/<method>-<release>-<steps>steps`, and a second job for a run that is
still queued or running is refused. `make push` uploads the final artifact to the
root of a Hugging Face repository, created private, and the listed LoRA checkpoints to
`checkpoint-<step>/`, without optimizer state or `run.json`. It runs on a login node, because
compute nodes have no internet, and works while the job is still training. Details: `scripts/jupiter/train.sh` and
`push.sh`.

`make evaluate` queues the summaries and, after them, the scores, with the prompt and output
limit of the baseline. `RUN` is a training run or `base`; `CHECKPOINT=<step>` selects a LoRA
checkpoint. While the model is still training, the jobs wait for it to succeed. `BEGIN=now`
(or a later time such as `now+3hours`) queues them without that wait, for a checkpoint that
will be saved before the long queue ends; the summaries fail if it is not there yet. Run the same
line again after a failure: interrupted summaries resume and finished ones are only scored.

## Submission workflow

The steps behind the shortcuts, also used for inference and evaluation:

01. Preflight and print, which costs nothing:

    ```bash
    scripts/jupiter/submit.sh inference-smoke --account <budget> --time 00:30:00 -- \
      "$UKRSCISUMM_WORK/data/smoke.jsonl" "$UKRSCISUMM_RUNS/inference-smoke" \
      --revision <commit>
    ```

    The preflight runs on the login node with `HF_HUB_OFFLINE=1`: `summarize --check-only`
    validates requests, silver spans, existing shards, and the cached configuration and
    tokenizer; `train_sft.py --check-only` validates the configuration, splits, output
    directory, and resume checkpoint; `evaluate --check-only` validates the predictions
    against the release and confirms the encoder is cached. None loads weights or touches
    a GPU.

02. After explicit approval of the allocation, rerun the same command with `--submit`.

03. List all your jobs with `make jobs` (`ACTIVE=1`, `SINCE=YYYY-MM-DD`; `make jobs-watch`
    redraws it every minute). Monitor one with `scripts/jupiter/job_status.sh <jobid> [run_dir]` (queue, accounting with
    job steps, log tail, LLview link, shard progress with evaluation metrics, or
    checkpoint completeness).

Wall time is required for production profiles (at most 12:00:00) and defaults to
00:30:00 on the development reservation (at most 02:00:00).

## Resume and reproducibility

- Inference: resubmit the identical command with `--resume` among the summarize options.
  Completed requests are skipped, failed ones retried, and an incomplete final line left
  by an interrupted write is dropped. Each worker invocation writes
  `summaries.shard-XX-of-YY.run-<jobid>.json` with configuration hashes, library
  versions, Git revision, Slurm allocation, runtime, and counts; records carry the job id.
- Training: pass `--resume-from-checkpoint latest`, which selects the newest complete
  checkpoint (trainer state written last, matching step, optimizer and scheduler state)
  and skips newer checkpoints interrupted while saving. Use
  `uv run --locked --no-sync ukrscisumm checkpoints <run_dir>` to inspect them, and
  `--dependency afterany:<jobid>` to queue the resume behind a running job. `run.json`
  records the configuration, dataset fingerprints, versions, Git revision, the Slurm
  allocation (`environment.scheduler`), hardware, and the resolved resume checkpoint.
- Jobs are never requeued or retried automatically. Checkpoints and outputs are never
  deleted by the scripts; `save_total_limit` in the training configuration controls
  rotation.

## Troubleshooting

| Symptom                                                         | Check                                                                                                              |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `PROJECT is not set`                                            | `jutil env activate -p <project>` in the submitting shell                                                          |
| `The environment is outdated`                                   | rerun `nice scripts/jupiter/setup_env.sh` on a login node after pulling                                            |
| `LocalEntryNotFoundError`, `couldn't connect to huggingface.co` | stage the checkpoint at the requested revision; check `HF_HOME` matches between login shell and job                |
| `sees CUDA_VISIBLE_DEVICES=...` from a task                     | GPU binding changed; compare with the GPU page and adjust the `#SBATCH` lines                                      |
| `CUDA driver version is insufficient`                           | the host driver is older than the CUDA 13 wheels need; report `nvidia-smi` output to JSC support                   |
| CUDA out of memory                                              | inference: lower summarization budgets; training: profile sequence lengths; do not change hyperparameters silently |
| NCCL timeout or hang at start                                   | log `NCCL_DEBUG=INFO`; confirm `ib0` exists (`ip link`); check that all ranks started in the log                   |
| `Transport retry count exceeded`                                | fabric error per the FAQ; resubmit only with approval                                                              |
| Job killed without message                                      | LLview job report and `sinfo -n <node> --list-reasons --long` (FAQ)                                                |
| Disk quota exceeded                                             | `jutil user dataquota` and `jutil project dataquota -p <project>`; caches must not live in `$HOME`                 |

## Remote validation checklist

Not executed yet. Run in order and keep the outputs in `.artifacts/jupiter-validation/`.

01. Login node: `uname -m` prints `aarch64`; `jutil user projects` shows the project and
    budget; `echo $PROJECT` after activation.
02. `nice scripts/jupiter/setup_env.sh`, then `scripts/jupiter/setup_env.sh --check`.
03. `scripts/jupiter/stage_model.sh lapa-llm/lapa-v0.1.3-instruct <commit>`, then with
    `--download` after approval; record the printed commit and size.
04. Inference preflight with a two or three request file: `submit.sh inference-smoke`
    without `--submit`.
05. Approved inference smoke job: check `nvidia-smi` line and driver in the log,
    `require_gpu_count` passing, `cuda:0` and `torch.bfloat16` in the runtime record,
    finite elapsed times, and `summaries.report.json` with no failures.
06. Training preflights for `config/lora.toml` and `config/full_sft.toml`.
07. Approved `lora-single --time 00:30:00` with `--max-steps 2` and a separate `--output-dir`:
    finite loss, `run.json` with `environment.scheduler`, peak memory.
08. Approved `full-fsdp2 --time 00:30:00` with `--max-steps 2`, `save_steps = 1` in a copied
    configuration and its own output directory: four ranks, checkpoint written with
    `optimizer_0/.metadata`, `ukrscisumm checkpoints` reports it complete, then a resume job
    with `--resume-from-checkpoint latest`.
09. Approved `inference-batch` on one node with a small file: four distinct GPUs in the
    four manifests, merged output in request order.
10. LoRA and Full SFT artifacts through `summarize --adapter-path` and
    `summarize --model-id <run>/model`.

## Limitations

- No command here has run on JUPITER. GPU binding under the new `psslurm` backend,
  `ib0` naming, CUDA 13.2 wheels with the installed driver, and BF16, SDPA, NCCL, and
  FSDP2 behaviour are unverified.
- No signal handling before the wall time limit: work since the last checkpoint is lost
  at timeout, and inference resumes from flushed records.
- Multi-node training, tensor-parallel inference, vLLM, and containers are not provided.
- `jutil` compute usage is updated once per day and data quotas every 8 hours, so a
  budget check right after a job does not include it.
- `lora-single` leaves three GPUs idle on a node billed in full; use it for smoke tests
  and prefer `lora-ddp` for production, as the batch system page requests.
