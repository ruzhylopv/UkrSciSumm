# Training launch topology on JUPITER

All profiles use one Booster node (4 GH200, 288 Grace cores), one Slurm task with all
CPUs, and the launch commands of `src/ukrscisumm/training/README.md`. The job script is
`scripts/jupiter/train_sft.sbatch single|ddp|fsdp2`, submitted by `submit.sh`.

| Profile       | Launcher argument | Visible GPUs | Command inside the task                                                                 | Processes |
| ------------- | ----------------- | ------------ | --------------------------------------------------------------------------------------- | --------- |
| `lora-single` | `single`          | `0`          | `python scripts/train_sft.py ...`                                                       | 1         |
| `lora-ddp`    | `ddp`             | `0,1,2,3`    | `torchrun --standalone --nproc-per-node 4 scripts/train_sft.py ...`                     | 4         |
| `full-fsdp2`  | `fsdp2`           | `0,1,2,3`    | `accelerate launch --config_file config/accelerate_fsdp2.yaml scripts/train_sft.py ...` | 4         |

## Why one task with a launcher

- The JSC PyTorch recipe starts one task per node and lets `torchrun` (or
  `accelerate launch`, which wraps `torch.distributed.run`) spawn one process per GPU.
- On JUPITER a single task sees one GPU unless `CUDA_VISIBLE_DEVICES=0,1,2,3` is exported
  before `srun` (GPU computing page). The job script exports the device list and every
  task checks that it sees the expected number of devices.
- `SRUN_CPUS_PER_TASK` is exported from `SLURM_CPUS_PER_TASK`, because `srun` no longer
  inherits `--cpus-per-task` (affinity page).
- On one node, `torchrun --standalone` and Accelerate's single-machine mode rendezvous on
  localhost, so no `MASTER_ADDR` is needed. `NCCL_SOCKET_IFNAME=ib0`,
  `GLOO_SOCKET_IFNAME=ib0` and `NCCL_NET_PLUGIN=none` follow the JSC recipe for JUPITER.
- `srun --kill-on-bad-exit=1` ends the step when the launcher fails.

## Method guards in the library

- `create_sft_trainer` rejects one process seeing several GPUs (implicit
  `nn.DataParallel`), so `single` exports exactly one device.
- Full SFT with more than one process requires the FSDP2 plugin; DDP for full weights is
  rejected (`verify_distributed_strategy`).
- `submit.sh` checks that the profile matches `method` in the configuration before
  printing or submitting.

## FSDP2 configuration (`config/accelerate_fsdp2.yaml`)

- `fsdp_version: 2`, `num_processes: 4`, `num_machines: 1`, `mixed_precision: bf16`.
- `fsdp_transformer_layer_cls_to_wrap: Gemma3DecoderLayer,SiglipEncoderLayer`: the default
  wrap policy fails on Gemma 3 (verified on CPU in task 05).
- `fsdp_cpu_ram_efficient_loading: true` with `fsdp_sync_module_states: true`: rank 0
  materializes weights and broadcasts them. Transformers 5.23 may still read a full copy
  per process into host memory; a node has 480 GB, Lapa in float32 needs about 48 GB per
  copy. Unverified on GH200.
- `fsdp_state_dict_type: SHARDED_STATE_DICT` for checkpoints; the final export switches
  to a full state dict and writes `model/` with `save_pretrained`.
- `fsdp_activation_checkpointing: false`: Transformers raises when both FSDP and HF
  activation checkpointing are enabled; `gradient_checkpointing = true` in the training
  configuration provides it.

Changing any of these is an experiment change: record it and ask first.

## Multi-node

Not templated. It would need `--nodes`, a rendezvous on the first host (no `i` suffix on
JUPITER), `num_machines` and `machine_rank` per node, and a new validation round. The
project allocation is four GPUs.
