# Supervised fine-tuning

Fine-tunes Lapa (Gemma 3) on prepared Ukrainian section and summary pairs with one TRL
`SFTTrainer` pipeline. `[training] method` selects what is optimized:

- `lora` trains a PEFT adapter on the frozen base model. It runs on one GPU or on several
  GPUs with DDP (`torchrun`).
- `full` trains every language model weight and keeps the vision tower frozen. It runs in
  one process for smoke tests and small models, or on four GPUs with FSDP2
  (`accelerate launch`).

Both methods share the dataset contract, validation, prompt, tokenization,
completion-only loss, checkpointing, and run metadata. The module only trains; dataset
preparation, evaluation, and inference live elsewhere.

## Quick start

```bash
uv sync --locked --extra training
```

Prepare `train.jsonl` and `validation.jsonl`, one example per line:

```json
{"source": "Текст розділу дисертації ...", "summary": "Еталонний підсумок ...", "example_id": "dis-0042:ch2", "document_id": "dis-0042"}
```

LoRA on one GPU, or on four GPUs with DDP:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --extra training python scripts/train_sft.py \
  --config config/lora.toml --train-data train.jsonl --eval-data validation.jsonl

uv run --locked --extra training torchrun --standalone --nproc-per-node 4 \
  scripts/train_sft.py --config config/lora.toml \
  --train-data train.jsonl --eval-data validation.jsonl
```

Validate a planned run without loading the model or tokenizer: the output directory,
resume checkpoint, records, prompt rendering, and split separation are checked as by
training itself, then the command exits.

```bash
uv run --locked --extra training python scripts/train_sft.py --config config/lora.toml \
  --train-data train.jsonl --eval-data validation.jsonl --check-only
```

Full SFT on four GPUs with FSDP2:

```bash
uv run --locked --extra training accelerate launch \
  --config_file config/accelerate_fsdp2.yaml \
  scripts/train_sft.py --config config/full_sft.toml \
  --train-data train.jsonl --eval-data validation.jsonl
```

Python API, the same for both methods:

```python
from ukrscisumm.training import (
    TrainingExample,
    create_dataset,
    create_sft_trainer,
    load_training_config,
)

config = load_training_config("config/full_sft.toml")
train = create_dataset([TrainingExample(source=chapter_text, summary=reference)])
trainer = create_sft_trainer(config, train, eval_dataset=validation)
result = trainer.train()
print(result.method, result.artifact_dir, result.metrics["train_loss"])
```

`create_lora_trainer()` remains as a LoRA-only entry point. Inference uses the existing
API, including `create_summarizer()`:

```python
from ukrscisumm.llm import ModelConfig, create_llm

lora = ModelConfig(
    "lapa-llm/lapa-v0.1.3-instruct",
    device="cuda",
    dtype="bfloat16",
    adapter_path="outputs/lapa-lora/adapter",
)
full = ModelConfig("outputs/lapa-full-sft/model", device="cuda", dtype="bfloat16")
llm = create_llm(full)
llm.load()
```

Both artifacts are trained on plain-text summaries. The structured Map-Reduce pipeline
that asks for JSON scientific notes is not part of this objective.

## Dataset

| Column        | Required | Meaning                                       |
| ------------- | -------- | --------------------------------------------- |
| `source`      | yes      | Dissertation section inserted into the prompt |
| `summary`     | yes      | Reference summary the model learns to produce |
| `example_id`  | no       | Identifier used in error reports              |
| `document_id` | no       | Dissertation identifier for leakage warnings  |
| `section_id`  | no       | Section identifier                            |

- Accepts `datasets.Dataset`, `datasets.IterableDataset`, or `.jsonl`, `.json`,
  `.parquet` and `save_to_disk` directories through the CLI.
- Examples longer than `max_seq_length` are rejected with their IDs and token counts,
  never truncated or split. Shorten them during dataset preparation, or leave them out with
  `uv run ukrscisumm limit-examples <release> --output-dir <dir>`, which keeps the release
  order and lists the excluded IDs in `length_limit.json`.
- A shared `example_id` or identical `source` in train and validation is an error; a
  shared `document_id` is a warning. Splits are never created here.
- Extra columns are kept but never added to prompts.

## Configuration

[config/lora.toml](../../../config/lora.toml) and
[config/full_sft.toml](../../../config/full_sft.toml) differ only in method-specific
values and in `max_seq_length`: 65,536 tokens for LoRA and 45,056 for Full SFT. Their values
are starting points, not tuned hyperparameters.

Full SFT ran out of GPU memory on four GH200 GPUs with 65,536 tokens (job 3218183). It
therefore trains without the 83 training and 9 validation examples of `chapter-summary-v1`
above 45,056 tokens, which is a limitation when comparing it with LoRA. It also keeps
activations saved for backward in CPU memory (`activation_offloading`) and disables the
autocast weight cache; neither changes the gradients. A simulation estimates a peak of about
84 of 95 GiB per GPU at that length; the smoke test has to confirm it.

- `[model]`: `model_id`, `revision`, `dtype`, `attn_implementation`, `local_files_only`.
- `[lora]`: `r`, `lora_alpha`, `lora_dropout`, `bias`, `target_modules`,
  `init_lora_weights`. Accepted only for `method = "lora"`.
- `[training]`: `method` (default `lora`), `output_dir`, `prompt_version`,
  `learning_rate` (required, method-specific), `max_seq_length`, `max_steps` or
  `num_train_epochs`, batch and accumulation, scheduler, `bf16`,
  `gradient_checkpointing`, `activation_offloading` (default `false`), `seed` (2026), logging, evaluation and checkpoint steps.

Full SFT requires `dtype = "float32"` master weights; `bf16 = true` keeps BF16 compute
through the framework mixed precision path. `--output-dir` and `--max-steps` override the
configuration from the CLI; dataset paths are never part of it.

Effective batch size is `per_device_train_batch_size` × `gradient_accumulation_steps` ×
number of processes. The example configurations both give 8 on four GPUs with accumulation 2;
LoRA on one GPU gives 2.

## How it works

|                | LoRA                                          | Full SFT                                    |
| -------------- | --------------------------------------------- | ------------------------------------------- |
| Trainable      | adapters on decoder `q/k/v/o`, `gate/up/down` | decoder, embeddings, norms, tied `lm_head`  |
| Frozen         | all base weights                              | vision tower and multimodal projector       |
| Multi-GPU      | DDP with `torchrun`                           | FSDP2 with `accelerate launch`              |
| Final artifact | `adapter/` (PEFT)                             | `model/` (Transformers model and processor) |
| Inference      | `ModelConfig(..., adapter_path=...)`          | `ModelConfig(model_id=...)`                 |

- TRL formats each example with the model's chat template and computes the loss only on
  the summary and its end-of-turn token; prompt and padding tokens are ignored. There is
  no custom training loop or loss.
- Trainability is verified before training: LoRA fails if anything besides decoder
  adapters is trainable, Full SFT fails if any language weight is frozen, any other weight
  is trainable, or PEFT adapters are attached.
- Multi-process Full SFT without FSDP2, LoRA with FSDP, and FSDP1 are rejected. This also
  rejects Accelerate's silent CPU fallback when no GPU is visible.

| Module         | Responsibility                                  |
| -------------- | ----------------------------------------------- |
| `config.py`    | TOML loading and validation                     |
| `data.py`      | Dataset contract, prompt formatting, checks     |
| `lora.py`      | LoRA target selection and adapter attachment    |
| `full.py`      | Full SFT trainability and parameter diagnostics |
| `trainer.py`   | `create_sft_trainer()`, TRL setup, export       |
| `artifacts.py` | Run metadata (versions, hardware, Git commit)   |

## FSDP2

[config/accelerate_fsdp2.yaml](../../../config/accelerate_fsdp2.yaml) is a native
Accelerate file: four local processes, FSDP2 full sharding of parameters, gradients, and
optimizer states, BF16 mixed precision, and CPU RAM efficient loading.

- Wrapped layers are set explicitly to `Gemma3DecoderLayer,SiglipEncoderLayer`. The
  default derived from `_no_split_modules` names `SiglipTextEmbeddings`, which Gemma 3
  does not contain, and Accelerate fails on it. Tied embeddings and `lm_head` stay in one
  FSDP group (Accelerate 1.15).
- Activation checkpointing comes from `gradient_checkpointing` in the TOML, so
  `fsdp_activation_checkpointing` stays false; during recomputation FSDP2 reuses the
  parameters already gathered for backward.
- Estimate for Lapa 12B: float32 weights, gradients, and AdamW states take about 16 bytes
  per parameter (≈195 GB), ≈49 GB per GPU when sharded four ways, plus activations and
  gathered BF16 layers. Each process may hold one float32 copy (≈49 GB) of CPU memory
  while loading.

## Outputs and resuming

```text
outputs/<run>/
  adapter/ | model/   final artifact for inference (written once, at the end)
  checkpoint-N/       resumable state: model, optimizer, scheduler, RNG, trainer state
  run.json            configuration, method, parameter report, data hashes, environment
  metrics.json        final metrics and training log
```

Resume an interrupted run with `--resume-from-checkpoint latest` and the same launcher
configuration. `latest` selects the newest complete checkpoint: `trainer_state.json`
(written last) with the directory's step, `scheduler.pt`, and `optimizer.pt` or the FSDP2
`optimizer_0/.metadata`. Newer checkpoints interrupted while saving are skipped with a
warning, an explicit incomplete checkpoint is rejected, and Transformers would otherwise
restart missing optimizer or scheduler state silently. `uv run --locked ukrscisumm checkpoints <run>` reports the run status, final artifacts, and each checkpoint's
completeness without loading weights. A final artifact alone cannot resume training, and
an existing artifact is never overwritten. Under FSDP2 checkpoints are sharded with distributed checkpointing;
the final model is gathered into a full state dict and written by rank zero as
safetensors with float32 weights, split into files above 50 GB. A Lapa 12B checkpoint
is estimated at about 146 GB, so `config/full_sft.toml` keeps `save_total_limit = 1`.

`run.json` records the method, parameter counts (total, trainable, frozen, language,
non-language, tied), objective and masking policy, prompt version and hash, data hashes
and supervised token counts, batch, distributed and FSDP settings, precision, seed,
runtime, GPU-hours, peak GPU memory per process, artifact type and size, library
versions, Git commit, hardware, the Slurm allocation (`environment.scheduler`), and the
resolved resume checkpoint. Source texts are never stored.

## Comparing base, LoRA, and Full SFT

Keep the base checkpoint and revision, data splits, frozen test set, prompt version,
`max_seq_length`, evaluation code, and decoding settings identical across experiments.
The shorter Full SFT limit is a known exception to state with the results.
Learning rate and step budget may differ per method; compare either the best
configurations under a documented search budget, or quality against measured compute
from `run.json`. Fewer trainable parameters alone is not evidence of efficiency.

## Tests

```bash
uv run --locked pytest
uv run --locked --extra training pytest tests/training
```

Tests build a tiny Gemma 3 locally and train both methods on CPU without downloads. They
validate the FSDP2 launcher file through Accelerate but cannot execute FSDP2, which
Accelerate enables only on GPUs. `scripts/inspect_sft.py --config ...` reports trainable
modules and parameter counts without loading weights.

## Not yet verified on GH200

Both methods have run only on CPU with a tiny model. Before real experiments:

01. Environment: `uname -m`, `nvidia-smi` with four GPUs and their memory, CUDA 13
    driver, `torch.cuda.is_bf16_supported()`, and NCCL with a short `torchrun` all-reduce.
02. Structure: `scripts/inspect_sft.py` with both configurations against Lapa; confirm
    frozen vision modules, tied weights, and no adapters for Full SFT.
03. One process: `train_sft.py --max-steps 2` with LoRA; check finite loss and memory.
04. Four processes: the FSDP2 command with `--max-steps 2` and `save_steps = 1`; check
    ranks, peak memory in `run.json`, checkpoint writing, and
    `--resume-from-checkpoint latest`.
05. Export: load `model/` and `adapter/` with
    `scripts/smoke_test_lapa.py --run-model` and summarize a Ukrainian section.
06. Profile 8K, 16K, and 32K token examples before choosing `max_seq_length`.

Slurm templates and the checklist for JUPITER are in [docs/JUPITER.md](../../../docs/JUPITER.md).

Not implemented: QLoRA, DeepSpeed, sequence packing, adapter merging, evaluation
metrics, and continued pretraining.
