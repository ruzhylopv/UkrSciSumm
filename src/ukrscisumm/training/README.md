# LoRA training

Train LoRA adapters for Ukrainian scientific section summarization on externally
prepared datasets. The module trains adapters only; dataset construction, document
extraction, evaluation and inference orchestration live elsewhere.

## Architecture

```text
prepared dataset (source, summary, optional ids)
  -> training.data     schema validation, split overlap checks, versioned prompt
  -> TRL SFTTrainer    native chat template, prompt-completion tokenization, label masks
  -> training.data     sequence budget and supervised-token checks (nothing truncated)
  -> training.lora     PEFT LoRA scoped to the language decoder, freeze verification
  -> TRL / Trainer     BF16, gradient accumulation and checkpointing, DDP, checkpoints
  -> outputs/RUN/      adapter/, checkpoint-N/, run.json, metrics.json
  -> llm.ModelConfig(adapter_path=...) -> existing inference and summarization APIs
```

| Module         | Responsibility                                                    |
| -------------- | ----------------------------------------------------------------- |
| `config.py`    | `[model]`, `[lora]`, `[training]` TOML tables and validation      |
| `data.py`      | `TrainingExample` contract, formatting, leakage and length checks |
| `lora.py`      | decoder-scoped target selection, PEFT attachment, diagnostics     |
| `trainer.py`   | `create_lora_trainer()`, TRL configuration, adapter export        |
| `artifacts.py` | run metadata, library versions, hardware and Git revision         |

Model and processor loading is shared with inference through
`ukrscisumm.llm.huggingface` (`load_checkpoint_metadata`, `load_pretrained_model`).
Training loads its own trainable instance on CPU; the trainer moves it to the device
chosen by the launcher. The inference backend is not used for training.

The objective is causal language modeling with teacher forcing over prompt-completion
pairs. TRL's native `completion_only_loss` masks every prompt token with `-100`; the
reference summary and the assistant end-of-turn token are supervised. Base weights are
frozen and only LoRA parameters are optimized. No custom loss or training loop exists.

### Lapa and Gemma 3

Lapa uses `Gemma3ForConditionalGeneration` with a SigLIP vision tower whose attention
layers also contain `q_proj`, `k_proj` and `v_proj`. Suffix matching or `all-linear`
would therefore adapt the vision encoder. Targets are resolved through the Transformers
decoder accessor (`model.get_decoder()`, which is `model.language_model` for Gemma 3)
and passed to PEFT as one anchored regular expression. Attachment fails when a
configured projection does not exist in the decoder, when an adapted module lies outside
it, or when any trainable parameter is not a decoder LoRA parameter. These checks are
model generic; text-only causal models use their base decoder (`model`).

Verified locally against Transformers 5.23 sources and a randomly initialized tiny
Gemma 3 model: decoder projections are `self_attn.{q,k,v,o}_proj` and
`mlp.{gate,up,down}_proj`; `forward()` accepts `labels`; text-only batches need no
`token_type_ids`; `task_type="CAUSAL_LM"` works with the conditional generation
wrapper; vision tower and projector stay frozen. The real Lapa checkpoint has not been
loaded.

## Installation

```bash
uv sync --locked --extra training
```

The `training` extra includes the `inference` extra and adds `peft`, `trl` and
`datasets`. Locked versions: torch 2.15.0, transformers 5.23.0, accelerate 1.15.0,
peft 0.21.3, trl 1.18.1, datasets 5.2.0. TRL 1.18 is the first release that follows the
Transformers 5.23 rename of `gradient_checkpointing` to `activation_checkpointing`.
Locked Linux wheels for torch, pyarrow, xxhash and pandas include CPython 3.14
`manylinux_2_28_aarch64` builds; Linux torch depends on CUDA 13 runtime wheels, so the
GH200 driver must support CUDA 13. Without torchvision, Transformers loads the Gemma 3
PIL image processor and warns; text-only training does not use it.

Importing `ukrscisumm.training` and loading configuration import none of these
libraries and touch no GPU, model or dataset.

## Dataset interface

One canonical record per example:

| Column        | Required | Meaning                                                      |
| ------------- | -------- | ------------------------------------------------------------ |
| `source`      | yes      | Ukrainian dissertation section inserted into the instruction |
| `summary`     | yes      | Reference summary supervised as the assistant turn           |
| `example_id`  | no       | Stable identifier for reports and leakage checks             |
| `document_id` | no       | Dissertation identifier for document-level leakage warnings  |
| `section_id`  | no       | Section identifier within the dissertation                   |

Other columns, such as `dataset_version` or `split`, are preserved but never added to
prompts. Columns used by the trainer (`prompt`, `completion`, `messages`, `text`,
`input_ids`, `labels` and similar) are rejected. Example JSONL line:

```json
{"source": "Розділ 2. ...", "summary": "У розділі ...", "example_id": "dis-0042:ch2", "document_id": "dis-0042", "section_id": "ch2"}
```

Python callers pass `datasets.Dataset` or `datasets.IterableDataset` objects directly,
or build one from records:

```python
from ukrscisumm.training import TrainingExample, create_dataset

train_dataset = create_dataset(
    [TrainingExample(source=section_text, summary=reference, example_id="dis-0042:ch2")]
)
```

Validation:

- `source` and `summary` must be nonempty strings; identifiers nonempty when present.
- Training and validation must be different objects; a shared `example_id` or an
  identical `source` section is an error and a shared `document_id` logs a leakage
  warning. Splits are never created here.
- After TRL tokenization every example must fit `max_seq_length` (prompt, chat
  formatting and target together) and keep at least one supervised token. Violations
  fail the run and list every example with `input_tokens` and `target_tokens`.
  Shortening or splitting is a dataset preparation decision; chunk-level examples need
  chunk-aligned targets rather than the full-section summary.
- Map-style datasets are validated before training starts. Streaming datasets are
  validated lazily and fail at the first invalid example; they require `max_steps`,
  and their row counts, content hashes and token statistics are not recorded.

Reference summaries are not checked for factual alignment with their sources; that is a
dataset quality task.

## Prompt

`prompt_version` selects a template directory under
[summarization/prompt_templates](../summarization/prompt_templates). The initial
`example-uk-section-summary-v1/user.txt` is a single user turn with a `{document}`
placeholder inside `<document>` tags. It is an example, not a validated instruction.
`section_summary_messages(document, version)` builds the same request for base and
fine-tuned model comparisons. There is no implicit latest version; add a new directory
when wording changes. `run.json` records the version and the template SHA-256.

## Configuration

[config/lora.toml](../../../config/lora.toml) contains example starting values for Lapa,
not validated hyperparameters.

`[model]` accepts the shared `ModelConfig` checkpoint keys `model_id`, `revision`,
`dtype` (`auto`, `bfloat16`, `float32`), `attn_implementation` (`sdpa`, `eager`) and
`local_files_only`. Devices come from the launcher. Pin `revision` to a commit for
experiments.

`[lora]` uses PEFT names: `r` (16), `lora_alpha` (32), `lora_dropout` (0.05), `bias`
(`none` or `lora_only`), `target_modules` (projection names, default all seven decoder
projections) and `init_lora_weights` (`true` or `gaussian`). `all-linear` and patterns
are rejected.

`[training]` uses Transformers names where they exist. Required: `output_dir`,
`prompt_version`, and exactly one of `max_steps` or `num_train_epochs`. Defaults:
`max_seq_length` 8192, `learning_rate` 2e-4, `weight_decay` 0, batch sizes 1,
`gradient_accumulation_steps` 1, `warmup_steps` 0 (integer steps or a ratio in
\[0, 1)), `lr_scheduler_type` `linear` (also `cosine`, `constant`,
`constant_with_warmup`), `max_grad_norm` 1.0, `optim` `adamw_torch_fused` (or
`adamw_torch`), `seed` 2026, `bf16` true (BF16 autocast), `gradient_checkpointing`
true (non-reentrant activation checkpointing), `logging_steps` 10. Optional:
`eval_steps` (otherwise validation runs once after training; a validation already
logged at the final step is reused), `save_steps` (otherwise
no intermediate checkpoints) and `save_total_limit`.

`max_seq_length` candidates are 8192, 16384 and 32768 tokens, subject to profiling. A
training length does not establish generation quality at longer inference contexts.

With `dtype = "bfloat16"` the frozen weights stay in BF16 and PEFT keeps LoRA weights
in FP32 under BF16 autocast. TRL packing and padding-free batching are disabled; batches
are padded dynamically with `-100` labels and zero attention on padding.

## Training

Python API:

```python
from ukrscisumm.training import create_lora_trainer, load_training_config

config = load_training_config("config/lora.toml")
trainer = create_lora_trainer(
    config, train_dataset, eval_dataset=validation_dataset, dataset_version="gold-v1"
)
print(trainer.adapter.trainable_parameters, len(trainer.adapter.adapted_modules))
result = trainer.train()
print(result.adapter_dir, result.metrics["train_loss"])
```

`create_lora_trainer()` validates data before loading weights, loads the model, attaches
the adapter, lets TRL tokenize and then checks sequence budgets. No step runs before
`train()`. `trainer.sft_trainer` exposes the underlying TRL trainer.

Single GPU. A process that sees several GPUs is rejected instead of silently using
`DataParallel`, so select one:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --extra training python scripts/train_lora.py \
  --config config/lora.toml \
  --train-data /path/to/train.jsonl \
  --eval-data /path/to/validation.jsonl \
  --dataset-version gold-v1
```

`--train-data` and `--eval-data` accept `.jsonl`, `.json`, `.parquet` or a directory
written by `Dataset.save_to_disk`. `--output-dir` and `--max-steps` override the
configuration.

Multi-GPU data parallelism uses one process per GPU through `torchrun` and the
Trainer's DDP integration; each process holds a full model replica:

```bash
uv run --locked --extra training torchrun --standalone --nproc-per-node 4 \
  scripts/train_lora.py --config config/lora.toml \
  --train-data /path/to/train.jsonl --eval-data /path/to/validation.jsonl
```

The effective batch size is
`per_device_train_batch_size × gradient_accumulation_steps × world_size`. This holds
for DDP with one GPU per process and a sized dataset sharded by the Trainer's
distributed sampler. Keep the global batch constant when changing the GPU count by
adjusting `gradient_accumulation_steps`. `run.json` records the world size, parallel
mode and effective batch. No FSDP, DeepSpeed or `device_map` sharding is configured.

## Artifacts and resuming

```text
outputs/lapa-lora/
  adapter/          adapter_config.json, adapter_model.safetensors (final, for inference)
  checkpoint-N/     adapter weights, optimizer.pt, scheduler.pt, RNG and trainer state
  run.json          configuration, base model and resolved revision, adapter diagnostics,
                    prompt version and hash, dataset version, split hashes and token
                    statistics, batch, precision, seed, library versions, hardware,
                    Git commit, checkpoints, final metrics
  metrics.json      final training and validation metrics and the trainer log history
```

No base model copy and no source text is written. The final adapter alone cannot
resume optimization. To continue an interrupted run, keep `output_dir` and pass
`--resume-from-checkpoint latest` or a `checkpoint-N` path
(`trainer.train(resume_from_checkpoint=True)` in Python). Without it, a directory that
already holds checkpoints is rejected, and a directory with a final `adapter/` is never
reused. A run that raises before the adapter is saved is marked `failed` in
`run.json`. Seeds are recorded, but bitwise determinism across hardware is not claimed.

## Inference with an adapter

```python
from ukrscisumm.llm import ModelConfig, create_llm
from ukrscisumm.summarization.prompts import section_summary_messages

llm = create_llm(
    ModelConfig(
        model_id="lapa-llm/lapa-v0.1.3-instruct",
        device="cuda",
        dtype="bfloat16",
        attn_implementation="sdpa",
        adapter_path="outputs/lapa-lora/adapter",
    )
)
llm.load()
result = llm.generate(
    section_summary_messages(section_text, "example-uk-section-summary-v1")
)
```

Set `adapter_path` in the model TOML to use the adapter with `create_summarizer()`.
The adapter's `base_model_name_or_path` must equal `model_id`, and its recorded base
revision must equal the resolved checkpoint revision when both are known. The adapter
is loaded with `is_trainable=False`, not merged. The structured map-reduce prompts
differ from the training task, so compare strategies with that difference recorded.

## Inspection and tests

`scripts/inspect_lora.py --config config/lora.toml --output report.json` reads only the
checkpoint configuration, builds the architecture on the meta device and reports the
decoder, target expression, adapted modules and parameter counts without weights.

```bash
uv run --locked pytest
uv run --locked --extra training pytest tests/training
```

Without the extra, tests requiring PyTorch, PEFT, TRL or datasets are skipped. With it,
a locally constructed tiny Gemma 3 checkpoint verifies template boundaries, masking,
padding, end-of-turn supervision, rejection of oversized examples, frozen vision and
base weights, optimizer parameter groups, saving, resuming and adapter inference on CPU.
No test downloads a model or dataset.

## GH200 validation checklist

Not executed; no GH200 access was available.

01. `uname -m` reports `aarch64`; `nvidia-smi` shows four GH200 GPUs and a driver with
    CUDA 13 support.
02. `uv sync --locked --extra training`, then confirm `torch.cuda.is_available()`,
    `torch.version.cuda` and `torch.cuda.is_bf16_supported(including_emulation=False)`.
03. Confirm Lapa access and pin `revision` in `config/lora.toml`.
04. `python scripts/inspect_lora.py --config config/lora.toml` and check the decoder
    prefix, 7 adapted projections per decoder layer and the trainable percentage.
05. On one GPU, run `train_lora.py --max-steps 2` on a few prepared examples with
    `--output-dir` in scratch storage, watching `nvidia-smi` for memory. This loads the
    model, attaches adapters, verifies frozen parameters, runs forward, backward and
    optimizer steps and saves the adapter.
06. `python scripts/smoke_test_lapa.py --run-model --adapter-path RUN/adapter` and a
    short Ukrainian section through `section_summary_messages` and `create_summarizer()`.
07. Profile 8192, 16384 and 32768 token examples with and without gradient
    checkpointing before choosing `max_seq_length` and batch settings.
08. Only after single-GPU success, repeat a short run with the `torchrun` command above.

## Limitations

- Lapa loading, Gemma 3 SDPA training numerics, BF16 behavior, memory use, throughput
  and DDP have been verified only through code inspection and CPU tests on a tiny model.
- The prompt template and hyperparameters are starting points, not tuned values.
- Streaming datasets get lazy validation and no recorded statistics.
- Truncation, chunking and example splitting are intentionally unsupported.
- QLoRA, FSDP, DeepSpeed, packing, adapter merging and evaluation metrics are not
  implemented.
