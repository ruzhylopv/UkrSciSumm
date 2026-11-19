# LoRA training

Trains LoRA adapters for Lapa (Gemma 3) on prepared Ukrainian section and summary
pairs. Runs on a single GPU or on several GPUs with DDP (`torchrun`). The module only
trains; dataset preparation, evaluation and inference live elsewhere.

## Quick start

```bash
uv sync --locked --extra training
```

Prepare `train.jsonl` and `validation.jsonl`, one example per line:

```json
{"source": "Текст розділу дисертації ...", "summary": "Еталонний підсумок ...", "example_id": "dis-0042:ch2", "document_id": "dis-0042"}
```

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --extra training python scripts/train_lora.py \
  --config config/lora.toml --train-data train.jsonl --eval-data validation.jsonl
```

Multi-GPU (DDP, one process and one full model replica per GPU):

```bash
uv run --locked --extra training torchrun --standalone --nproc-per-node 4 \
  scripts/train_lora.py --config config/lora.toml \
  --train-data train.jsonl --eval-data validation.jsonl
```

Python API:

```python
from ukrscisumm.training import (
    TrainingExample,
    create_dataset,
    create_lora_trainer,
    load_training_config,
)

config = load_training_config("config/lora.toml")
train = create_dataset([TrainingExample(source=chapter_text, summary=reference)])
trainer = create_lora_trainer(config, train, eval_dataset=validation)
result = trainer.train()
print(result.adapter_dir, result.metrics["train_loss"])
```

Use the adapter for inference, including `create_summarizer()`:

```python
from ukrscisumm.llm import ModelConfig, create_llm

llm = create_llm(
    ModelConfig(
        "lapa-llm/lapa-v0.1.3-instruct",
        device="cuda",
        dtype="bfloat16",
        adapter_path="outputs/lapa-lora/adapter",
    )
)
llm.load()
```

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
  never truncated. Shorten or split them during dataset preparation.
- A shared `example_id` or identical `source` in train and validation is an error; a
  shared `document_id` is a warning. Splits are never created here.
- Extra columns are kept but never added to prompts.

## Configuration

[config/lora.toml](../../../config/lora.toml) has three tables. Values there are starting
points, not tuned hyperparameters.

- `[model]`: `model_id`, `revision`, `dtype`, `attn_implementation`, `local_files_only`.
- `[lora]`: `r`, `lora_alpha`, `lora_dropout`, `bias`, `target_modules`,
  `init_lora_weights`.
- `[training]`: `output_dir`, `prompt_version`, `max_seq_length`, `max_steps` or
  `num_train_epochs`, learning rate, batch and accumulation, scheduler, `bf16`,
  `gradient_checkpointing`, `seed` (2026), logging, evaluation and checkpoint steps.

The dataset path is not part of the configuration. `--output-dir` and `--max-steps`
override it from the CLI.

Effective batch size is `per_device_train_batch_size` × `gradient_accumulation_steps` ×
number of GPUs. Lower `gradient_accumulation_steps` when adding GPUs to keep it constant.

## How it works

- TRL `SFTTrainer` formats each example with the model's chat template and computes the
  loss only on the summary and its end-of-turn token. There is no custom training loop.
- PEFT attaches LoRA only to the language decoder projections (`q/k/v/o_proj`,
  `gate/up/down_proj`). The Gemma 3 vision tower and all base weights stay frozen, and
  training fails if anything else would be trained.
- The prompt template is versioned (`prompt_version`, stored in
  `summarization/prompt_templates`) and shared with inference.
- Model loading is shared with the inference backend in `ukrscisumm.llm.huggingface`.

| Module         | Responsibility                                |
| -------------- | --------------------------------------------- |
| `config.py`    | TOML loading and validation                   |
| `data.py`      | Dataset contract, prompt formatting, checks   |
| `lora.py`      | Target selection, adapter attachment          |
| `trainer.py`   | `create_lora_trainer()`, TRL setup, saving    |
| `artifacts.py` | Run metadata (versions, hardware, Git commit) |

## Outputs and resuming

```text
outputs/lapa-lora/
  adapter/        final LoRA weights for inference
  checkpoint-N/   resumable state (adapter, optimizer, scheduler)
  run.json        config, model revision, prompt and data hashes, batch, environment
  metrics.json    final metrics and training log
```

Resume an interrupted run with `--resume-from-checkpoint latest`. The final `adapter/`
alone cannot resume training. An existing output directory is never overwritten.

## Tests

```bash
uv run --locked pytest
uv run --locked --extra training pytest tests/training
```

Tests use a tiny Gemma 3 built locally and run on CPU without downloads.
`scripts/inspect_lora.py` shows which modules the adapter targets without loading
weights.

## Not yet verified

Training has run only on CPU with a tiny model. Before real experiments on GH200:

01. Check `nvidia-smi`, CUDA 13 driver support and BF16 with `torch.cuda`.
02. Run `scripts/inspect_lora.py` against Lapa and check the adapted modules.
03. Run `train_lora.py --max-steps 2` on one GPU and watch memory.
04. Load the adapter with `scripts/smoke_test_lapa.py --run-model --adapter-path ...`.
05. Profile 8K, 16K and 32K token examples, then try the multi-GPU command.

Not implemented: QLoRA, FSDP, DeepSpeed, sequence packing, adapter merging and
evaluation metrics.
