import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ukrscisumm.llm import (
    GenerationConfig,
    Message,
    ModelConfig,
    ModelLoadError,
)
from ukrscisumm.llm.huggingface import HuggingFaceBackend
from ukrscisumm.summarization.prompts import section_summary_messages
from ukrscisumm.training import (
    AdapterConfig,
    DatasetValidationError,
    SupervisedTrainer,
    TrainingConfig,
    TrainingExample,
    TrainingOptions,
    TrainingResult,
    check_sft_inputs,
    create_dataset,
    create_lora_trainer,
    create_sft_trainer,
)
from ukrscisumm.training.data import IGNORE_INDEX
from ukrscisumm.training.trainer import build_sft_config, reduce_training_memory

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")

PROMPT_VERSION = "example-uk-section-summary-v1"
SOURCES = (
    "У розділі запропоновано метод оцінювання ґрунтів.",
    "Методологію перевірено на трьох наборах даних, точність становить 94,2 %.",
    "Висновки підтверджують гіпотезу щодо стійкості моделі.",
)
SUMMARIES = (
    "Запропоновано метод оцінювання ґрунтів.",
    "Метод перевірено; точність 94,2 %.",
    "Гіпотезу підтверджено.",
)


def build_config(
    checkpoint: Path, output_dir: Path, method: str = "lora", **training: Any
) -> TrainingConfig:
    """Create a CPU training configuration for the tiny local checkpoint."""
    values: dict[str, Any] = {
        "method": method,
        "output_dir": str(output_dir),
        "prompt_version": PROMPT_VERSION,
        "max_seq_length": 512,
        "max_steps": 2,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "learning_rate": 0.01,
        "bf16": False,
        "optim": "adamw_torch",
        "logging_steps": 1,
        **training,
    }
    return TrainingConfig(
        ModelConfig(
            str(checkpoint),
            dtype="float32",
            attn_implementation="sdpa",
            local_files_only=True,
        ),
        TrainingOptions(**values),
        AdapterConfig(r=4, lora_alpha=8) if method == "lora" else AdapterConfig(),
    )


def build_examples(prefix: str, count: int = 3, sources: tuple[str, ...] = SOURCES) -> Any:
    """Build a small canonical dataset with document identifiers."""
    return create_dataset(
        TrainingExample(
            source=sources[index % len(sources)],
            summary=SUMMARIES[index % 3],
            example_id=f"{prefix}-{index}",
            document_id=f"{prefix}-doc-{index}",
        )
        for index in range(count)
    )


@dataclass
class TrainedRun:
    """A completed tiny training run shared by artifact and inference tests."""

    checkpoint: Path
    trainer: SupervisedTrainer
    result: TrainingResult
    initial_base: dict[str, Any]


def train_tiny_run(checkpoint: Path, output_dir: Path, method: str, initial: Any) -> TrainedRun:
    """Train a tiny model for two optimizer steps with per-step validation."""
    trainer = create_sft_trainer(
        build_config(checkpoint, output_dir, method, eval_steps=1),
        build_examples("train"),
        build_examples("eval", 1, ("Окремий розділ для валідації.",)),
        dataset_version="synthetic-fixture",
    )
    snapshot = initial(trainer.sft_trainer.model)
    return TrainedRun(checkpoint, trainer, trainer.train(), snapshot)


@pytest.fixture(scope="module")
def trained_run(
    gemma3_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory, cpu_module: None
) -> TrainedRun:
    """Train a tiny adapter once on CPU and keep the run for inspection."""
    return train_tiny_run(
        gemma3_checkpoint,
        tmp_path_factory.mktemp("run") / "lora",
        "lora",
        lambda model: {
            name: parameter.detach().clone()
            for name, parameter in model.get_base_model().named_parameters()
            if not parameter.requires_grad
        },
    )


@pytest.fixture(scope="module")
def full_run(
    gemma3_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory, cpu_module: None
) -> TrainedRun:
    """Fully fine-tune the tiny model once on CPU and keep the run for inspection."""
    return train_tiny_run(
        gemma3_checkpoint,
        tmp_path_factory.mktemp("run") / "full",
        "full",
        lambda model: {
            name: parameter.detach().clone() for name, parameter in model.named_parameters()
        },
    )


def test_sft_configuration_disables_truncation_and_maps_options(
    gemma3_checkpoint: Path, tmp_path: Path, cpu_only: None
) -> None:
    """Map project options to TRL completion-only training without truncation."""
    config = build_config(gemma3_checkpoint, tmp_path, save_steps=5, eval_steps=3)
    arguments = build_sft_config(config, has_eval_dataset=True)
    assert arguments.max_length is None
    assert arguments.completion_only_loss is True
    assert arguments.packing is False
    assert arguments.activation_checkpointing is True
    assert arguments.activation_checkpointing_kwargs == {"use_reentrant": False}
    assert (arguments.max_steps, arguments.gradient_accumulation_steps) == (2, 2)
    assert arguments.seed == arguments.data_seed == 2026
    assert (arguments.eval_steps, arguments.save_steps) == (3, 5)
    assert build_sft_config(config, has_eval_dataset=False).eval_strategy.value == "no"


@pytest.mark.parametrize(
    ("method", "should_offload", "device"),
    [("full", True, "cuda"), ("full", True, "cpu"), ("lora", False, "cuda")],
)
def test_memory_reduction_applies_only_where_configured(
    tmp_path: Path, method: str, should_offload: bool, device: str
) -> None:
    """Offload with blocking copies on accelerators and leave LoRA runs as they were."""
    accelerator = SimpleNamespace(device=SimpleNamespace(type=device), autocast_handler=None)
    trainer = SimpleNamespace(accelerator=accelerator, maybe_activation_offload_context=None)
    config = build_config(tmp_path, tmp_path, method, activation_offloading=should_offload)
    reduce_training_memory(trainer, config)
    has_context = trainer.maybe_activation_offload_context is not None
    assert has_context == (should_offload and device == "cuda")
    if method == "full":
        assert accelerator.autocast_handler.cache_enabled is False
    else:
        assert accelerator.autocast_handler is None


def test_full_run_trains_without_the_autocast_cache(
    full_run: TrainedRun, trained_run: TrainedRun
) -> None:
    """Keep the setting through training, where Accelerate reads it."""
    assert full_run.trainer.sft_trainer.accelerator.autocast_handler.cache_enabled is False
    assert trained_run.trainer.sft_trainer.accelerator.autocast_handler is None


def test_invalid_runs_are_rejected_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject implicit DataParallel and epoch budgets for streaming data early."""
    from ukrscisumm.training import trainer as module

    def reject_loading(*arguments: object) -> None:
        raise AssertionError("model must not load")

    monkeypatch.setattr(module, "load_training_model", reject_loading)
    stream = build_examples("train").to_iterable_dataset()
    config = build_config(tmp_path, tmp_path / "run", max_steps=None, num_train_epochs=1.0)
    with pytest.raises(ValueError, match="max_steps"):
        create_lora_trainer(config, stream)
    monkeypatch.setattr(module, "build_sft_config", lambda *args: SimpleNamespace(n_gpu=4))
    with pytest.raises(RuntimeError, match="torchrun"):
        create_lora_trainer(build_config(tmp_path, tmp_path / "run"), build_examples("t"))
    with pytest.raises(ValueError, match="create_sft_trainer"):
        create_lora_trainer(build_config(tmp_path, tmp_path / "run", "full"), build_examples("t"))


def test_preflight_applies_trainer_checks_without_loading_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report split sizes and the resume target, and fail like train() on reused outputs."""
    from ukrscisumm.training import trainer as module

    def reject_loading(*arguments: object) -> None:
        raise AssertionError("model must not load")

    monkeypatch.setattr(module, "load_training_model", reject_loading)
    output_dir = tmp_path / "run"
    config = build_config(tmp_path, output_dir)
    eval_split = build_examples("eval", 1, ("Окремий розділ для валідації.",))
    assert check_sft_inputs(config, build_examples("train"), eval_split) == {
        "method": "lora",
        "output_dir": str(output_dir),
        "resume_from_checkpoint": None,
        "rows": {"train": 3, "eval": 1},
    }
    with pytest.raises(ValueError, match="split"):
        check_sft_inputs(config, build_examples("train"), build_examples("train", 1))
    (output_dir / "checkpoint-1").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="resume_from_checkpoint"):
        check_sft_inputs(config, build_examples("train"))
    with pytest.raises(FileNotFoundError, match="no complete checkpoint"):
        check_sft_inputs(config, build_examples("train"), resume_from_checkpoint=True)


def test_prompt_is_masked_and_completion_with_end_of_turn_is_supervised(
    trained_run: TrainedRun,
) -> None:
    """Match inference prompt tokens, supervise only the summary turn, ignore padding."""
    processor = transformers.AutoProcessor.from_pretrained(
        trained_run.checkpoint, local_files_only=True
    )
    backend = HuggingFaceBackend(ModelConfig(str(trained_run.checkpoint), local_files_only=True))
    backend.prepare_tokenizer()
    prepared = trained_run.trainer.sft_trainer.train_dataset
    for index, row in enumerate(prepared):
        messages = section_summary_messages(SOURCES[index], PROMPT_VERSION)
        prompt_tokens = backend.measure_prompt(messages).input_tokens
        inference_prompt = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": messages[0].content}],
                }
            ],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )["input_ids"][0]
        input_ids, labels = row["input_ids"], row["labels"]
        assert input_ids[:prompt_tokens] == list(inference_prompt)
        assert labels[:prompt_tokens] == [IGNORE_INDEX] * prompt_tokens
        assert labels[prompt_tokens:] == input_ids[prompt_tokens:]
        assert processor.decode(input_ids[prompt_tokens:]) == (f"{SUMMARIES[index]}<end_of_turn>\n")
        assert input_ids.count(processor.tokenizer.bos_token_id) == 1
    short, long = sorted((prepared[0], prepared[1]), key=lambda row: len(row["input_ids"]))
    batch = trained_run.trainer.sft_trainer.data_collator([short, long])
    padding = len(long["input_ids"]) - len(short["input_ids"])
    assert padding > 0
    assert batch["labels"][0, -padding:].tolist() == [IGNORE_INDEX] * padding
    assert batch["attention_mask"][0, -padding:].tolist() == [0] * padding


def test_oversized_examples_are_rejected_instead_of_truncated(
    gemma3_checkpoint: Path, tmp_path: Path, cpu_only: None
) -> None:
    """Report oversized map-style examples eagerly and streamed ones during training."""
    config = build_config(gemma3_checkpoint, tmp_path / "run", max_seq_length=40)
    with pytest.raises(DatasetValidationError) as caught:
        create_lora_trainer(config, build_examples("train"))
    issues = caught.value.issues
    assert [issue.example for issue in issues] == ["train-0", "train-1", "train-2"]
    assert all(issue.input_tokens + issue.target_tokens > 40 for issue in issues)
    assert "train-0: input_tokens=" in str(caught.value)
    trainer = create_lora_trainer(config, build_examples("train").to_iterable_dataset())
    with pytest.raises(DatasetValidationError, match="train-0"):
        trainer.train()
    run = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "failed"
    assert not (tmp_path / "run" / "adapter").exists()


def test_optimizer_updates_only_adapter_weights(trained_run: TrainedRun) -> None:
    """Optimize LoRA parameters while frozen base and vision weights stay unchanged."""
    sft_trainer = trained_run.trainer.sft_trainer
    model = sft_trainer.model
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    optimized = {
        id(parameter)
        for group in sft_trainer.optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized == trainable
    base = model.get_base_model()
    current = dict(base.named_parameters())
    assert all(
        torch.equal(current[name], value) for name, value in trained_run.initial_base.items()
    )
    assert any("vision_tower" in name for name in trained_run.initial_base)
    lora_b = [p for name, p in base.named_parameters() if "lora_B" in name]
    assert any(parameter.abs().sum() > 0 for parameter in lora_b)


def test_run_saves_adapter_and_reproducibility_metadata(
    trained_run: TrainedRun, cpu_only: None
) -> None:
    """Save only adapter weights with run and metric records, and never overwrite them."""
    result = trained_run.result
    assert result.global_step == 2
    assert result.adapter_dir == result.artifact_dir == result.output_dir / "adapter"
    names = {path.name for path in result.artifact_dir.iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors"} <= names
    assert "model.safetensors" not in names
    run = json.loads(result.run_path.read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["seed"] == 2026
    assert run["prompt"]["version"] == PROMPT_VERSION
    assert run["base_model"]["model_id"] == str(trained_run.checkpoint)
    assert run["method"] == "lora"
    assert run["parameters"]["adapted_module_count"] == 14
    assert run["artifacts"]["artifact_type"] == "peft_adapter"
    assert run["batch"]["effective_batch_size"] == 4
    assert run["data"]["dataset_version"] == "synthetic-fixture"
    assert run["data"]["splits"]["train"]["rows"] == 3
    assert run["environment"]["libraries"]["trl"] is not None
    assert "Методологію" not in result.run_path.read_text(encoding="utf-8")
    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert {"train_loss", "eval_loss"} <= metrics["metrics"].keys()
    evaluations = [record for record in metrics["log_history"] if "eval_loss" in record]
    assert [record["step"] for record in evaluations] == [1, 2]
    config = build_config(trained_run.checkpoint, result.output_dir)
    with pytest.raises(FileExistsError, match="adapter"):
        create_lora_trainer(config, build_examples("train"))


def test_saved_adapter_runs_through_existing_inference_backend(
    trained_run: TrainedRun, tmp_path: Path
) -> None:
    """Load the adapter through ModelConfig.adapter_path and reject a foreign base."""
    adapter_dir = str(trained_run.result.adapter_dir)
    settings = ModelConfig(
        str(trained_run.checkpoint),
        device="cpu",
        dtype="float32",
        local_files_only=True,
        adapter_path=adapter_dir,
    )
    backend = HuggingFaceBackend(settings)
    assert backend.load().adapter_path == adapter_dir
    result = backend.generate(
        [Message("user", "Зроби стислий виклад.")], GenerationConfig(max_new_tokens=4)
    )
    assert result.output_tokens is not None and 0 < result.output_tokens <= 4
    foreign = tmp_path / "adapter_config.json"
    adapter_config = json.loads(Path(adapter_dir, "adapter_config.json").read_text())
    foreign.write_text(json.dumps({**adapter_config, "base_model_name_or_path": "org/x"}))
    with pytest.raises(ModelLoadError, match="org/x"):
        HuggingFaceBackend(replace(settings, adapter_path=str(tmp_path))).load()


@pytest.mark.parametrize("method", ["lora", "full"])
def test_resume_requires_trainer_checkpoint_state(
    gemma3_checkpoint: Path, tmp_path: Path, cpu_only: None, method: str
) -> None:
    """Resume model, optimizer, and scheduler state from trainer checkpoints on request."""
    output_dir = tmp_path / "run"
    config = build_config(gemma3_checkpoint, output_dir, method, save_steps=1, max_steps=2)
    create_sft_trainer(config, build_examples("train")).sft_trainer.train()
    checkpoint = output_dir / "checkpoint-2"
    assert {"optimizer.pt", "scheduler.pt", "trainer_state.json"} <= {
        path.name for path in checkpoint.iterdir()
    }
    resumed = create_sft_trainer(
        replace(config, training=replace(config.training, max_steps=3)),
        build_examples("train"),
    )
    with pytest.raises(FileExistsError, match="resume_from_checkpoint"):
        resumed.train()
    result = resumed.train(resume_from_checkpoint=True)
    assert result.global_step == 3
    assert result.checkpoint_dirs[-1] == output_dir / "checkpoint-3"


def test_full_fine_tuning_updates_language_weights_and_freezes_vision(
    full_run: TrainedRun,
) -> None:
    """Optimize every language weight once, keep tied weights shared, and freeze vision."""
    sft_trainer = full_run.trainer.sft_trainer
    model = sft_trainer.model
    assert not hasattr(model, "peft_config")
    optimized = [
        parameter for group in sft_trainer.optimizer.param_groups for parameter in group["params"]
    ]
    assert len(optimized) == len({id(parameter) for parameter in optimized})
    assert {id(p) for p in optimized} == {id(p) for p in model.parameters() if p.requires_grad}
    language = model.model.language_model
    assert model.lm_head.weight is language.embed_tokens.weight
    current = dict(model.named_parameters())
    changed = {
        name
        for name, initial in full_run.initial_base.items()
        if not torch.equal(current[name], initial)
    }
    assert {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.1.mlp.down_proj.weight",
        "model.language_model.norm.weight",
    } <= changed
    assert not any(name.startswith("model.vision_tower") for name in changed)
    assert not any(name.startswith("model.multi_modal_projector") for name in changed)
    metrics = full_run.result.metrics
    assert math.isfinite(metrics["train_loss"]) and math.isfinite(metrics["eval_loss"])


def test_full_run_exports_a_loadable_model_with_metadata(
    full_run: TrainedRun, cpu_only: None
) -> None:
    """Save a complete model and processor, reload it, and run it through inference."""
    result = full_run.result
    assert (result.method, result.adapter_dir) == ("full", None)
    assert result.artifact_dir == result.output_dir / "model"
    names = {path.name for path in result.artifact_dir.iterdir()}
    assert {"config.json", "generation_config.json", "tokenizer.json"} <= names
    assert "model.safetensors" in names or "model.safetensors.index.json" in names
    assert "adapter_config.json" not in names
    reloaded = transformers.Gemma3ForConditionalGeneration.from_pretrained(result.artifact_dir)
    assert reloaded.config.architectures == ["Gemma3ForConditionalGeneration"]
    trained = full_run.trainer.sft_trainer.model.state_dict()
    assert all(torch.equal(tensor, trained[name]) for name, tensor in reloaded.state_dict().items())
    backend = HuggingFaceBackend(
        ModelConfig(
            str(result.artifact_dir),
            device="cpu",
            dtype="float32",
            local_files_only=True,
        )
    )
    assert backend.load().adapter_path is None
    generated = backend.generate(
        [Message("user", "Зроби стислий виклад.")], GenerationConfig(max_new_tokens=4)
    )
    assert generated.output_tokens is not None and 0 < generated.output_tokens <= 4
    run = json.loads(result.run_path.read_text(encoding="utf-8"))
    assert (run["status"], run["method"]) == ("completed", "full")
    assert "lora" not in run["configuration"]
    assert run["parameters"]["trainable_non_language_parameters"] == 0
    assert run["parameters"]["frozen_modules"] == [
        "model.vision_tower",
        "model.multi_modal_projector",
    ]
    assert run["batch"]["effective_batch_size"] == 4
    assert run["distributed"]["fsdp"] is None
    assert run["artifacts"]["artifact_type"] == "full_model"
    assert run["artifacts"]["artifact_bytes"] > 0
    assert run["compute"]["train_runtime_seconds"] > 0
    with pytest.raises(FileExistsError, match="model"):
        create_sft_trainer(
            build_config(full_run.checkpoint, result.output_dir, "full"),
            build_examples("train"),
        )


def test_both_methods_share_data_prompt_and_supervision(
    trained_run: TrainedRun, full_run: TrainedRun
) -> None:
    """Tokenize the same examples into identical inputs and labels for both methods."""
    lora_rows = trained_run.trainer.sft_trainer.train_dataset
    full_rows = full_run.trainer.sft_trainer.train_dataset
    for lora_row, full_row in zip(lora_rows, full_rows, strict=True):
        assert lora_row["input_ids"] == full_row["input_ids"]
        assert lora_row["labels"] == full_row["labels"]
    lora_run, full_run_record = (
        json.loads(run.result.run_path.read_text(encoding="utf-8"))
        for run in (trained_run, full_run)
    )
    for key in ("prompt", "objective", "data"):
        assert lora_run[key] == full_run_record[key]
