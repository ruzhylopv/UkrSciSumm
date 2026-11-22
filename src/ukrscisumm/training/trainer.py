import importlib
import logging
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from ukrscisumm.llm import ModelConfig
from ukrscisumm.llm.huggingface import (
    checkpoint_revision,
    load_checkpoint_metadata,
    load_pretrained_model,
)
from ukrscisumm.summarization.prompts import section_summary_template
from ukrscisumm.training.artifacts import (
    ADAPTER_DIRECTORY,
    METRICS_FILE,
    RUN_FILE,
    collect_code_revision,
    collect_hardware,
    collect_library_versions,
    list_checkpoints,
    utc_timestamp,
    write_json,
)
from ukrscisumm.training.config import TrainingConfig
from ukrscisumm.training.data import (
    SplitSummary,
    check_split_separation,
    is_map_style,
    prepare_split,
    validate_prepared_split,
)
from ukrscisumm.training.lora import AdapterReport, attach_lora

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Artifact paths and final metrics of a completed LoRA training run.

    Attributes:
        output_dir: Run directory containing resumable checkpoints and metadata.
        adapter_dir: Final PEFT adapter for inference through ModelConfig.adapter_path.
        run_path: Machine-readable reproducibility record.
        metrics_path: Final metrics and the trainer log history.
        global_step: Completed optimizer steps.
        metrics: Final training and validation metrics.
    """

    output_dir: Path
    adapter_dir: Path
    run_path: Path
    metrics_path: Path
    global_step: int
    metrics: dict[str, float]


def load_training_model(config: ModelConfig) -> tuple[Any, Any, str | None]:
    """Load trainable base weights on CPU together with the native processor.

    The trainer later moves one full replica to the device assigned by the launcher.
    No device_map sharding is used, so data-parallel processes never split the model.

    Args:
        config: Base checkpoint, revision, precision, and attention settings.

    Returns:
        The base model, its tokenizer or processor, and the resolved revision.
    """
    checkpoint, processor = load_checkpoint_metadata(config)
    model = load_pretrained_model(config, checkpoint, device_map=None)
    return model, processor, checkpoint_revision(checkpoint, config)


def build_sft_config(config: TrainingConfig, has_eval_dataset: bool) -> Any:
    """Map training options to a TRL configuration for completion-only training.

    TRL truncation, packing, and padding-free batching are disabled. Oversized examples
    are rejected after tokenization instead of being truncated or dropped.

    Args:
        config: Validated training configuration.
        has_eval_dataset: Whether a validation split is supplied.

    Returns:
        A trl.SFTConfig instance.
    """
    trl = importlib.import_module("trl")
    options = config.training
    arguments: dict[str, Any] = {
        "output_dir": options.output_dir,
        "learning_rate": options.learning_rate,
        "weight_decay": options.weight_decay,
        "per_device_train_batch_size": options.per_device_train_batch_size,
        "per_device_eval_batch_size": options.per_device_eval_batch_size,
        "gradient_accumulation_steps": options.gradient_accumulation_steps,
        "warmup_steps": options.warmup_steps,
        "lr_scheduler_type": options.lr_scheduler_type,
        "max_grad_norm": options.max_grad_norm,
        "optim": options.optim,
        "seed": options.seed,
        "data_seed": options.seed,
        "bf16": options.bf16,
        "fp16": False,
        "activation_checkpointing": options.gradient_checkpointing,
        "logging_steps": options.logging_steps,
        "logging_first_step": True,
        "eval_strategy": "steps" if has_eval_dataset and options.eval_steps else "no",
        "save_strategy": "steps" if options.save_steps else "no",
        "save_total_limit": options.save_total_limit,
        "report_to": "none",
        "max_length": None,
        "completion_only_loss": True,
        "assistant_only_loss": False,
        "packing": False,
        "padding_free": False,
    }
    if options.max_steps is not None:
        arguments["max_steps"] = options.max_steps
    else:
        arguments["num_train_epochs"] = options.num_train_epochs
    if options.gradient_checkpointing:
        arguments["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    if has_eval_dataset and options.eval_steps:
        arguments["eval_steps"] = options.eval_steps
    if options.save_steps:
        arguments["save_steps"] = options.save_steps
    return trl.SFTConfig(**arguments)


def _validate_inputs(
    config: TrainingConfig, train_dataset: Any, eval_dataset: Any | None
) -> None:
    adapter_dir = Path(config.training.output_dir) / ADAPTER_DIRECTORY
    if adapter_dir.exists():
        raise FileExistsError(
            f"{adapter_dir} already contains a final adapter; choose a new output_dir"
        )
    if not is_map_style(train_dataset) and config.training.max_steps is None:
        raise ValueError("Streaming training datasets require max_steps")
    if eval_dataset is not None:
        check_split_separation(train_dataset, eval_dataset)


def _build_metadata(
    config: TrainingConfig,
    sft_trainer: Any,
    adapter: AdapterReport,
    base_model: dict[str, object],
    data: dict[str, object],
) -> dict[str, object]:
    options = config.training
    arguments = sft_trainer.args
    output_dir = Path(options.output_dir)
    return {
        "status": "configured",
        "created_at": utc_timestamp(),
        "configuration": config.to_dict(),
        "base_model": base_model,
        "adapter": {"peft_type": "LORA", "task_type": "CAUSAL_LM", **adapter.to_dict()},
        "objective": "completion-only causal language modeling",
        "prompt": {
            "version": options.prompt_version,
            "sha256": sha256(
                section_summary_template(options.prompt_version).encode()
            ).hexdigest(),
        },
        "data": data,
        "batch": {
            "parallel_mode": arguments.parallel_mode.value,
            "world_size": arguments.world_size,
            "per_device_train_batch_size": options.per_device_train_batch_size,
            "gradient_accumulation_steps": options.gradient_accumulation_steps,
            "effective_batch_size": options.per_device_train_batch_size
            * options.gradient_accumulation_steps
            * arguments.world_size,
        },
        "optimizer": options.optim,
        "scheduler": options.lr_scheduler_type,
        "precision": {
            "weights_dtype": base_model["dtype"],
            "bf16_autocast": options.bf16,
        },
        "seed": options.seed,
        "environment": {
            "libraries": collect_library_versions(),
            "hardware": collect_hardware(),
            "code": collect_code_revision(),
        },
        "artifacts": {
            "output_dir": str(output_dir),
            "adapter_dir": str(output_dir / ADAPTER_DIRECTORY),
            "checkpoints": [],
        },
    }


class LoraTrainer:
    """A configured LoRA training run backed by a TRL SFTTrainer.

    Attributes:
        sft_trainer: Underlying TRL trainer, available for callbacks and inspection.
        adapter: Verified adapter diagnostics.
        metadata: JSON-ready reproducibility record written to run.json.

    Args:
        sft_trainer: Trainer with prepared and validated datasets.
        config: Configuration used to build the trainer.
        adapter: Verified adapter diagnostics.
        metadata: Reproducibility record collected before training.
    """

    def __init__(
        self,
        sft_trainer: Any,
        config: TrainingConfig,
        adapter: AdapterReport,
        metadata: dict[str, object],
    ) -> None:
        self.sft_trainer = sft_trainer
        self.adapter = adapter
        self.metadata = metadata
        self._config = config

    @property
    def output_dir(self) -> Path:
        """Run directory for checkpoints, the final adapter, and metadata."""
        return Path(self._config.training.output_dir)

    def _evaluate_final(self, global_step: int) -> dict[str, float]:
        if self.sft_trainer.eval_dataset is None:
            return {}
        logged = [
            record
            for record in self.sft_trainer.state.log_history
            if "eval_loss" in record and record.get("step") == global_step
        ]
        if not logged:
            return self.sft_trainer.evaluate()
        return {
            name: value
            for name, value in logged[-1].items()
            if name.startswith("eval_")
        }

    def train(
        self, resume_from_checkpoint: str | Path | bool | None = None
    ) -> TrainingResult:
        """Run training, then save the final adapter, metrics, and run metadata.

        Resuming requires a trainer checkpoint with optimizer, scheduler, and RNG state.
        An exported adapter alone cannot resume training. Without resume_from_checkpoint,
        an output directory that already contains checkpoints is rejected. A run that
        raises before the adapter is saved is recorded as failed in run.json.

        Args:
            resume_from_checkpoint: Checkpoint path, True for the latest checkpoint in
                output_dir, or None to start a new run.

        Returns:
            Paths of the saved adapter and metadata with final metrics.
        """
        output_dir = self.output_dir
        if list_checkpoints(output_dir) and not resume_from_checkpoint:
            raise FileExistsError(
                f"{output_dir} already contains checkpoints; pass resume_from_checkpoint "
                "to continue that run or choose a new output_dir"
            )
        resume = (
            str(resume_from_checkpoint)
            if isinstance(resume_from_checkpoint, Path)
            else resume_from_checkpoint
        )
        run_path, metrics_path = output_dir / RUN_FILE, output_dir / METRICS_FILE
        adapter_dir = output_dir / ADAPTER_DIRECTORY
        is_main_process = self.sft_trainer.is_world_process_zero()
        metadata = {
            **self.metadata,
            "status": "running",
            "started_at": utc_timestamp(),
            "resume_from_checkpoint": resume,
        }
        if is_main_process:
            write_json(run_path, metadata)
        logger.info("Training LoRA adapter in %s", output_dir)
        is_saved = False
        try:
            output = self.sft_trainer.train(resume_from_checkpoint=resume)
            metrics = {**output.metrics, **self._evaluate_final(output.global_step)}
            model = self.sft_trainer.accelerator.unwrap_model(self.sft_trainer.model)
            model.save_pretrained(adapter_dir, is_main_process=is_main_process)
            is_saved = True
        finally:
            if is_main_process and not is_saved:
                write_json(
                    run_path,
                    {**metadata, "status": "failed", "failed_at": utc_timestamp()},
                )
        if is_main_process:
            write_json(
                metrics_path,
                {"metrics": metrics, "log_history": self.sft_trainer.state.log_history},
            )
            write_json(
                run_path,
                {
                    **metadata,
                    "status": "completed",
                    "completed_at": utc_timestamp(),
                    "global_step": output.global_step,
                    "metrics": metrics,
                    "artifacts": {
                        "output_dir": str(output_dir),
                        "adapter_dir": str(adapter_dir),
                        "checkpoints": list_checkpoints(output_dir),
                    },
                },
            )
        self.sft_trainer.accelerator.wait_for_everyone()
        logger.info("Saved LoRA adapter to %s", adapter_dir)
        return TrainingResult(
            output_dir=output_dir,
            adapter_dir=adapter_dir,
            run_path=run_path,
            metrics_path=metrics_path,
            global_step=output.global_step,
            metrics=metrics,
        )


def create_lora_trainer(
    config: TrainingConfig,
    train_dataset: Any,
    eval_dataset: Any | None = None,
    dataset_version: str | None = None,
) -> LoraTrainer:
    """Validate data, load the base model, attach LoRA, and configure TRL training.

    Canonical records are validated and formatted before model weights are loaded. TRL
    then tokenizes each conversational prompt-completion pair once with the native chat
    template and masks prompt tokens. Every tokenized example must fit max_seq_length and
    keep at least one supervised token; nothing is truncated or dropped. A single process
    that sees several GPUs is rejected instead of silently using DataParallel. No training
    step runs until train() is called.

    Args:
        config: Validated model, LoRA, and training settings.
        train_dataset: Training split as a datasets.Dataset or IterableDataset.
        eval_dataset: Optional separate validation split in the same schema.
        dataset_version: Optional dataset release identifier recorded in run metadata.

    Returns:
        A configured trainer ready for an explicit train() call.
    """
    _validate_inputs(config, train_dataset, eval_dataset)
    options = config.training
    formatted_train = prepare_split(train_dataset, options.prompt_version)
    formatted_eval = (
        prepare_split(eval_dataset, options.prompt_version)
        if eval_dataset is not None
        else None
    )
    sft_config = build_sft_config(config, eval_dataset is not None)
    if sft_config.n_gpu > 1:
        raise RuntimeError(
            f"This process sees {sft_config.n_gpu} GPUs and would use DataParallel. "
            "Select one GPU with CUDA_VISIBLE_DEVICES or start one process per GPU "
            "with torchrun."
        )
    model, processor, revision = load_training_model(config.model)
    base_model: dict[str, object] = {
        "model_id": config.model.model_id,
        "requested_revision": config.model.revision,
        "resolved_revision": revision,
        "dtype": str(model.dtype),
        "attn_implementation": config.model.attn_implementation,
    }
    importlib.import_module("transformers").set_seed(options.seed)
    model, adapter = attach_lora(model, config.lora, revision)
    sft_trainer = importlib.import_module("trl").SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted_train,
        eval_dataset=formatted_eval,
        processing_class=processor,
    )
    splits: dict[str, SplitSummary] = {}
    sft_trainer.train_dataset, splits["train"] = validate_prepared_split(
        train_dataset, sft_trainer.train_dataset, options.max_seq_length, "train"
    )
    if eval_dataset is not None:
        sft_trainer.eval_dataset, splits["eval"] = validate_prepared_split(
            eval_dataset, sft_trainer.eval_dataset, options.max_seq_length, "eval"
        )
    data: dict[str, object] = {
        "dataset_version": dataset_version,
        "splits": {name: asdict(summary) for name, summary in splits.items()},
    }
    metadata = _build_metadata(config, sft_trainer, adapter, base_model, data)
    return LoraTrainer(sft_trainer, config, adapter, metadata)
