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
    ARTIFACT_DIRECTORIES,
    METRICS_FILE,
    RUN_FILE,
    collect_code_revision,
    collect_hardware,
    collect_library_versions,
    collect_scheduler_environment,
    find_latest_complete_checkpoint,
    find_missing_resume_state,
    list_checkpoints,
    measure_directory_size,
    utc_timestamp,
    write_json,
)
from ukrscisumm.training.config import TrainingConfig, TrainingMethod
from ukrscisumm.training.data import (
    SplitSummary,
    check_split_separation,
    is_map_style,
    prepare_split,
    validate_prepared_split,
)
from ukrscisumm.training.full import ParameterReport, prepare_full_model
from ukrscisumm.training.lora import AdapterReport, attach_lora

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Artifact paths and final metrics of a completed supervised fine-tuning run.

    Method lora produces a PEFT adapter for ModelConfig.adapter_path. Method full produces
    a complete Transformers model with its processor for ModelConfig.model_id.

    Attributes:
        method: Training method that produced the artifact.
        output_dir: Run directory containing resumable checkpoints and metadata.
        artifact_dir: Final adapter or complete model directory for inference.
        run_path: Machine-readable reproducibility record.
        metrics_path: Final metrics and the trainer log history.
        checkpoint_dirs: Resumable trainer checkpoints in step order.
        global_step: Completed optimizer steps.
        metrics: Final training and validation metrics.
    """

    method: TrainingMethod
    output_dir: Path
    artifact_dir: Path
    run_path: Path
    metrics_path: Path
    checkpoint_dirs: tuple[Path, ...]
    global_step: int
    metrics: dict[str, float]

    @property
    def adapter_dir(self) -> Path | None:
        """Final PEFT adapter directory, or None for full fine-tuning."""
        return self.artifact_dir if self.method == "lora" else None


def load_training_model(config: ModelConfig) -> tuple[Any, Any, str | None]:
    """Load base weights on CPU together with the native processor.

    No device_map is used. The trainer places one replica per process on a single GPU or
    with DDP, while Accelerate shards the model across processes under FSDP2. With FSDP2
    CPU RAM efficient loading, only local rank zero reads the weights.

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
    are rejected after tokenization instead of being truncated or dropped. The mapping is
    identical for both training methods.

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


def verify_distributed_strategy(sft_trainer: Any, method: TrainingMethod) -> None:
    """Fail unless the launcher selected a supported parallelism for the training method.

    LoRA runs in one process or with DDP. Full fine-tuning runs in one process or with
    FSDP2 across processes, because replicated DDP keeps complete weights, gradients, and
    optimizer states on every GPU. FSDP1 is rejected. Accelerate enables FSDP only on
    accelerators, so a multi-process CPU fallback of full fine-tuning is rejected too.

    Args:
        sft_trainer: Constructed TRL trainer with its Accelerate state.
        method: Configured training method.
    """
    plugin = getattr(sft_trainer.accelerator.state, "fsdp_plugin", None)
    world_size = sft_trainer.args.world_size
    if plugin is not None and method == "lora":
        raise RuntimeError(
            "LoRA training runs in one process or with DDP; launch it with torchrun "
            "instead of the FSDP configuration"
        )
    if plugin is not None and plugin.fsdp_version != 2:
        raise RuntimeError(
            f"Only FSDP2 is supported, but the launcher configured FSDP"
            f"{plugin.fsdp_version}; set fsdp_version: 2"
        )
    if method == "full" and world_size > 1 and plugin is None:
        raise RuntimeError(
            f"Full fine-tuning across {world_size} processes requires FSDP2 on GPUs; "
            "launch with accelerate launch --config_file config/accelerate_fsdp2.yaml"
        )


def reduce_training_memory(sft_trainer: Any, config: TrainingConfig) -> None:
    """Lower GPU memory of a constructed trainer without changing the computed gradients.

    Method full disables the autocast weight cache, which would otherwise hold a BF16 copy of
    every gathered layer until the forward pass ends. With activation_offloading, activations
    saved for backward wait in CPU memory. The copies are blocking and use pageable memory:
    the pinned allocator behind the offloading of TRL keeps its blocks for every sequence
    length and could exhaust the node, and its asynchronous copies are only safe when pinned.

    Args:
        sft_trainer: Constructed TRL trainer, before training starts.
        config: Validated training configuration.
    """
    accelerator = sft_trainer.accelerator
    if config.training.method == "full":
        accelerator.autocast_handler = importlib.import_module("accelerate.utils").AutocastKwargs(
            cache_enabled=False
        )
    if config.training.activation_offloading and accelerator.device.type != "cpu":
        graph = importlib.import_module("torch.autograd.graph")
        sft_trainer.maybe_activation_offload_context = graph.save_on_cpu(pin_memory=False)


def describe_distribution(sft_trainer: Any) -> dict[str, object]:
    """Describe the parallelism selected by the launcher for run metadata.

    Args:
        sft_trainer: Constructed TRL trainer with its Accelerate state.

    Returns:
        The Accelerate distributed type and, under FSDP, the sharding configuration.
    """
    plugin = getattr(sft_trainer.accelerator.state, "fsdp_plugin", None)
    fsdp = (
        None
        if plugin is None
        else {
            "version": plugin.fsdp_version,
            "reshard_after_forward": plugin.reshard_after_forward,
            "state_dict_type": str(plugin.state_dict_type),
            "cpu_ram_efficient_loading": plugin.cpu_ram_efficient_loading,
            "transformer_cls_names_to_wrap": plugin.transformer_cls_names_to_wrap,
            "activation_checkpointing": plugin.activation_checkpointing,
            "cpu_offload": str(plugin.cpu_offload),
            "mixed_precision_policy": str(plugin.mixed_precision_policy),
        }
    )
    return {
        "distributed_type": str(sft_trainer.accelerator.distributed_type.value),
        "fsdp": fsdp,
    }


def _validate_inputs(config: TrainingConfig, train_dataset: Any, eval_dataset: Any | None) -> None:
    method = config.training.method
    artifact_dir = Path(config.training.output_dir) / ARTIFACT_DIRECTORIES[method]
    if artifact_dir.exists():
        raise FileExistsError(
            f"{artifact_dir} already contains a final {method} artifact; " "choose a new output_dir"
        )
    if not is_map_style(train_dataset) and config.training.max_steps is None:
        raise ValueError("Streaming training datasets require max_steps")
    if eval_dataset is not None:
        check_split_separation(train_dataset, eval_dataset)


def resolve_resume_checkpoint(
    output_dir: Path, resume_from_checkpoint: str | Path | bool | None
) -> str | None:
    """Select the trainer checkpoint a run continues from, refusing incomplete state.

    A new run requires an output directory without checkpoints. True selects the newest
    complete checkpoint, skipping newer ones interrupted while saving, for example at the
    wall-time limit. An explicit checkpoint must be complete.

    Args:
        output_dir: Run directory.
        resume_from_checkpoint: Checkpoint path, True for the newest complete checkpoint in
            output_dir, or None or False to start a new run.

    Returns:
        The checkpoint path to resume from, or None for a new run.
    """
    checkpoints = list_checkpoints(output_dir)
    if not resume_from_checkpoint:
        if checkpoints:
            raise FileExistsError(
                f"{output_dir} already contains checkpoints; pass resume_from_checkpoint "
                "to continue that run or choose a new output_dir"
            )
        return None
    if resume_from_checkpoint is True:
        latest = find_latest_complete_checkpoint(output_dir)
        if latest is None:
            raise FileNotFoundError(f"{output_dir} contains no complete checkpoint to resume")
        skipped = checkpoints[checkpoints.index(latest) + 1 :]
        if skipped:
            logger.warning("Skipping incomplete checkpoints newer than %s: %s", latest, skipped)
        return latest
    missing = find_missing_resume_state(Path(resume_from_checkpoint))
    if missing:
        raise ValueError(f"Checkpoint {resume_from_checkpoint} is incomplete; missing {missing}")
    return str(resume_from_checkpoint)


def check_sft_inputs(
    config: TrainingConfig,
    train_dataset: Any,
    eval_dataset: Any | None = None,
    resume_from_checkpoint: str | Path | bool | None = None,
) -> dict[str, object]:
    """Validate a planned run with the trainer's own checks, without model or tokenizer.

    Apply the output directory, resume, record, prompt, and split separation checks of
    create_sft_trainer and train. Token lengths need TRL tokenization and are checked
    when the trainer is created, before the first training step.

    Args:
        config: Validated model, method, and training settings.
        train_dataset: Training split as a datasets.Dataset or IterableDataset.
        eval_dataset: Optional separate validation split in the same schema.
        resume_from_checkpoint: Resume selection passed to train().

    Returns:
        Method, output directory, selected checkpoint, and split row counts, or None counts
        for streaming splits.
    """
    _validate_inputs(config, train_dataset, eval_dataset)
    options = config.training
    resume = resolve_resume_checkpoint(Path(options.output_dir), resume_from_checkpoint)
    prepared = {
        name: prepare_split(split, options.prompt_version)
        for name, split in (("train", train_dataset), ("eval", eval_dataset))
        if split is not None
    }
    rows = {name: len(split) if is_map_style(split) else None for name, split in prepared.items()}
    return {
        "method": options.method,
        "output_dir": options.output_dir,
        "resume_from_checkpoint": resume,
        "rows": rows,
    }


def _describe_artifacts(output_dir: Path, method: TrainingMethod) -> dict[str, object]:
    return {
        "output_dir": str(output_dir),
        "artifact_type": "peft_adapter" if method == "lora" else "full_model",
        "artifact_dir": str(output_dir / ARTIFACT_DIRECTORIES[method]),
        "checkpoints": list_checkpoints(output_dir),
    }


def _build_metadata(
    config: TrainingConfig,
    sft_trainer: Any,
    parameters: AdapterReport | ParameterReport,
    base_model: dict[str, object],
    data: dict[str, object],
) -> dict[str, object]:
    options = config.training
    arguments = sft_trainer.args
    return {
        "status": "configured",
        "created_at": utc_timestamp(),
        "method": options.method,
        "configuration": config.to_dict(),
        "base_model": base_model,
        "parameters": parameters.to_dict(),
        "objective": {
            "loss": "completion-only causal language modeling",
            "supervised_tokens": "reference summary and its end-of-turn token",
            "ignored_tokens": "prompt and padding",
            "truncation": "disabled; examples above max_seq_length are rejected",
        },
        "prompt": {
            "version": options.prompt_version,
            "sha256": sha256(section_summary_template(options.prompt_version).encode()).hexdigest(),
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
        "distributed": describe_distribution(sft_trainer),
        "optimizer": options.optim,
        "scheduler": options.lr_scheduler_type,
        "precision": {
            "weights_dtype": base_model["dtype"],
            "bf16_autocast": options.bf16,
            "gradient_checkpointing": options.gradient_checkpointing,
            "activation_offloading": options.activation_offloading,
        },
        "seed": options.seed,
        "environment": {
            "libraries": collect_library_versions(),
            "hardware": collect_hardware(),
            "code": collect_code_revision(),
            "scheduler": collect_scheduler_environment(),
        },
        "artifacts": _describe_artifacts(Path(options.output_dir), options.method),
    }


class SupervisedTrainer:
    """A configured supervised fine-tuning run backed by a TRL SFTTrainer.

    LoRA and full fine-tuning share this lifecycle, the metadata, checkpointing, and the
    export through Trainer.save_model. They differ only in the prepared model given to TRL.

    Attributes:
        sft_trainer: Underlying TRL trainer, available for callbacks and inspection.
        parameter_report: Verified adapter or full fine-tuning parameter diagnostics.
        metadata: JSON-ready reproducibility record written to run.json.

    Args:
        sft_trainer: Trainer with prepared and validated datasets.
        config: Configuration used to build the trainer.
        parameter_report: Verified adapter or full fine-tuning parameter diagnostics.
        metadata: Reproducibility record collected before training.
    """

    def __init__(
        self,
        sft_trainer: Any,
        config: TrainingConfig,
        parameter_report: AdapterReport | ParameterReport,
        metadata: dict[str, object],
    ) -> None:
        self.sft_trainer = sft_trainer
        self.parameter_report = parameter_report
        self.metadata = metadata
        self._config = config

    @property
    def method(self) -> TrainingMethod:
        """Configured training method."""
        return self._config.training.method

    @property
    def output_dir(self) -> Path:
        """Run directory for checkpoints, the final artifact, and metadata."""
        return Path(self._config.training.output_dir)

    @property
    def is_main_process(self) -> bool:
        """Whether this process writes metadata and logs run progress."""
        return self.sft_trainer.is_world_process_zero()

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
        return {name: value for name, value in logged[-1].items() if name.startswith("eval_")}

    def _export(self, artifact_dir: Path) -> None:
        if self.sft_trainer.is_fsdp_enabled:
            plugin = self.sft_trainer.accelerator.state.fsdp_plugin
            plugin.set_state_dict_type("FULL_STATE_DICT")
        self.sft_trainer.save_model(str(artifact_dir))

    def _measure_compute(self, runtime: float) -> dict[str, object]:
        accelerator = self.sft_trainer.accelerator
        if accelerator.device.type != "cuda":
            return {
                "train_runtime_seconds": runtime,
                "gpu_hours": None,
                "peak_memory_allocated_bytes": None,
            }
        torch = importlib.import_module("torch")
        peak = torch.tensor([torch.cuda.max_memory_allocated()], device=accelerator.device)
        return {
            "train_runtime_seconds": runtime,
            "gpu_hours": runtime * self.sft_trainer.args.world_size / 3600,
            "peak_memory_allocated_bytes": accelerator.gather(peak).tolist(),
        }

    def train(self, resume_from_checkpoint: str | Path | bool | None = None) -> TrainingResult:
        """Run training, then save the final artifact, metrics, and run metadata.

        Resuming requires a complete trainer checkpoint with model, optimizer, scheduler,
        and RNG state, selected by resolve_resume_checkpoint. A final adapter or model export
        alone cannot resume training. Without resume_from_checkpoint, an output directory
        that already contains checkpoints is rejected. Under FSDP2 the final model is
        gathered into a full state dict before it is written by the main process. A run that
        raises before the artifact is saved is recorded as failed in run.json.

        Args:
            resume_from_checkpoint: Checkpoint path, True for the newest complete checkpoint
                in output_dir, or None to start a new run.

        Returns:
            Paths of the saved artifact and metadata with final metrics.
        """
        output_dir = self.output_dir
        resume = resolve_resume_checkpoint(output_dir, resume_from_checkpoint)
        run_path, metrics_path = output_dir / RUN_FILE, output_dir / METRICS_FILE
        artifact_dir = output_dir / ARTIFACT_DIRECTORIES[self.method]
        is_main_process = self.is_main_process
        metadata = {
            **self.metadata,
            "status": "running",
            "started_at": utc_timestamp(),
            "resume_from_checkpoint": resume,
        }
        if is_main_process:
            write_json(run_path, metadata)
        logger.info("Training with method %s in %s", self.method, output_dir)
        is_saved = False
        try:
            output = self.sft_trainer.train(resume_from_checkpoint=resume)
            metrics = {**output.metrics, **self._evaluate_final(output.global_step)}
            self._export(artifact_dir)
            is_saved = True
        finally:
            if is_main_process and not is_saved:
                write_json(
                    run_path,
                    {**metadata, "status": "failed", "failed_at": utc_timestamp()},
                )
        compute = self._measure_compute(output.metrics["train_runtime"])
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
                    "compute": compute,
                    "artifacts": {
                        **_describe_artifacts(output_dir, self.method),
                        "artifact_bytes": measure_directory_size(artifact_dir),
                    },
                },
            )
        self.sft_trainer.accelerator.wait_for_everyone()
        logger.info("Saved %s artifact to %s", self.method, artifact_dir)
        return TrainingResult(
            method=self.method,
            output_dir=output_dir,
            artifact_dir=artifact_dir,
            run_path=run_path,
            metrics_path=metrics_path,
            checkpoint_dirs=tuple(Path(path) for path in list_checkpoints(output_dir)),
            global_step=output.global_step,
            metrics=metrics,
        )


def create_sft_trainer(
    config: TrainingConfig,
    train_dataset: Any,
    eval_dataset: Any | None = None,
    dataset_version: str | None = None,
) -> SupervisedTrainer:
    """Validate data, load the base model, prepare the configured method, and set up TRL.

    Canonical records are validated and formatted before model weights are loaded. TRL
    then tokenizes each conversational prompt-completion pair once with the native chat
    template and masks prompt tokens. Every tokenized example must fit max_seq_length and
    keep at least one supervised token; nothing is truncated or dropped. Method lora
    freezes the base model and attaches a PEFT adapter; method full trains every language
    model weight and freezes the rest. Data, objective, and TRL settings are identical
    for both. A single process that sees several GPUs is rejected instead of silently
    using DataParallel, and multi-process full fine-tuning requires FSDP2. No training
    step runs until train() is called.

    Args:
        config: Validated model, method, and training settings.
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
        prepare_split(eval_dataset, options.prompt_version) if eval_dataset is not None else None
    )
    sft_config = build_sft_config(config, eval_dataset is not None)
    if sft_config.n_gpu > 1:
        raise RuntimeError(
            f"This process sees {sft_config.n_gpu} GPUs and would use DataParallel. "
            "Select one GPU with CUDA_VISIBLE_DEVICES or start one process per GPU "
            "with torchrun or accelerate launch."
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
    parameter_report: AdapterReport | ParameterReport
    if options.method == "lora":
        model, parameter_report = attach_lora(model, config.lora, revision)
    else:
        parameter_report = prepare_full_model(model)
    sft_trainer = importlib.import_module("trl").SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted_train,
        eval_dataset=formatted_eval,
        processing_class=processor,
    )
    verify_distributed_strategy(sft_trainer, options.method)
    reduce_training_memory(sft_trainer, config)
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
    metadata = _build_metadata(config, sft_trainer, parameter_report, base_model, data)
    return SupervisedTrainer(sft_trainer, config, parameter_report, metadata)


def create_lora_trainer(
    config: TrainingConfig,
    train_dataset: Any,
    eval_dataset: Any | None = None,
    dataset_version: str | None = None,
) -> SupervisedTrainer:
    """Create a LoRA run through create_sft_trainer and reject other methods.

    Args:
        config: Validated model, LoRA, and training settings with method lora.
        train_dataset: Training split as a datasets.Dataset or IterableDataset.
        eval_dataset: Optional separate validation split in the same schema.
        dataset_version: Optional dataset release identifier recorded in run metadata.

    Returns:
        A configured LoRA trainer ready for an explicit train() call.
    """
    if config.training.method != "lora":
        raise ValueError(
            f"create_lora_trainer requires method lora, not {config.training.method}; "
            "use create_sft_trainer"
        )
    return create_sft_trainer(config, train_dataset, eval_dataset, dataset_version)
