import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from ukrscisumm.llm import ModelConfig
from ukrscisumm.llm.api import is_finite_number
from ukrscisumm.summarization.prompts import section_summary_template

type LoraBias = Literal["none", "lora_only"]
type Scheduler = Literal["linear", "cosine", "constant", "constant_with_warmup"]
type Optimizer = Literal["adamw_torch_fused", "adamw_torch"]
type LoraInitialization = Literal[True, "gaussian"]
type TrainingMethod = Literal["lora", "full"]

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
MODEL_KEYS = (
    "model_id",
    "revision",
    "dtype",
    "attn_implementation",
    "local_files_only",
)


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """LoRA adapter settings passed to PEFT using its option names.

    Target names are projection module names, not regular expressions. Matching is
    restricted to the checkpoint's language decoder when the adapter is attached.

    Attributes:
        r: Adapter rank.
        lora_alpha: Scaling numerator; the effective scale is lora_alpha / r.
        lora_dropout: Dropout probability applied to adapter inputs.
        bias: none keeps all biases frozen; lora_only trains biases of adapted layers.
        target_modules: Unique projection names adapted inside the language decoder.
        init_lora_weights: True for PEFT's default zero-delta initialization, or gaussian.
    """

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: LoraBias = "none"
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    init_lora_weights: LoraInitialization = True

    def __post_init__(self) -> None:
        if not _is_positive_int(self.r):
            raise ValueError("r must be a positive integer")
        if not _is_positive_int(self.lora_alpha):
            raise ValueError("lora_alpha must be a positive integer")
        if not is_finite_number(self.lora_dropout) or not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.bias not in ("none", "lora_only"):
            raise ValueError(
                "bias must be none or lora_only; all would also train frozen non-adapter "
                "biases, including vision components"
            )
        if (
            type(self.target_modules) is not tuple
            or not self.target_modules
            or len(set(self.target_modules)) != len(self.target_modules)
            or not all(
                isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                for name in self.target_modules
            )
        ):
            raise ValueError(
                "target_modules must be a nonempty tuple of unique module names such as "
                "q_proj; patterns and all-linear are not accepted"
            )
        if self.init_lora_weights is not True and self.init_lora_weights != "gaussian":
            raise ValueError("init_lora_weights must be true or gaussian")


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    """Supervised prompt-completion training settings using Transformers option names.

    Both methods share the objective, data handling, and options; method only selects
    which parameters are optimized. Examples longer than max_seq_length are rejected,
    never truncated. The effective batch size is per_device_train_batch_size multiplied
    by gradient_accumulation_steps and the launcher's world size.

    Attributes:
        output_dir: Run directory for checkpoints, the final artifact, and metadata.
        prompt_version: Explicit task instruction template version.
        learning_rate: Peak AdamW learning rate, set explicitly because it is method-specific.
        method: lora trains a PEFT adapter; full trains all language model weights.
        max_seq_length: Maximum formatted prompt and completion tokens per example.
        weight_decay: AdamW decoupled weight decay.
        per_device_train_batch_size: Training examples per process and micro-step.
        per_device_eval_batch_size: Evaluation examples per process and step.
        gradient_accumulation_steps: Micro-steps accumulated before each optimizer step.
        max_steps: Optimizer step budget; exactly one of max_steps and num_train_epochs is set.
        num_train_epochs: Epoch budget for sized datasets.
        warmup_steps: Linear warmup steps, or a float ratio of total steps in [0, 1).
        lr_scheduler_type: Learning-rate schedule after warmup.
        max_grad_norm: Gradient clipping norm.
        optim: Transformers optimizer implementation.
        seed: Seed for LoRA initialization, data order, and dropout.
        bf16: Whether the trainer runs forward and backward passes under BF16 autocast.
        gradient_checkpointing: Whether decoder activations are recomputed to save memory.
        activation_offloading: Whether activations saved for backward wait in CPU memory,
            which is slower but leaves gradients unchanged.
        logging_steps: Optimizer steps between training loss records.
        eval_steps: Optimizer steps between validation runs, or None for final evaluation only.
        save_steps: Optimizer steps between resumable checkpoints, or None to disable them.
        save_total_limit: Maximum retained resumable checkpoints, or None to keep all.
    """

    output_dir: str
    prompt_version: str
    learning_rate: float
    method: TrainingMethod = "lora"
    max_seq_length: int = 8192
    weight_decay: float = 0.0
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    max_steps: int | None = None
    num_train_epochs: float | None = None
    warmup_steps: int | float = 0
    lr_scheduler_type: Scheduler = "linear"
    max_grad_norm: float = 1.0
    optim: Optimizer = "adamw_torch_fused"
    seed: int = 2026
    bf16: bool = True
    gradient_checkpointing: bool = True
    activation_offloading: bool = False
    logging_steps: int = 10
    eval_steps: int | None = None
    save_steps: int | None = None
    save_total_limit: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a nonempty string")
        if not isinstance(self.prompt_version, str) or not self.prompt_version.strip():
            raise ValueError("prompt_version must be a nonempty string")
        try:
            section_summary_template(self.prompt_version)
        except FileNotFoundError as error:
            raise ValueError(f"Unknown prompt_version {self.prompt_version!r}") from error
        if self.method not in ("lora", "full"):
            raise ValueError("method must be lora or full")
        for name in (
            "max_seq_length",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
        ):
            if not _is_positive_int(getattr(self, name)):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_steps", "eval_steps", "save_steps", "save_total_limit"):
            value = getattr(self, name)
            if value is not None and not _is_positive_int(value):
                raise ValueError(f"{name} must be a positive integer when provided")
        if (self.max_steps is None) == (self.num_train_epochs is None):
            raise ValueError("Set exactly one of max_steps and num_train_epochs")
        if self.num_train_epochs is not None and (
            not is_finite_number(self.num_train_epochs) or self.num_train_epochs <= 0
        ):
            raise ValueError("num_train_epochs must be a positive number")
        for name in ("learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if not is_finite_number(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number")
        if not is_finite_number(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a nonnegative number")
        is_step_count = type(self.warmup_steps) is int and self.warmup_steps >= 0
        is_ratio = type(self.warmup_steps) is float and 0 <= self.warmup_steps < 1
        if not is_step_count and not is_ratio:
            raise ValueError(
                "warmup_steps must be a nonnegative integer or a float ratio in [0, 1)"
            )
        if self.lr_scheduler_type not in (
            "linear",
            "cosine",
            "constant",
            "constant_with_warmup",
        ):
            raise ValueError(
                "lr_scheduler_type must be linear, cosine, constant, or constant_with_warmup"
            )
        if self.optim not in ("adamw_torch_fused", "adamw_torch"):
            raise ValueError("optim must be adamw_torch_fused or adamw_torch")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("bf16", "gradient_checkpointing", "activation_offloading"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """A complete supervised fine-tuning configuration independent of dataset location.

    The shared ModelConfig selects the checkpoint, revision, weight precision, and
    attention implementation. Its inference-only fields are not used for training; the
    distributed launcher assigns devices. Full fine-tuning optimizes the base weights
    directly, so it requires float32 master weights; bf16 keeps BF16 compute.

    Attributes:
        model: Base checkpoint settings shared with inference.
        training: Supervised training, checkpointing, and output settings.
        lora: PEFT LoRA adapter settings, used only when training.method is lora.
    """

    model: ModelConfig
    training: TrainingOptions
    lora: AdapterConfig = field(default_factory=AdapterConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.model, ModelConfig):
            raise ValueError("model must be a ModelConfig")
        if not isinstance(self.training, TrainingOptions):
            raise ValueError("training must be TrainingOptions")
        if not isinstance(self.lora, AdapterConfig):
            raise ValueError("lora must be an AdapterConfig")
        if self.model.backend != "huggingface":
            raise ValueError("Training supports only the huggingface backend")
        if self.model.adapter_path is not None:
            raise ValueError("Training on top of adapter_path is unsupported")
        if self.training.method == "full" and self.lora != AdapterConfig():
            raise ValueError("LoRA settings apply only to method lora")
        if self.training.method == "full" and self.model.dtype != "float32":
            raise ValueError(
                "method full optimizes the base weights directly and requires "
                "dtype float32 master weights; bf16 = true keeps BF16 compute"
            )

    def to_dict(self) -> dict[str, dict[str, object]]:
        """Serialize the settings that determine a training run.

        Returns:
            JSON-ready model and training tables, and the LoRA table for LoRA runs.
        """
        tables: dict[str, dict[str, object]] = {
            "model": {name: getattr(self.model, name) for name in MODEL_KEYS}
        }
        if self.training.method == "lora":
            tables["lora"] = asdict(self.lora)
        tables["training"] = asdict(self.training)
        return tables


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load a strict TOML training configuration without accessing models or datasets.

    The file contains required [model] and [training] tables. The optional [lora] table
    is accepted only for method lora, the default when [training] omits method. The
    [model] table accepts only checkpoint selection keys shared with inference.

    Args:
        path: Training configuration file.

    Returns:
        Validated model, LoRA, and training settings.
    """
    with Path(path).open("rb") as stream:
        values = tomllib.load(stream)
    unknown_tables = set(values) - {"model", "lora", "training"}
    if unknown_tables:
        raise ValueError(
            f"Invalid training configuration {path}: unknown keys or tables "
            f"{sorted(unknown_tables)}"
        )
    for name in ("model", "training"):
        if not isinstance(values.get(name), dict):
            raise ValueError(f"Invalid training configuration {path}: [{name}] table is required")
    if not isinstance(values.get("lora", {}), dict):
        raise ValueError(f"Invalid training configuration {path}: lora must be a table")
    unknown_model_keys = set(values["model"]) - set(MODEL_KEYS)
    if unknown_model_keys:
        raise ValueError(
            f"Invalid training configuration {path}: unsupported [model] keys "
            f"{sorted(unknown_model_keys)}; allowed: {', '.join(MODEL_KEYS)}"
        )
    if "lora" in values and values["training"].get("method") == "full":
        raise ValueError(
            f"Invalid training configuration {path}: [lora] applies only to method lora"
        )
    lora = dict(values.get("lora", {}))
    if isinstance(lora.get("target_modules"), list):
        lora["target_modules"] = tuple(lora["target_modules"])
    try:
        return TrainingConfig(
            model=ModelConfig(**values["model"]),
            training=TrainingOptions(**values["training"]),
            lora=AdapterConfig(**lora),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid training configuration {path}: {error}") from error
