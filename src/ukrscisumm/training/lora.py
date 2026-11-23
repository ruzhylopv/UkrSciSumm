import importlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from ukrscisumm.training.config import AdapterConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AdapterReport:
    """Measured module and parameter diagnostics of an attached LoRA adapter.

    Attributes:
        decoder_prefix: Qualified name of the language decoder that scopes adaptation.
        target_pattern: Regular expression passed to PEFT as target_modules.
        adapted_modules: Qualified names of modules that received LoRA layers.
        total_parameters: All model parameters, including frozen base weights.
        trainable_parameters: Parameters that receive gradients.
    """

    decoder_prefix: str
    target_pattern: str
    adapted_modules: tuple[str, ...]
    total_parameters: int
    trainable_parameters: int

    @property
    def trainable_percentage(self) -> float:
        """Trainable parameters as a percentage of all parameters."""
        if not self.total_parameters:
            return 0.0
        return 100 * self.trainable_parameters / self.total_parameters

    def to_dict(self) -> dict[str, object]:
        """Serialize diagnostics for run metadata.

        Returns:
            JSON-ready adapter type, counts, percentages, scope, and adapted module names.
        """
        return {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "decoder_prefix": self.decoder_prefix,
            "target_pattern": self.target_pattern,
            "adapted_module_count": len(self.adapted_modules),
            "adapted_modules": list(self.adapted_modules),
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.total_parameters - self.trainable_parameters,
            "trainable_percentage": self.trainable_percentage,
        }


def find_decoder_prefix(model: Any) -> str:
    """Locate the language decoder through the Transformers decoder accessor.

    For Gemma 3 conditional generation this is the text decoder, excluding the vision
    tower and multimodal projector. For causal language models it is the base decoder.

    Args:
        model: A Transformers model without PEFT wrapping.

    Returns:
        The decoder's qualified module name, or an empty string for a bare decoder.
    """
    decoder = model.get_decoder()
    return next(name for name, module in model.named_modules() if module is decoder)


def _scope(prefix: str) -> str:
    return f"{prefix}." if prefix else ""


def build_target_pattern(
    model: Any, target_modules: tuple[str, ...]
) -> tuple[str, str]:
    """Build a PEFT target expression restricted to linear projections of the decoder.

    Fail when any configured name matches no linear layer inside the decoder, so a
    misspelled or architecture-incompatible projection is never silently skipped.

    Args:
        model: A Transformers model without PEFT wrapping.
        target_modules: Projection module names such as q_proj.

    Returns:
        The decoder prefix and a regular expression for PEFT target_modules.
    """
    torch = importlib.import_module("torch")
    prefix = find_decoder_prefix(model)
    scope = _scope(prefix)
    available = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if name.startswith(scope) and isinstance(module, torch.nn.Linear)
    }
    missing = [name for name in target_modules if name not in available]
    if missing:
        raise ValueError(
            f"Target modules {missing} match no linear layer in decoder {prefix!r}; "
            f"available projections: {sorted(available)}"
        )
    names = "|".join(re.escape(name) for name in target_modules)
    return prefix, rf"{re.escape(scope)}(?:.*\.)?(?:{names})"


def inspect_adapter(
    model: Any, decoder_prefix: str, target_pattern: str
) -> AdapterReport:
    """Verify that only decoder adapter parameters are trainable and measure the adapter.

    Fail when no module was adapted, when an adapted module lies outside the decoder, or
    when any trainable parameter is not a LoRA parameter or an adapted-layer bias.

    Args:
        model: A PEFT model wrapping the base Transformers model.
        decoder_prefix: Qualified decoder name inside the base model.
        target_pattern: Expression used to select adapted modules.

    Returns:
        Parameter counts and adapted module names calculated from the model.
    """
    tuners = importlib.import_module("peft.tuners.tuners_utils")
    base = model.get_base_model()
    scope = _scope(decoder_prefix)
    adapted = tuple(
        name
        for name, module in base.named_modules()
        if isinstance(module, tuners.BaseTunerLayer)
    )
    if not adapted:
        raise ValueError("LoRA attachment adapted no modules")
    outside = [name for name in adapted if not name.startswith(scope)]
    if outside:
        raise ValueError(f"LoRA adapted modules outside the decoder: {outside[:10]}")
    parameters = dict(base.named_parameters())
    trainable = [
        name for name, parameter in parameters.items() if parameter.requires_grad
    ]
    unexpected = [
        name
        for name in trainable
        if not name.startswith(scope)
        or not (".lora_" in name or name.endswith(".base_layer.bias"))
    ]
    if not trainable or unexpected:
        raise ValueError(
            "LoRA must train only decoder adapter parameters; "
            f"trainable={len(trainable)} unexpected={unexpected[:10]}"
        )
    return AdapterReport(
        decoder_prefix=decoder_prefix,
        target_pattern=target_pattern,
        adapted_modules=adapted,
        total_parameters=sum(parameter.numel() for parameter in parameters.values()),
        trainable_parameters=sum(parameters[name].numel() for name in trainable),
    )


def attach_lora(
    model: Any, config: AdapterConfig, revision: str | None = None
) -> tuple[Any, AdapterReport]:
    """Freeze the base model and attach a causal language modeling LoRA adapter.

    Args:
        model: A Transformers model without PEFT wrapping.
        config: Adapter rank, scaling, dropout, bias, targets, and initialization.
        revision: Base checkpoint revision recorded in the adapter configuration.

    Returns:
        The PEFT model and verified adapter diagnostics.
    """
    peft = importlib.import_module("peft")
    prefix, pattern = build_target_pattern(model, config.target_modules)
    adapter = peft.LoraConfig(
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias=config.bias,
        target_modules=pattern,
        init_lora_weights=config.init_lora_weights,
        task_type="CAUSAL_LM",
        revision=revision,
    )
    adapted = peft.get_peft_model(model, adapter)
    report = inspect_adapter(adapted, prefix, pattern)
    logger.info(
        "Attached LoRA: decoder=%s adapted_modules=%d trainable=%d total=%d (%.4f%%)",
        prefix,
        len(report.adapted_modules),
        report.trainable_parameters,
        report.total_parameters,
        report.trainable_percentage,
    )
    return adapted, report
