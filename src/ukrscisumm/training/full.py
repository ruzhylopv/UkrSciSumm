import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ukrscisumm.training.lora import find_decoder_prefix

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ParameterReport:
    """Measured trainability of a model prepared for full fine-tuning.

    Language parameters belong to the language decoder or the output head. Every other
    parameter, such as the Gemma 3 vision tower and multimodal projector, is a
    non-language parameter. Tied parameters are counted once.

    Attributes:
        decoder_prefix: Qualified name of the language decoder.
        total_parameters: All unique model parameters.
        trainable_parameters: Parameters that receive gradients.
        language_parameters: Parameters of the language decoder and output head.
        trainable_language_parameters: Language parameters that receive gradients.
        non_language_parameters: Parameters outside the language model.
        trainable_non_language_parameters: Non-language parameters that receive gradients.
        frozen_modules: Outermost modules that contain only non-language parameters.
        tied_parameters: Alias parameter names mapped to the parameter they share.
    """

    decoder_prefix: str
    total_parameters: int
    trainable_parameters: int
    language_parameters: int
    trainable_language_parameters: int
    non_language_parameters: int
    trainable_non_language_parameters: int
    frozen_modules: tuple[str, ...]
    tied_parameters: dict[str, str]

    @property
    def frozen_parameters(self) -> int:
        """Parameters that receive no gradients."""
        return self.total_parameters - self.trainable_parameters

    @property
    def trainable_percentage(self) -> float:
        """Trainable parameters as a percentage of all parameters."""
        if not self.total_parameters:
            return 0.0
        return 100 * self.trainable_parameters / self.total_parameters

    def to_dict(self) -> dict[str, object]:
        """Serialize diagnostics for run metadata.

        Returns:
            JSON-ready parameter counts, frozen module names, and tied parameter names.
        """
        return {
            "decoder_prefix": self.decoder_prefix,
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.frozen_parameters,
            "trainable_percentage": self.trainable_percentage,
            "language_parameters": self.language_parameters,
            "trainable_language_parameters": self.trainable_language_parameters,
            "non_language_parameters": self.non_language_parameters,
            "trainable_non_language_parameters": self.trainable_non_language_parameters,
            "frozen_modules": list(self.frozen_modules),
            "tied_parameters": self.tied_parameters,
        }


def find_language_parameters(model: Any) -> set[int]:
    """Identify the parameters of the language decoder and output head.

    Args:
        model: A Transformers causal language model without PEFT wrapping.

    Returns:
        Object identities of the language parameters, with tied weights included once.
    """
    modules = (model.get_decoder(), model.get_output_embeddings())
    return {id(parameter) for module in modules for parameter in module.parameters()}


def inspect_full_model(model: Any) -> ParameterReport:
    """Verify that exactly the language model is trainable and measure parameters.

    Fail when PEFT adapters are attached, when any language parameter is frozen, or when
    any parameter outside the language model is trainable.

    Args:
        model: A Transformers causal language model prepared for full fine-tuning.

    Returns:
        Parameter counts calculated from the model.
    """
    if hasattr(model, "peft_config"):
        raise ValueError("Full fine-tuning must not attach PEFT adapters")
    language = find_language_parameters(model)
    parameters = dict(model.named_parameters())
    frozen_language = [
        name
        for name, parameter in parameters.items()
        if id(parameter) in language and not parameter.requires_grad
    ]
    trainable_other = [
        name
        for name, parameter in parameters.items()
        if id(parameter) not in language and parameter.requires_grad
    ]
    if frozen_language or trainable_other:
        raise ValueError(
            "Full fine-tuning must train exactly the language model; "
            f"frozen language parameters={frozen_language[:10]} "
            f"trainable non-language parameters={trainable_other[:10]}"
        )
    owners: dict[int, str] = {}
    tied: dict[str, str] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        owner = owners.setdefault(id(parameter), name)
        if owner != name:
            tied[name] = owner
    frozen_modules: list[str] = []
    for name, module in model.named_modules():
        identities = {id(parameter) for parameter in module.parameters()}
        if (
            name
            and identities
            and identities.isdisjoint(language)
            and not any(name.startswith(f"{outer}.") for outer in frozen_modules)
        ):
            frozen_modules.append(name)
    counts: Counter[str] = Counter()
    for parameter in parameters.values():
        scope = "language" if id(parameter) in language else "non_language"
        counts[scope] += parameter.numel()
        if parameter.requires_grad:
            counts[f"trainable_{scope}"] += parameter.numel()
    return ParameterReport(
        decoder_prefix=find_decoder_prefix(model),
        total_parameters=counts["language"] + counts["non_language"],
        trainable_parameters=counts["trainable_language"]
        + counts["trainable_non_language"],
        language_parameters=counts["language"],
        trainable_language_parameters=counts["trainable_language"],
        non_language_parameters=counts["non_language"],
        trainable_non_language_parameters=counts["trainable_non_language"],
        frozen_modules=tuple(frozen_modules),
        tied_parameters=tied,
    )


def prepare_full_model(model: Any) -> ParameterReport:
    """Enable gradients for every language model parameter and freeze all others in place.

    The language decoder, including embeddings, attention, MLP, and normalization layers,
    and the output head are trained. Tied embedding and head weights stay shared. For
    Gemma 3 the vision tower and multimodal projector are frozen. No adapters are added.

    Args:
        model: A Transformers causal language model without PEFT wrapping.

    Returns:
        Verified parameter diagnostics.
    """
    language = find_language_parameters(model)
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in language)
    report = inspect_full_model(model)
    logger.info(
        "Prepared full fine-tuning: decoder=%s trainable=%d total=%d (%.2f%%) "
        "frozen_modules=%s tied=%s",
        report.decoder_prefix,
        report.trainable_parameters,
        report.total_parameters,
        report.trainable_percentage,
        list(report.frozen_modules),
        report.tied_parameters,
    )
    return report
