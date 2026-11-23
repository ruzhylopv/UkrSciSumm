import argparse
import importlib
import logging
import sys
from dataclasses import replace
from pathlib import Path

from ukrscisumm.llm.huggingface import checkpoint_options, checkpoint_revision
from ukrscisumm.training import AdapterReport, ParameterReport, load_training_config
from ukrscisumm.training.artifacts import write_json
from ukrscisumm.training.full import prepare_full_model
from ukrscisumm.training.lora import attach_lora

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse a trainable structure inspection request.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        The configuration path, optional checkpoint override, and report destination.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the checkpoint architecture on the meta device with the configured "
            "method, a LoRA adapter or full fine-tuning, and report trainable modules "
            "and parameter counts. Only the checkpoint configuration is read; no "
            "weights are loaded."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="training TOML such as config/lora.toml or config/full_sft.toml",
    )
    parser.add_argument("--model-id", help="override the checkpoint identifier or path")
    parser.add_argument("--output", type=Path, help="write the full JSON report here")
    arguments = parser.parse_args(argv)
    if not arguments.config.exists():
        parser.error(f"Path does not exist: {arguments.config}")
    return arguments


def inspect_structure(
    argv: list[str] | None = None,
) -> AdapterReport | ParameterReport:
    """Build the configured architecture without weights and prepare the training method.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Adapter or full fine-tuning diagnostics calculated from the architecture.
    """
    arguments = parse_args(argv)
    config = load_training_config(arguments.config)
    if arguments.model_id is not None:
        config = replace(
            config, model=replace(config.model, model_id=arguments.model_id)
        )
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    checkpoint = transformers.AutoConfig.from_pretrained(
        config.model.model_id, **checkpoint_options(config.model)
    )
    report: AdapterReport | ParameterReport
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(checkpoint)
        if config.training.method == "lora":
            _, report = attach_lora(
                model, config.lora, checkpoint_revision(checkpoint, config.model)
            )
        else:
            report = prepare_full_model(model)
    logger.info("Architecture: %s", type(model).__name__)
    logger.info("Method: %s", config.training.method)
    logger.info("Decoder: %s", report.decoder_prefix)
    logger.info(
        "Parameters: total=%d trainable=%d (%.4f%%)",
        report.total_parameters,
        report.trainable_parameters,
        report.trainable_percentage,
    )
    if arguments.output is not None:
        write_json(arguments.output, report.to_dict())
        logger.info("Report written to %s", arguments.output)
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the inspection and report failures with an exit status.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero after a verified preparation, or one when targeting or loading fails.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    try:
        inspect_structure(argv)
    except ImportError as error:
        logger.error("Run uv sync --extra training first: %s", error)
        return 1
    except (OSError, ValueError) as error:
        logger.error("Inspection failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
