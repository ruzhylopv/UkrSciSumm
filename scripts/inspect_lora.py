import argparse
import importlib
import logging
import sys
from dataclasses import replace
from pathlib import Path

from ukrscisumm.llm.huggingface import checkpoint_options, checkpoint_revision
from ukrscisumm.training import load_training_config
from ukrscisumm.training.artifacts import write_json
from ukrscisumm.training.lora import AdapterReport, attach_lora

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse an adapter structure inspection request.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        The configuration path, optional checkpoint override, and report destination.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Attach the configured LoRA adapter to the checkpoint architecture on the "
            "meta device and report targeted modules and parameter counts. Only the "
            "checkpoint configuration is read; no weights are loaded."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config/lora.toml"))
    parser.add_argument("--model-id", help="override the checkpoint identifier or path")
    parser.add_argument("--output", type=Path, help="write the full JSON report here")
    arguments = parser.parse_args(argv)
    if not arguments.config.exists():
        parser.error(f"Path does not exist: {arguments.config}")
    return arguments


def inspect_structure(argv: list[str] | None = None) -> AdapterReport:
    """Build the configured architecture without weights and attach the LoRA adapter.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Adapter diagnostics calculated from the instantiated architecture.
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
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(checkpoint)
        _, report = attach_lora(
            model, config.lora, checkpoint_revision(checkpoint, config.model)
        )
    logger.info("Architecture: %s", type(model).__name__)
    logger.info("Decoder: %s", report.decoder_prefix)
    logger.info("Target pattern: %s", report.target_pattern)
    logger.info("Adapted modules: %d", len(report.adapted_modules))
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
        Zero after a verified attachment, or one when targeting or loading fails.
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
        logger.error("LoRA inspection failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
