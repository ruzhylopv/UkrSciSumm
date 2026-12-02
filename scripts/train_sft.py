import argparse
import importlib
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from ukrscisumm.training import check_sft_inputs, create_sft_trainer, load_training_config

logger = logging.getLogger(__name__)

DATA_FORMATS = {".jsonl": "json", ".json": "json", ".parquet": "parquet"}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse a supervised fine-tuning invocation and validate the supplied paths.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Configuration and dataset paths, optional overrides, and resume selection.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune on prepared section-summary examples with the method selected by "
            "the configuration: a LoRA adapter or the full language model."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="training TOML such as config/lora.toml or config/full_sft.toml",
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        required=True,
        help="JSONL, JSON or Parquet file, or a datasets.save_to_disk directory",
    )
    parser.add_argument(
        "--eval-data", type=Path, help="separate validation split in the same schema"
    )
    parser.add_argument("--dataset-version", help="dataset release identifier recorded in run.json")
    parser.add_argument("--output-dir", help="override training.output_dir")
    parser.add_argument("--max-steps", type=int, help="override training.max_steps")
    parser.add_argument(
        "--resume-from-checkpoint",
        help="trainer checkpoint directory, or latest for the newest complete one in output_dir",
    )
    parser.add_argument(
        "--check-only",
        dest="is_check_only",
        action="store_true",
        help=(
            "validate the configuration, datasets, output directory and resume checkpoint "
            "without loading the model or tokenizer, then exit"
        ),
    )
    arguments = parser.parse_args(argv)
    for path in (arguments.config, arguments.train_data, arguments.eval_data):
        if path is not None and not path.exists():
            parser.error(f"Path does not exist: {path}")
    for path in (arguments.train_data, arguments.eval_data):
        if path is not None and path.is_file() and path.suffix not in DATA_FORMATS:
            parser.error(
                f"Unsupported dataset file {path}; use {', '.join(DATA_FORMATS)} "
                "or a datasets.save_to_disk directory"
            )
    return arguments


def load_split(path: Path) -> Any:
    """Load one prepared split from a local file or a saved datasets directory.

    Args:
        path: JSONL, JSON or Parquet file, or a directory written by Dataset.save_to_disk.

    Returns:
        A datasets.Dataset with canonical columns.
    """
    datasets = importlib.import_module("datasets")
    if path.is_dir():
        split = datasets.load_from_disk(str(path))
        if not isinstance(split, datasets.Dataset):
            raise ValueError(f"{path} must contain a single saved split, not a DatasetDict")
        return split
    return datasets.load_dataset(DATA_FORMATS[path.suffix], data_files=str(path), split="train")


def main(argv: list[str] | None = None) -> int:
    """Fine-tune through the public training API with the configured method.

    Only the main process keeps informational logs once the trainer knows the process
    ranks, so distributed launches do not repeat progress messages.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero after saving the artifact and metadata, or one for an actionable failure.
    """
    arguments = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    try:
        config = load_training_config(arguments.config)
        overrides: dict[str, object] = {}
        if arguments.output_dir is not None:
            overrides["output_dir"] = arguments.output_dir
        if arguments.max_steps is not None:
            overrides.update(max_steps=arguments.max_steps, num_train_epochs=None)
        config = replace(config, training=replace(config.training, **overrides))
        logger.info(
            "Training configuration: %s",
            json.dumps(config.to_dict(), ensure_ascii=False),
        )
        logger.info("Output directory: %s", Path(config.training.output_dir).resolve())
        train_dataset = load_split(arguments.train_data)
        eval_dataset = load_split(arguments.eval_data) if arguments.eval_data is not None else None
        resume = arguments.resume_from_checkpoint
        resume = True if resume == "latest" else resume
        if arguments.is_check_only:
            report = check_sft_inputs(config, train_dataset, eval_dataset, resume)
            logger.info("Preflight passed: %s", json.dumps(report, ensure_ascii=False))
            return 0
        trainer = create_sft_trainer(config, train_dataset, eval_dataset, arguments.dataset_version)
        if not trainer.is_main_process:
            logging.getLogger().setLevel(logging.WARNING)
        result = trainer.train(resume_from_checkpoint=resume)
    except ImportError as error:
        logger.error(
            "Training dependencies are unavailable: %s. Run uv sync --extra training "
            "on the execution machine.",
            error,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        logger.error("Training failed: %s", error)
        return 1
    logger.info(
        "Training completed: method=%s global_step=%d artifact=%s run=%s metrics=%s",
        result.method,
        result.global_step,
        result.artifact_dir,
        result.run_path,
        result.metrics_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
