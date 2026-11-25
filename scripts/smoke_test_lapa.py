import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from ukrscisumm.llm import Message, create_llm, load_model_config

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse an explicitly authorized inference invocation.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        The parsed configuration path, overrides, prompt, and explicit execution choice.
    """
    parser = argparse.ArgumentParser(
        description="Run a real text inference smoke test on the model execution machine."
    )
    parser.add_argument(
        "--run-model",
        dest="should_run_model",
        action="store_true",
        help="explicitly allow loading model artifacts and executing inference",
    )
    parser.add_argument("--config", type=Path, default=Path("config/lapa.toml"))
    parser.add_argument(
        "--model-id", help="override the checkpoint identifier or local path"
    )
    parser.add_argument("--device", help="override auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"))
    parser.add_argument("--revision", help="override the checkpoint revision")
    parser.add_argument("--local-files-only", action="store_true", default=None)
    parser.add_argument(
        "--adapter-path", help="attach a trained LoRA adapter directory for inference"
    )
    parser.add_argument("--max-new-tokens", help="positive output token limit or auto")
    parser.add_argument(
        "--prompt", default="Поясни одним реченням, що таке обробка природної мови."
    )
    arguments = parser.parse_args(argv)
    if not arguments.should_run_model:
        parser.error(
            "Pass --run-model explicitly on the target machine to load and execute a model"
        )
    return arguments


def main(argv: list[str] | None = None) -> int:
    """Run the configured backend and check for a decoded assistant completion.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero for a nonempty completion without prompt echo, or one for an inference failure.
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
        settings = load_model_config(arguments.config)
        overrides = {
            name: value
            for name in (
                "model_id",
                "device",
                "dtype",
                "revision",
                "local_files_only",
                "adapter_path",
            )
            if (value := getattr(arguments, name)) is not None
        }
        settings = replace(settings, **overrides)
        if arguments.max_new_tokens is not None:
            settings = replace(
                settings,
                generation=replace(
                    settings.generation,
                    max_new_tokens=(
                        None
                        if arguments.max_new_tokens == "auto"
                        else int(arguments.max_new_tokens)
                    ),
                ),
            )
        messages = [Message("user", arguments.prompt)]
        logger.info("Inference configuration: %s", settings)
        llm = create_llm(settings)
        llm.load()
        response = llm.generate(messages)
        if not response.text.strip():
            raise RuntimeError("Model returned an empty decoded completion")
        if arguments.prompt in response.text:
            raise RuntimeError(
                "Completion contains the original prompt; inspect decoding or model echo"
            )
        logger.info("Assistant: %s", response.text)
        logger.info(
            "Smoke test passed: model_id=%s input_tokens=%s output_tokens=%s max_new_tokens=%s",
            response.model_id,
            response.input_tokens,
            response.output_tokens,
            response.max_new_tokens,
        )
    except (OSError, ValueError, RuntimeError) as error:
        logger.error("Inference smoke test failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
