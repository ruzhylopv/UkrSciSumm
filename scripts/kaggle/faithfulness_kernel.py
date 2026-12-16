import json
import logging
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("faithfulness_kernel")

BUNDLE_NAME = "ukrscisumm-faithfulness.tar.gz"
BUNDLE_MARKER = "bundle.json"
EXPECTED_BUNDLE = ""
WORK_ROOT = Path("/tmp/ukrscisumm")
VENV = Path("/tmp/ukrscisumm-venv")
RESULTS = Path("/kaggle/working/results")
TORCH_VERSION = "2.14.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
GPU_BATCH_SIZE = 32


def run_command(arguments: list[str | Path]) -> None:
    """Run a command, streaming its output into the kernel log, and stop on failure.

    Args:
        arguments: Program and its arguments.
    """
    logger.info("Running %s", " ".join(str(argument) for argument in arguments))
    subprocess.run([str(argument) for argument in arguments], check=True)


def unpack_bundle() -> Path:
    """Find the uploaded bundle under /kaggle/input and unpack it outside /kaggle/working.

    Kaggle may keep the archive or extract it on upload, so both layouts are accepted. The
    texts stay under /tmp, which is not saved as kernel output.

    Returns:
        Directory holding bundle.json, repo/, data/ and runs/.
    """
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    WORK_ROOT.mkdir(parents=True)
    archives = sorted(Path("/kaggle/input").rglob(BUNDLE_NAME))
    if archives:
        with tarfile.open(archives[0]) as archive:
            archive.extractall(WORK_ROOT, filter="data")
        return WORK_ROOT
    markers = sorted(Path("/kaggle/input").rglob(BUNDLE_MARKER))
    if not markers:
        raise FileNotFoundError(f"No {BUNDLE_NAME} or {BUNDLE_MARKER} under /kaggle/input")
    shutil.copytree(markers[0].parent, WORK_ROOT, dirs_exist_ok=True)
    return WORK_ROOT


def install_environment(bundle: Path) -> Path:
    """Create a Python 3.14 environment with CUDA torch and the locked evaluation packages.

    Torch comes from the CUDA 12.6 index, which runs on the drivers of every Kaggle GPU; the
    other packages are the exact versions of uv.lock, installed without resolving again.

    Args:
        bundle: Unpacked bundle directory.

    Returns:
        Path of the ukrscisumm command in the new environment.
    """
    run_command([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
    uv = [sys.executable, "-m", "uv"]
    run_command([*uv, "venv", "--python", "3.14", VENV])
    python = VENV / "bin" / "python"
    run_command(
        [*uv, "pip", "install", "--python", python, f"torch=={TORCH_VERSION}"]
        + ["--index-url", TORCH_INDEX]
    )
    run_command(
        [*uv, "pip", "install", "--python", python, "--no-deps"]
        + ["-r", bundle / "requirements.txt"]
    )
    run_command([*uv, "pip", "install", "--python", python, "--no-deps", "-e", bundle / "repo"])
    return VENV / "bin" / "ukrscisumm"


def write_gpu_config(bundle: Path) -> Path:
    """Copy the faithfulness configuration with the CUDA device and a larger batch.

    Device and batch size are runtime fields outside the configuration hash, so the scores stay
    comparable with a CPU run of the same configuration.

    Args:
        bundle: Unpacked bundle directory.

    Returns:
        Path of the GPU configuration.
    """
    text = (bundle / "repo" / "config" / "faithfulness.toml").read_text(encoding="utf-8")
    text = re.sub(r'(?m)^device = ".*"$', 'device = "cuda"', text)
    text = re.sub(r"(?m)^batch_size = \d+$", f"batch_size = {GPU_BATCH_SIZE}", text)
    path = bundle / "faithfulness-gpu.toml"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    """Score every run of the bundle on the GPU and save only the text-free results."""
    run_command(["nvidia-smi"])
    bundle = unpack_bundle()
    created = json.loads((bundle / BUNDLE_MARKER).read_text(encoding="utf-8"))["created"]
    if created != EXPECTED_BUNDLE:
        raise ValueError(f"Kaggle mounted the bundle of {created}, not of {EXPECTED_BUNDLE}")
    command = install_environment(bundle)
    config = write_gpu_config(bundle)
    shutil.rmtree(RESULTS, ignore_errors=True)
    RESULTS.mkdir(parents=True)
    shutil.copy(bundle / BUNDLE_MARKER, RESULTS / BUNDLE_MARKER)
    (dataset,) = sorted((bundle / "data").iterdir())
    for run in sorted((bundle / "runs").iterdir()):
        run_command(
            [command, "evaluate-faithfulness", "--dataset", dataset, "--predictions", run]
            + ["--config", config, "--output-dir", RESULTS / run.name / "faithfulness"]
        )
    logger.info("Finished %d runs; results are in %s", len(list(RESULTS.iterdir())) - 1, RESULTS)


if __name__ == "__main__":
    main()
