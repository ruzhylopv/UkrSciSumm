import importlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ARTIFACT_DIRECTORIES = {"lora": "adapter", "full": "model"}
RUN_FILE = "run.json"
METRICS_FILE = "metrics.json"
LIBRARIES = (
    "ukrscisumm",
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
)


def utc_timestamp() -> str:
    """Return the current UTC time in ISO 8601 format.

    Returns:
        A timezone-aware timestamp with second precision.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def collect_library_versions() -> dict[str, str | None]:
    """Collect installed versions of the training stack without importing it.

    Returns:
        Distribution names mapped to versions, or None when not installed.
    """
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_code_revision() -> dict[str, object]:
    """Describe the source checkout used for a run when Git metadata is available.

    Returns:
        The commit hash and whether tracked files had uncommitted changes, or None values.
    """
    source = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=source, capture_output=True, text=True
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=source,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return {"git_commit": None, "has_uncommitted_changes": None}
    if commit.returncode != 0 or status.returncode != 0:
        return {"git_commit": None, "has_uncommitted_changes": None}
    return {
        "git_commit": commit.stdout.strip(),
        "has_uncommitted_changes": bool(status.stdout.strip()),
    }


def collect_hardware() -> dict[str, object]:
    """Describe the host and visible accelerators after the training runtime is loaded.

    Returns:
        Python, operating system, CPU architecture, CUDA build, and visible GPU names.
    """
    torch = importlib.import_module("torch")
    is_cuda_available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "torch_cuda": torch.version.cuda,
        "cuda_available": is_cuda_available,
        "visible_gpus": (
            [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
            if is_cuda_available
            else []
        ),
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write a UTF-8 JSON record atomically.

    Args:
        path: Destination file.
        payload: JSON-serializable record.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def list_checkpoints(output_dir: Path) -> list[str]:
    """List resumable trainer checkpoints in step order.

    Args:
        output_dir: Run directory.

    Returns:
        Checkpoint directory paths sorted by optimizer step.
    """
    checkpoints = [
        path
        for path in output_dir.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    ]
    return [
        str(path)
        for path in sorted(
            checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-"))
        )
    ]


def measure_directory_size(path: Path) -> int:
    """Sum the sizes of all files below a directory.

    Args:
        path: Artifact directory.

    Returns:
        Total size in bytes, or zero for a missing directory.
    """
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
