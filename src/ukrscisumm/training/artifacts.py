import importlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from decouple import config

ARTIFACT_DIRECTORIES = {"lora": "adapter", "full": "model"}
RUN_FILE = "run.json"
METRICS_FILE = "metrics.json"
TRAINER_STATE_FILE = "trainer_state.json"
RESUME_STATE_FILES = (TRAINER_STATE_FILE, "scheduler.pt")
OPTIMIZER_STATE_FILES = ("optimizer.pt", "optimizer_0/.metadata")
SCHEDULER_VARIABLES = (
    "SYSTEMNAME",
    "SLURM_CLUSTER_NAME",
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_RESERVATION",
    "SLURM_JOB_NUM_NODES",
    "SLURM_JOB_NODELIST",
    "SLURM_NTASKS",
    "SLURM_CPUS_PER_TASK",
    "SLURM_JOB_GPUS",
    "SLURM_GPUS_ON_NODE",
    "SLURM_RESTART_COUNT",
    "CUDA_VISIBLE_DEVICES",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "LOADEDMODULES",
    "UKRSCISUMM_LAUNCHER",
)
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
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if is_cuda_available
            else []
        ),
    }


def collect_scheduler_environment() -> dict[str, str | None]:
    """Describe the batch allocation and launcher of the current process.

    Only a fixed list of Slurm, JSC system, module, and launcher variables is read, so
    credentials in the environment are never recorded.

    Returns:
        Variable names mapped to their values, or None outside a batch job.
    """
    return {name: config(name, default=None) for name in SCHEDULER_VARIABLES}


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write a UTF-8 JSON record atomically.

    Args:
        path: Destination file.
        payload: JSON-serializable record.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
        for path in sorted(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")))
    ]


def measure_directory_size(path: Path) -> int:
    """Sum the sizes of all files below a directory.

    Args:
        path: Artifact directory.

    Returns:
        Total size in bytes, or zero for a missing directory.
    """
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def find_missing_resume_state(checkpoint: Path) -> list[str]:
    """List the trainer state a checkpoint lacks for an exact resume.

    The trainer writes trainer_state.json after the model, optimizer, scheduler, and RNG
    states, so a checkpoint interrupted while saving lacks it or records another step.
    Transformers silently skips missing optimizer or scheduler files when resuming, which
    would restart them from scratch, so they are required as well.

    Args:
        checkpoint: A checkpoint-N directory.

    Returns:
        Descriptions of missing or inconsistent state; empty for a complete checkpoint.
    """
    missing = [name for name in RESUME_STATE_FILES if not (checkpoint / name).is_file()]
    if not any((checkpoint / name).is_file() for name in OPTIMIZER_STATE_FILES):
        missing.append(" or ".join(OPTIMIZER_STATE_FILES))
    if TRAINER_STATE_FILE in missing:
        return missing
    try:
        state = json.loads((checkpoint / TRAINER_STATE_FILE).read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [*missing, f"readable {TRAINER_STATE_FILE}"]
    step = int(checkpoint.name.removeprefix("checkpoint-"))
    if state.get("global_step") != step:
        missing.append(f"{TRAINER_STATE_FILE} with global_step {step}")
    return missing


def find_latest_complete_checkpoint(output_dir: Path) -> str | None:
    """Return the newest checkpoint holding complete trainer state.

    Args:
        output_dir: Run directory.

    Returns:
        The checkpoint path, or None when no checkpoint is complete.
    """
    complete = [
        path for path in list_checkpoints(output_dir) if not find_missing_resume_state(Path(path))
    ]
    return complete[-1] if complete else None


def describe_training_run(output_dir: Path) -> dict[str, object]:
    """Summarize a run directory for monitoring and resume decisions without loading weights.

    Args:
        output_dir: Run directory written by the supervised trainer.

    Returns:
        Run status, final artifact presence, every checkpoint with its step, completeness,
        missing state and size in bytes, and the newest complete checkpoint.
    """
    run_path = output_dir / RUN_FILE
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    artifacts = {
        name: str(output_dir / name)
        for name in ARTIFACT_DIRECTORIES.values()
        if (output_dir / name).is_dir()
    }
    checkpoints = [
        {
            "path": path,
            "step": int(Path(path).name.removeprefix("checkpoint-")),
            "missing": find_missing_resume_state(Path(path)),
            "bytes": measure_directory_size(Path(path)),
        }
        for path in list_checkpoints(output_dir)
    ]
    return {
        "output_dir": str(output_dir),
        "status": run.get("status"),
        "method": run.get("method"),
        "global_step": run.get("global_step"),
        "resume_from_checkpoint": run.get("resume_from_checkpoint"),
        "final_artifacts": artifacts,
        "checkpoints": [{**item, "is_complete": not item["missing"]} for item in checkpoints],
        "latest_complete_checkpoint": find_latest_complete_checkpoint(output_dir),
    }


def summarize_training_runs(runs_dir: Path) -> pl.DataFrame:
    """Compare the training runs of a directory by budget, loss and compute.

    Args:
        runs_dir: Directory whose subdirectories hold run.json.

    Returns:
        One row per run, oldest first, with the run name, method, status, finished steps,
        effective batch size, examples seen, learning rate, train and validation loss, peak
        GPU memory in GB of the fullest process and training hours; null where not recorded.
    """
    rows = []
    for path in runs_dir.glob(f"*/{RUN_FILE}"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if "method" not in run:
            continue
        steps, batch = run.get("global_step"), run["batch"]["effective_batch_size"]
        metrics, compute = run.get("metrics") or {}, run.get("compute") or {}
        peaks = compute.get("peak_memory_allocated_bytes")
        seconds = compute.get("train_runtime_seconds")
        rows.append(
            {
                "created_at": run["created_at"],
                "run": path.parent.name,
                "method": run["method"],
                "status": run["status"],
                "steps": steps,
                "batch": batch,
                "examples": None if steps is None else steps * batch,
                "learning_rate": run["configuration"]["training"]["learning_rate"],
                "train_loss": metrics.get("train_loss"),
                "eval_loss": metrics.get("eval_loss"),
                "peak_gb": None if peaks is None else max(peaks) / 1e9,
                "hours": None if seconds is None else seconds / 3600,
            }
        )
    schema = {
        "created_at": pl.String,
        "run": pl.String,
        "method": pl.String,
        "status": pl.String,
        "steps": pl.Int64,
        "batch": pl.Int64,
        "examples": pl.Int64,
        "learning_rate": pl.Float64,
        "train_loss": pl.Float64,
        "eval_loss": pl.Float64,
        "peak_gb": pl.Float64,
        "hours": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema).sort("created_at").drop("created_at")
