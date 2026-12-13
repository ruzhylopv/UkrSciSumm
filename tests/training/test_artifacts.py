import json
import logging
from pathlib import Path

import pytest

from ukrscisumm.training.artifacts import (
    collect_scheduler_environment,
    describe_training_run,
    find_latest_complete_checkpoint,
    find_missing_resume_state,
    list_checkpoints,
    summarize_training_runs,
    write_json,
)
from ukrscisumm.training.trainer import resolve_resume_checkpoint


def write_checkpoint(
    output_dir: Path,
    step: int,
    optimizer: str | None = "optimizer.pt",
    state_step: int | None = None,
) -> Path:
    """Create the files a trainer checkpoint holds, with an optional optimizer layout."""
    checkpoint = output_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "scheduler.pt").write_bytes(b"scheduler")
    if optimizer is not None:
        (checkpoint / optimizer).parent.mkdir(parents=True, exist_ok=True)
        (checkpoint / optimizer).write_bytes(b"optimizer")
    state = {"global_step": step if state_step is None else state_step}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    return checkpoint


def test_metadata_is_utf8_and_checkpoints_are_ordered(tmp_path: Path) -> None:
    """Write readable JSON records and list resumable checkpoints by step."""
    path = tmp_path / "run.json"
    write_json(path, {"status": "running"})
    write_json(path, {"status": "completed", "note": "Науковий виклад"})
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "completed"
    assert "Науковий" in path.read_text(encoding="utf-8")
    for name in ("checkpoint-100", "checkpoint-20", "checkpoint-final", "adapter"):
        (tmp_path / name).mkdir()
    assert list_checkpoints(tmp_path) == [
        str(tmp_path / "checkpoint-20"),
        str(tmp_path / "checkpoint-100"),
    ]
    assert list_checkpoints(tmp_path / "missing") == []


def test_resume_state_requires_optimizer_scheduler_and_matching_trainer_state(
    tmp_path: Path,
) -> None:
    """Accept single-file and FSDP2 sharded optimizers and detect interrupted saves."""
    assert find_missing_resume_state(write_checkpoint(tmp_path, 10)) == []
    sharded = write_checkpoint(tmp_path, 20, "optimizer_0/.metadata")
    assert find_missing_resume_state(sharded) == []
    without_optimizer = write_checkpoint(tmp_path, 30, None)
    assert find_missing_resume_state(without_optimizer) == ["optimizer.pt or optimizer_0/.metadata"]
    other_step = write_checkpoint(tmp_path, 40, state_step=39)
    assert find_missing_resume_state(other_step) == ["trainer_state.json with global_step 40"]
    (other_step / "trainer_state.json").write_text('{"global_step": 4')
    assert find_missing_resume_state(other_step) == ["readable trainer_state.json"]
    (other_step / "trainer_state.json").unlink()
    assert find_missing_resume_state(other_step) == ["trainer_state.json"]


def test_latest_resume_skips_incomplete_checkpoints(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Continue from the newest complete checkpoint and refuse unsafe resume targets."""
    output_dir = tmp_path / "run"
    assert resolve_resume_checkpoint(output_dir, None) is None
    with pytest.raises(FileNotFoundError, match="no complete checkpoint"):
        resolve_resume_checkpoint(output_dir, True)
    complete = write_checkpoint(output_dir, 100, "optimizer_0/.metadata")
    interrupted = write_checkpoint(output_dir, 200, state_step=100)
    with pytest.raises(FileExistsError, match="resume_from_checkpoint"):
        resolve_resume_checkpoint(output_dir, False)
    with caplog.at_level(logging.WARNING):
        assert resolve_resume_checkpoint(output_dir, True) == str(complete)
    assert str(interrupted) in caplog.text
    assert find_latest_complete_checkpoint(output_dir) == str(complete)
    assert resolve_resume_checkpoint(output_dir, complete) == str(complete)
    with pytest.raises(ValueError, match="incomplete"):
        resolve_resume_checkpoint(output_dir, interrupted)


def test_run_description_reports_status_artifacts_and_checkpoints(tmp_path: Path) -> None:
    """Describe a run directory from metadata and file layout without loading weights."""
    assert describe_training_run(tmp_path / "missing")["checkpoints"] == []
    write_json(
        tmp_path / "run.json",
        {"status": "failed", "method": "full", "global_step": 5, "resume_from_checkpoint": None},
    )
    write_checkpoint(tmp_path, 5)
    write_checkpoint(tmp_path, 10, None)
    (tmp_path / "model").mkdir()
    description = describe_training_run(tmp_path)
    assert (description["status"], description["method"], description["global_step"]) == (
        "failed",
        "full",
        5,
    )
    assert description["final_artifacts"] == {"model": str(tmp_path / "model")}
    checkpoints = description["checkpoints"]
    assert isinstance(checkpoints, list)
    assert [(item["step"], item["is_complete"], item["bytes"] > 0) for item in checkpoints] == [
        (5, True, True),
        (10, False, True),
    ]
    assert description["latest_complete_checkpoint"] == str(tmp_path / "checkpoint-5")


def test_scheduler_environment_records_allocation_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record the Slurm allocation and launcher, but not unrelated or secret variables."""
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    monkeypatch.delenv("SLURM_JOB_RESERVATION", raising=False)
    environment = collect_scheduler_environment()
    assert environment["SLURM_JOB_ID"] == "123456"
    assert environment["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert environment["SLURM_JOB_RESERVATION"] is None
    assert "HF_TOKEN" not in environment
    assert "secret-value" not in json.dumps(environment)


def test_training_runs_are_compared_by_examples_seen_and_compute(tmp_path: Path) -> None:
    """Tabulate completed and running runs in creation order and skip inference manifests."""
    completed: dict[str, object] = {
        "created_at": "2026-12-12T10:00:00+00:00",
        "method": "lora",
        "status": "completed",
        "global_step": 100,
        "batch": {"effective_batch_size": 32},
        "configuration": {"training": {"learning_rate": 0.0002}},
        "metrics": {"train_loss": 1.5, "eval_loss": 1.4},
        "compute": {
            "train_runtime_seconds": 7200.0,
            "peak_memory_allocated_bytes": [50_000_000_000, 60_000_000_000],
        },
    }
    running: dict[str, object] = {
        "created_at": "2026-12-13T10:00:00+00:00",
        "method": "full",
        "status": "running",
        "batch": {"effective_batch_size": 8},
        "configuration": {"training": {"learning_rate": 0.00001}},
    }
    inference: dict[str, object] = {"status": "completed"}
    for name, run in (("b", completed), ("a", running), ("other", inference)):
        (tmp_path / name).mkdir()
        write_json(tmp_path / name / "run.json", run)
    table = summarize_training_runs(tmp_path)
    assert table["run"].to_list() == ["b", "a"]
    assert table.row(0, named=True) | {"examples": 3200, "peak_gb": 60.0, "hours": 2.0} == (
        table.row(0, named=True)
    )
    assert table.row(1, named=True)["examples"] is None
    assert summarize_training_runs(tmp_path / "missing").is_empty()
