import os
import subprocess
from pathlib import Path

import pytest

from ukrscisumm.settings import REPOSITORY_ROOT

FAKE_COMMANDS = {
    "uv": 'echo "uv $*" >> "$CALLS"',
    "sbatch": 'echo "sbatch $*" >> "$CALLS"; echo 4242',
    "squeue": 'echo "$ACTIVE_JOB"',
}


@pytest.fixture
def cluster(tmp_path: Path) -> dict[str, str]:
    """Build a login-node environment with a staged release and fake uv and Slurm commands."""
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, body in FAKE_COMMANDS.items():
        (commands / name).write_text(f"#!/bin/bash\n{body}\n")
        (commands / name).chmod(0o755)
    (tmp_path / "work" / "data" / "chapter-summary-v1").mkdir(parents=True)
    return {
        "PATH": f"{commands}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(tmp_path / "home"),
        "USER": "tester",
        "PROJECT": str(tmp_path),
        "UKRSCISUMM_WORK": str(tmp_path / "work"),
        "UKRSCISUMM_ACCOUNT": "budget",
        "CALLS": str(tmp_path / "calls"),
        "ACTIVE_JOB": "",
    }


def run_make(cluster: dict[str, str], *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a make target of the repository in the fake login-node environment."""
    return subprocess.run(
        ["make", "--no-print-directory", *arguments],
        cwd=REPOSITORY_ROOT,
        env=cluster,
        capture_output=True,
        text=True,
    )


def read_calls(cluster: dict[str, str], command: str) -> list[str]:
    """Return the recorded invocations of one fake command."""
    calls = Path(cluster["CALLS"])
    lines = calls.read_text().splitlines() if calls.is_file() else []
    return [line for line in lines if line.startswith(f"{command} ")]


def test_train_preflights_and_submits_with_derived_settings(cluster: dict[str, str]) -> None:
    result = run_make(cluster, "train", "METHOD=full", "STEPS=400")
    assert result.returncode == 0, result.stderr
    assert "--check-only" in read_calls(cluster, "uv")[0]
    [submission] = read_calls(cluster, "sbatch")
    name = "full-chapter-summary-v1-400steps"
    for expected in (
        "--account=budget",
        "--time=12:00:00",
        f"--job-name={name}",
        "train_sft.sbatch fsdp2",
        "--config config/full_sft.toml",
        "--max-steps 400",
        f"--output-dir {cluster['UKRSCISUMM_WORK']}/runs/{name}",
    ):
        assert expected in submission
    assert "--resume-from-checkpoint" not in submission


def test_dry_run_submits_nothing_and_steps_default_to_the_config(cluster: dict[str, str]) -> None:
    result = run_make(cluster, "train", "METHOD=lora", "DRY_RUN=1")
    assert result.returncode == 0, result.stderr
    assert "--max-steps 100" in result.stdout
    assert "train_sft.sbatch ddp" in result.stdout
    assert read_calls(cluster, "sbatch") == []


def test_after_waits_for_a_successful_job(cluster: dict[str, str]) -> None:
    result = run_make(cluster, "train", "METHOD=full", "STEPS=512", "AFTER=3218183")
    assert result.returncode == 0, result.stderr
    assert "--dependency=afterok:3218183" in read_calls(cluster, "sbatch")[0]


def test_same_line_resumes_an_interrupted_run(cluster: dict[str, str]) -> None:
    run = Path(cluster["UKRSCISUMM_WORK"]) / "runs" / "full-chapter-summary-v1-400steps"
    (run / "checkpoint-50").mkdir(parents=True)
    run_make(cluster, "train", "METHOD=full", "STEPS=400")
    [submission] = read_calls(cluster, "sbatch")
    assert submission.endswith("--resume-from-checkpoint latest")


def test_second_job_for_an_active_run_is_refused(cluster: dict[str, str]) -> None:
    result = run_make(cluster | {"ACTIVE_JOB": "77"}, "train", "METHOD=full")
    assert result.returncode != 0
    assert "job 77 already works on" in result.stderr
    assert read_calls(cluster, "sbatch") == []


def test_smoke_selects_the_longest_examples_once(cluster: dict[str, str]) -> None:
    run_make(cluster, "train-smoke", "METHOD=full")
    assert "longest-examples" in read_calls(cluster, "uv")[0]
    [submission] = read_calls(cluster, "sbatch")
    smoke_data = Path(cluster["UKRSCISUMM_WORK"]) / "data" / "smoke-chapter-summary-v1"
    assert f"--train-data {smoke_data}/train.jsonl" in submission
    assert "--max-steps 4" in submission
    assert "--time=01:00:00" in submission

    smoke_data.mkdir()
    for name in ("train.jsonl", "validation.jsonl"):
        (smoke_data / name).touch()
    Path(cluster["CALLS"]).unlink()
    run_make(cluster, "train-smoke", "METHOD=full")
    assert "longest-examples" not in "".join(read_calls(cluster, "uv"))


@pytest.mark.parametrize("arguments", [(), ("METHOD=qlora",), ("METHOD=full", "STEPS=many")])
def test_invalid_settings_are_refused(cluster: dict[str, str], arguments: tuple[str, ...]) -> None:
    assert run_make(cluster, "train", *arguments).returncode != 0
    assert read_calls(cluster, "sbatch") == []


def write_lora_run(cluster: dict[str, str], status: str) -> Path:
    """Create a LoRA run with a complete checkpoint 512 and its run record."""
    run = Path(cluster["UKRSCISUMM_WORK"]) / "runs" / "lora-run"
    checkpoint = run / "checkpoint-512"
    checkpoint.mkdir(parents=True)
    for name in ("trainer_state.json", "adapter_config.json"):
        (checkpoint / name).touch()
    (run / "run.json").write_text(f'{{"status": "{status}"}}')
    return run


def test_push_uploads_checkpoints_and_the_final_adapter_privately(
    cluster: dict[str, str],
) -> None:
    run = write_lora_run(cluster, "completed")
    (run / "adapter").mkdir()
    result = run_make(cluster, "push", "RUN=lora-run", "REPO=user/lapa", "CHECKPOINTS=512")
    assert result.returncode == 0, result.stderr
    checkpoint, final = read_calls(cluster, "uv")
    assert f"hf upload user/lapa {run}/checkpoint-512 checkpoint-512 --private" in checkpoint
    assert f"hf upload user/lapa {run}/adapter . --private" in final
    assert "--exclude optimizer*" in checkpoint


def test_push_works_during_training_and_dry_run_uploads_nothing(cluster: dict[str, str]) -> None:
    write_lora_run(cluster, "running")
    arguments = ("push", "RUN=lora-run", "REPO=user/lapa", "CHECKPOINTS=512")
    assert "checkpoint-512" in run_make(cluster, *arguments, "DRY_RUN=1").stdout
    assert read_calls(cluster, "uv") == []
    run_make(cluster, *arguments)
    assert len(read_calls(cluster, "uv")) == 1


def test_push_refuses_unsaved_checkpoints_and_full_sft_checkpoints(
    cluster: dict[str, str],
) -> None:
    run = write_lora_run(cluster, "running")
    (run / "checkpoint-1024").mkdir()
    arguments = ("push", "RUN=lora-run", "REPO=user/lapa")
    assert run_make(cluster, *arguments).returncode != 0
    assert "still being saved" in run_make(cluster, *arguments, "CHECKPOINTS=1024").stderr
    (run / "checkpoint-512" / "adapter_config.json").unlink()
    assert "not a LoRA checkpoint" in run_make(cluster, *arguments, "CHECKPOINTS=512").stderr
    assert read_calls(cluster, "uv") == []
