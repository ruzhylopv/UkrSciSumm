import os
import subprocess
from pathlib import Path

import pytest

from ukrscisumm.settings import REPOSITORY_ROOT

FAKE_COMMANDS = {
    "uv": 'echo "uv $*" >> "$CALLS"',
    "sbatch": 'echo "sbatch $*" >> "$CALLS"; echo 4242',
    "squeue": '[[ -z $ACTIVE_NAME || "$*" == *" -n $ACTIVE_NAME "* ]] && echo "$ACTIVE_JOB"; true',
}


@pytest.fixture
def cluster(tmp_path: Path) -> dict[str, str]:
    """Build a login-node environment with a staged release and fake uv and Slurm commands."""
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, body in FAKE_COMMANDS.items():
        (commands / name).write_text(f"#!/bin/bash\n{body}\n")
        (commands / name).chmod(0o755)
    release = tmp_path / "work" / "data" / "chapter-summary-v1"
    release.mkdir(parents=True)
    (release / "manifest.json").write_text('{\n  "max_sequence_tokens": 65536\n}')
    return {
        "PATH": f"{commands}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(tmp_path / "home"),
        "USER": "tester",
        "PROJECT": str(tmp_path),
        "UKRSCISUMM_WORK": str(tmp_path / "work"),
        "UKRSCISUMM_ACCOUNT": "budget",
        "CALLS": str(tmp_path / "calls"),
        "ACTIVE_JOB": "",
        "ACTIVE_NAME": "",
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
    limit, preflight = read_calls(cluster, "uv")
    assert "limit-examples" in limit
    assert "--check-only" in preflight
    [submission] = read_calls(cluster, "sbatch")
    assert "chapter-summary-v1-max45056/train.jsonl" in submission
    assert "--dataset-version chapter-summary-v1 " in submission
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
    assert "data/chapter-summary-v1/train.jsonl" in result.stdout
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
    assert "longest-examples" in read_calls(cluster, "uv")[1]
    [submission] = read_calls(cluster, "sbatch")
    smoke_data = Path(cluster["UKRSCISUMM_WORK"]) / "data" / "smoke-chapter-summary-v1-max45056"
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


def test_evaluate_waits_for_training_and_chains_the_scores(cluster: dict[str, str]) -> None:
    run = "full-chapter-summary-v1-512steps"
    active = cluster | {"ACTIVE_JOB": "77", "ACTIVE_NAME": run}
    result = run_make(active, "evaluate", f"RUN={run}")
    assert result.returncode == 0, result.stderr
    assert read_calls(cluster, "uv") == []
    summaries, scores = read_calls(cluster, "sbatch")
    runs = Path(cluster["UKRSCISUMM_WORK"]) / "runs"
    assert "--dependency=afterok:77" in summaries
    assert f"--model-id {runs}/{run}/model" in summaries
    assert "--prompt-version example-uk-section-summary-v1 --max-new-tokens 8192" in summaries
    assert "--dependency=afterok:4242" in scores
    assert scores.endswith(f"chapter-summary-v1 {runs}/test-chapter-summary-v1-{run}")


def test_evaluate_uses_a_saved_checkpoint_without_waiting(cluster: dict[str, str]) -> None:
    run = write_lora_run(cluster, "running")
    run_make(cluster, "evaluate", "RUN=lora-run", "CHECKPOINT=512")
    summaries = read_calls(cluster, "sbatch")[0]
    assert f"--adapter-path {run}/checkpoint-512" in summaries
    assert "--dependency" not in summaries
    assert "--check-only" in read_calls(cluster, "uv")[0]


def test_evaluate_can_start_a_checkpoint_before_the_training_ends(
    cluster: dict[str, str],
) -> None:
    run = "lora-chapter-summary-v1-1024steps"
    active = cluster | {"ACTIVE_JOB": "77", "ACTIVE_NAME": run}
    result = run_make(active, "evaluate", f"RUN={run}", "CHECKPOINT=512", "BEGIN=now")
    assert result.returncode == 0, result.stderr
    summaries, scores = read_calls(cluster, "sbatch")
    assert "--begin=now" in summaries
    assert "--dependency" not in summaries
    assert f"{run}/checkpoint-512" in summaries
    assert "--dependency=afterok:4242" in scores


def test_evaluate_only_scores_complete_summaries_and_resumes_others(
    cluster: dict[str, str],
) -> None:
    predictions = Path(cluster["UKRSCISUMM_WORK"]) / "runs" / "test-chapter-summary-v1-base"
    predictions.mkdir(parents=True)
    (predictions / "summaries.shard-00-of-04.jsonl").touch()
    report = predictions / "summaries.report.json"
    report.write_text('{\n  "failed": 2,\n  "missing": 0,\n}')
    run_make(cluster, "evaluate", "RUN=base")
    assert read_calls(cluster, "sbatch")[0].endswith("--resume")
    assert len(read_calls(cluster, "sbatch")) == 2

    Path(cluster["CALLS"]).unlink()
    report.write_text('{\n  "failed": 0,\n  "missing": 0,\n}')
    run_make(cluster, "evaluate", "RUN=base")
    [scores] = read_calls(cluster, "sbatch")
    assert "evaluation.sbatch" in scores
    assert "--dependency" not in scores


def test_evaluate_refuses_unknown_models_and_queued_evaluations(cluster: dict[str, str]) -> None:
    missing = run_make(cluster, "evaluate", "RUN=lora-typo")
    assert "no training job named lora-typo" in missing.stderr
    active = cluster | {"ACTIVE_JOB": "78", "ACTIVE_NAME": "test-chapter-summary-v1-base"}
    assert "job 78" in run_make(active, "evaluate", "RUN=base").stderr
    assert read_calls(cluster, "sbatch") == []


def test_jobs_lists_dependent_jobs_and_warns_when_squeue_fails(cluster: dict[str, str]) -> None:
    commands = Path(cluster["PATH"].split(os.pathsep)[0])
    (commands / "sacct").write_text(
        "#!/bin/bash\necho header\necho -----\necho '1 smoke PENDING'\n"
    )
    (commands / "sacct").chmod(0o755)
    queued = cluster | {"ACTIVE_JOB": "2|train|PENDING|N/A|Dependency"}
    listed = run_make(queued, "jobs")
    assert "train" in listed.stdout
    assert "(Dependency)" in listed.stdout
    assert "WARNING" not in listed.stderr

    (commands / "squeue").write_text("#!/bin/bash\nexit 1\n")
    failed = run_make(queued, "jobs")
    assert failed.returncode == 0
    assert "1 smoke PENDING" in failed.stdout
    assert "WARNING: squeue failed" in failed.stderr
