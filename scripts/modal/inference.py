import importlib
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath

import modal
import requests
from modal.types import FileEntryType

from ukrscisumm.fetch import PoliteSession
from ukrscisumm.inference import (
    InferenceJob,
    configure_model,
    load_requests,
    merge_inference_shards,
    run_inference_shard,
    shard_records_path,
)
from ukrscisumm.llm import load_model_config
from ukrscisumm.llm.openai_compatible import SESSION_SETTINGS
from ukrscisumm.summarization import load_summarization_config
from ukrscisumm.training.artifacts import collect_code_revision, utc_timestamp, write_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
GPU = "L40S"
VOLUME_ROOT = PurePosixPath("/vol")
HF_HOME = PurePosixPath("/cache/huggingface")
REMOTE_CONFIG = Path("/root/config")
MODEL_CONFIG = REMOTE_CONFIG / "lapa.toml"
SUMMARIZATION_CONFIG = REMOTE_CONFIG / "summarization.toml"
RUN_RECORD_FILE = "modal-run.json"
HOUR = 3600
VLLM_VERSION = "0.35.0"
VLLM_TRANSFORMERS_VERSION = "5.23.0"
VLLM_ENVIRONMENT = "/opt/vllm"
SERVER_PORT = 8000
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
SERVED_ADAPTER = "adapter"
MAX_MODEL_LEN = 131072
SERVER_START_SECONDS = 30 * 60
SEED = 2026

image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("gcc")
    .uv_sync(str(REPOSITORY), extras=["training"], extra_options="--no-dev")
    .run_commands(
        f"/.uv/uv venv --python 3.14 {VLLM_ENVIRONMENT}",
        f"/.uv/uv pip install --python {VLLM_ENVIRONMENT}/bin/python vllm=={VLLM_VERSION} "
        f"transformers=={VLLM_TRANSFORMERS_VERSION}",
    )
    .env({"HF_HOME": str(HF_HOME), "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(REPOSITORY / "config", str(REMOTE_CONFIG))
    .add_local_python_source("ukrscisumm", ignore=[])
)
volume = modal.Volume.from_name("ukrscisumm-inference", create_if_missing=True)
hf_cache = modal.Volume.from_name("ukrscisumm-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
app = modal.App("ukrscisumm-inference", image=image)


@app.function(volumes={HF_HOME: hf_cache}, secrets=[hf_secret], timeout=2 * HOUR)
def stage_models(
    adapter_repo: str, adapter_revision: str | None, adapter_subfolder: str | None
) -> str:
    """Download the configured base checkpoint and the adapter into the shared Hub cache once.

    Shards then load both offline, so concurrent containers never write the same cache files.

    Args:
        adapter_repo: Hub repository of the LoRA adapter.
        adapter_revision: Adapter branch, tag or commit, or None for the default branch.
        adapter_subfolder: Adapter directory inside the repository, or None for its root.

    Returns:
        Local adapter directory inside the cache snapshot, which names the resolved commit.
    """
    hub = importlib.import_module("huggingface_hub")
    model = load_model_config(MODEL_CONFIG)
    logger.info("Staging %s at %s", model.model_id, model.revision)
    hub.snapshot_download(model.model_id, revision=model.revision)
    hf_cache.commit()
    logger.info("Staging %s at %s", adapter_repo, adapter_revision or "the default branch")
    snapshot = Path(
        hub.snapshot_download(
            adapter_repo,
            revision=adapter_revision,
            allow_patterns=f"{adapter_subfolder}/*" if adapter_subfolder else None,
        )
    )
    hf_cache.commit()
    cache_root = Path(HF_HOME)
    snapshot = cache_root / snapshot.relative_to(cache_root.resolve())
    adapter_path = snapshot / adapter_subfolder if adapter_subfolder else snapshot
    adapter = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter["base_model_name_or_path"] != model.model_id or adapter.get("revision") not in (
        None,
        model.revision,
    ):
        raise ValueError(
            f"{adapter_repo} was trained on {adapter['base_model_name_or_path']!r} at "
            f"{adapter.get('revision')!r}, not {model.model_id!r} at {model.revision!r}"
        )
    return str(adapter_path)


def start_server(adapter_path: str, max_num_seqs: int) -> subprocess.Popen[bytes]:
    """Start vLLM serving the configured base checkpoint with the adapter, offline.

    Args:
        adapter_path: Staged adapter directory served under the name adapter.
        max_num_seqs: Largest number of sequences decoded together.

    Returns:
        The server process, listening on SERVER_PORT once its health check succeeds.
    """
    model = load_model_config(MODEL_CONFIG)
    adapter = json.loads((Path(adapter_path) / "adapter_config.json").read_text(encoding="utf-8"))
    command = [
        f"{VLLM_ENVIRONMENT}/bin/vllm",
        "serve",
        model.model_id,
        "--revision",
        str(model.revision),
        "--tokenizer-revision",
        str(model.revision),
        "--served-model-name",
        model.model_id,
        "--dtype",
        model.dtype,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(max_num_seqs),
        "--limit-mm-per-prompt",
        json.dumps({"image": 0}),
        "--enable-lora",
        "--lora-modules",
        f"{SERVED_ADAPTER}={adapter_path}",
        "--max-lora-rank",
        str(adapter["r"]),
        "--seed",
        str(SEED),
        "--port",
        str(SERVER_PORT),
    ]
    logger.info("Starting %s", " ".join(command))
    return subprocess.Popen(command, env=os.environ | {"HF_HUB_OFFLINE": "1"})


def wait_for_server(server: subprocess.Popen[bytes]) -> None:
    """Wait until the server answers its health check; fail when it exits or never starts.

    Args:
        server: Server process started by start_server.
    """
    session = PoliteSession(SESSION_SETTINGS)
    deadline = time.monotonic() + SERVER_START_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before serving")
        try:
            session.get(f"{SERVER_URL}/health", timeout=10)
            return
        except requests.ConnectionError:
            time.sleep(10)
    raise TimeoutError(f"vLLM did not serve within {SERVER_START_SECONDS} seconds")


@app.function(
    gpu=GPU,
    cpu=8,
    memory=65536,
    volumes={VOLUME_ROOT: volume, HF_HOME: hf_cache},
    timeout=24 * HOUR,
    retries=2,
)
def summarize_on_gpu(
    requests_path: str,
    run_dir: str,
    adapter_path: str,
    prompt_version: str,
    max_new_tokens: str,
    gpu_index: int,
    gpu_count: int,
    workers: int,
) -> dict[str, int]:
    """Serve the base model and adapter with vLLM on one GPU and summarize its shards.

    Each of the workers runs run_inference_shard for its own shard (gpu_index * workers + i of
    gpu_count * workers) against the local server, which batches their concurrent requests.
    A shard whose record file exists is resumed, so a retry or a relaunch skips completed
    requests and retries failed ones.

    Args:
        requests_path: Request JSONL on the inference volume.
        run_dir: Run directory on the inference volume shared by all shards.
        adapter_path: Staged adapter directory returned by stage_models.
        prompt_version: Section summary prompt version.
        max_new_tokens: Positive output token limit.
        gpu_index: Zero-based container index.
        gpu_count: Number of containers.
        workers: Concurrent workers, and shards, per container.

    Returns:
        Numbers of completed, failed, and skipped requests of this container.
    """
    shard_count = gpu_count * workers
    os.environ["UKRSCISUMM_LAUNCHER"] = f"modal-vllm:{gpu_count}x{GPU}x{workers}"
    model = replace(
        configure_model(
            MODEL_CONFIG,
            adapter_path=adapter_path,
            is_local_files_only=True,
            max_new_tokens=max_new_tokens,
        ),
        backend="openai",
        base_url=f"{SERVER_URL}/v1",
        model=SERVED_ADAPTER,
    )
    summarization = load_summarization_config(SUMMARIZATION_CONFIG)
    jobs = [
        InferenceJob(
            requests_path=Path(requests_path),
            output_dir=Path(run_dir),
            model=model,
            summarization=summarization,
            prompt_version=prompt_version,
            config_paths=(MODEL_CONFIG, SUMMARIZATION_CONFIG),
            shard_index=shard_index,
            shard_count=shard_count,
            should_resume=shard_records_path(Path(run_dir), shard_index, shard_count).exists(),
        )
        for shard_index in range(gpu_index * workers, (gpu_index + 1) * workers)
    ]
    server = start_server(adapter_path, workers)
    try:
        wait_for_server(server)
        with ThreadPoolExecutor(workers) as pool:
            counts = list(pool.map(run_inference_shard, jobs))
    finally:
        server.terminate()
        server.wait()
        volume.commit()
    return {key: sum(count[key] for count in counts) for key in ("completed", "failed", "skipped")}


@app.function(volumes={VOLUME_ROOT: volume}, timeout=HOUR)
def merge_shards(
    requests_path: str, run_dir: str, shard_count: int, run_record: dict[str, object]
) -> dict[str, object]:
    """Merge the shard records into summaries.jsonl and write the launcher record.

    Args:
        requests_path: Request JSONL on the inference volume.
        run_dir: Run directory on the inference volume.
        shard_count: Number of workers used for the run.
        run_record: Launcher settings and code revision, written to modal-run.json with the
            merge report.

    Returns:
        The merge report of merge_inference_shards.
    """
    volume.reload()
    report = merge_inference_shards(
        Path(requests_path), Path(run_dir), shard_count, should_overwrite=True
    )
    write_json(
        Path(run_dir) / RUN_RECORD_FILE,
        {**run_record, "finished_at": utc_timestamp(), "report": report},
    )
    volume.commit()
    return report


def upload_requests(requests_file: Path, release: str, limit: int | None) -> tuple[str, str]:
    """Validate the requests locally and upload them to a content-addressed volume path.

    Args:
        requests_file: Local request JSONL.
        release: Release name used as the volume directory.
        limit: Number of leading requests to keep for a smoke test, or None for all.

    Returns:
        The request file path inside containers and its SHA-256.
    """
    requests = load_requests(requests_file)
    lines = [
        line for line in requests_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    content = "".join(f"{line}\n" for line in lines[:limit]).encode()
    digest = sha256(content).hexdigest()
    remote = PurePosixPath("data", release, digest[:16], "requests.jsonl")
    logger.info(
        "Uploading %d of %d requests to volume path %s",
        len(lines[:limit]),
        len(requests),
        remote,
    )
    with volume.batch_upload(force=True) as batch:
        batch.put_file(BytesIO(content), remote)
    return str(VOLUME_ROOT / remote), digest


def download_run(run_name: str, local_dir: Path) -> int:
    """Copy every file of a run directory from the inference volume to a local directory.

    Args:
        run_name: Run directory name under runs/ on the volume.
        local_dir: Destination directory, created when missing.

    Returns:
        Number of files written.
    """
    prefix = PurePosixPath("runs", run_name)
    entries = [
        entry
        for entry in volume.listdir(str(prefix), recursive=True)
        if entry.type == FileEntryType.FILE
    ]
    for entry in entries:
        target = local_dir / PurePosixPath(entry.path).relative_to(prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in volume.read_file(entry.path):
                stream.write(chunk)
    return len(entries)


@app.local_entrypoint()
def main(
    release_dir: str,
    adapter_repo: str,
    adapter_revision: str | None = None,
    adapter_subfolder: str | None = None,
    run_name: str | None = None,
    gpus: int = 4,
    workers: int = 16,
    prompt_version: str = "example-uk-section-summary-v1",
    max_new_tokens: str = "8192",
    limit: int | None = None,
    local_dir: str | None = None,
) -> None:
    """Summarize the test split of a release on Modal L40S GPUs with a Hub LoRA adapter.

    Upload test/requests.jsonl, stage the base model and adapter, serve them with vLLM in one
    container per GPU, merge the shards on the volume and download the run directory. The same
    command again resumes an interrupted run. Exit with 1 when a request failed or has no
    record.

    Args:
        release_dir: Local dataset release directory holding test/requests.jsonl.
        adapter_repo: Hub repository of the LoRA adapter, such as owner/name.
        adapter_revision: Adapter branch, tag or commit, or None for the default branch.
        adapter_subfolder: Adapter directory inside the repository, such as checkpoint-448.
        run_name: Run directory name, by default test-RELEASE-ADAPTER with the limit appended.
        gpus: Number of containers, each with one L40S running a vLLM server.
        workers: Concurrent requests per server, each worker owning one shard; a resumed run
            needs the same gpus and workers.
        prompt_version: Section summary prompt version.
        max_new_tokens: Positive output token limit.
        limit: Number of leading requests to summarize for a smoke test.
        local_dir: Download directory, by default outputs/modal/RUN_NAME in the repository.
    """
    release = Path(release_dir).resolve()
    label = adapter_repo.split("/")[-1] + (f"-{adapter_subfolder}" if adapter_subfolder else "")
    name = run_name or f"test-{release.name}-{label}" + (f"-first{limit}" if limit else "")
    requests_path, requests_sha256 = upload_requests(
        release / "test" / "requests.jsonl", release.name, limit
    )
    run_dir = str(VOLUME_ROOT / "runs" / name)
    model = load_model_config(REPOSITORY / "config" / "lapa.toml")
    adapter_path = stage_models.remote(adapter_repo, adapter_revision, adapter_subfolder)
    run_record: dict[str, object] = {
        "started_at": utc_timestamp(),
        "launcher": f"modal-vllm:{gpus}x{GPU}x{workers}",
        "server": {
            "engine": f"vllm=={VLLM_VERSION}",
            "transformers": VLLM_TRANSFORMERS_VERSION,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": workers,
            "seed": SEED,
        },
        "release": release.name,
        "requests": {"path": requests_path, "sha256": requests_sha256, "limit": limit},
        "base_model": {"model_id": model.model_id, "revision": model.revision},
        "adapter": {
            "repo": adapter_repo,
            "revision": adapter_revision,
            "subfolder": adapter_subfolder,
            "path": adapter_path,
        },
        "prompt_version": prompt_version,
        "max_new_tokens": max_new_tokens,
        "code": collect_code_revision(),
    }
    logger.info("Staged adapter at %s; starting %d GPUs for %s", adapter_path, gpus, name)
    arguments = [
        (requests_path, run_dir, adapter_path, prompt_version, max_new_tokens, index, gpus, workers)
        for index in range(gpus)
    ]
    for index, result in enumerate(summarize_on_gpu.starmap(arguments, return_exceptions=True)):
        if isinstance(result, BaseException):
            logger.error("GPU %d stopped with %r", index, result)
        else:
            logger.info("GPU %d: %s", index, result)
    report = merge_shards.remote(requests_path, run_dir, gpus * workers, run_record)
    target = Path(local_dir) if local_dir else REPOSITORY / "outputs" / "modal" / name
    count = download_run(name, target)
    logger.info("Downloaded %d files to %s; report: %s", count, target, report)
    if report["failed"] or report["missing"]:
        sys.exit(1)
