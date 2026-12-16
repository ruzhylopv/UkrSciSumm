import importlib
import json
import logging
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import modal

if TYPE_CHECKING:
    from ukrscisumm.llm import LLMBackend

logger = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
GPU = "L40S"
HF_HOME = PurePosixPath("/cache/huggingface")
REMOTE_CONFIG = Path("/root/config")
MODEL_CONFIG = REMOTE_CONFIG / "lapa.toml"
VLLM_VERSION = "0.35.0"
VLLM_TRANSFORMERS_VERSION = "5.23.0"
VLLM_ENVIRONMENT = "/opt/vllm"
SERVER_PORT = 8000
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
SERVED_ADAPTER = "adapter"
MAX_MODEL_LEN = 131072
SERVER_START_SECONDS = 30 * 60
SEED = 2026

vllm_image = (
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
    .add_local_python_source("ukrscisumm", "vllm_server", ignore=[])
)
hf_cache = modal.Volume.from_name("ukrscisumm-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])


def download_models(
    adapter_repo: str, adapter_revision: str | None, adapter_subfolder: str | None
) -> str:
    """Download the configured base checkpoint and the adapter into the shared Hub cache, where
    files that are already present are reused. ValueError is raised when the adapter was trained
    on another base checkpoint.

    Args:
        adapter_repo: Hub repository of the LoRA adapter.
        adapter_revision: Adapter branch, tag or commit, or None for the default branch.
        adapter_subfolder: Adapter directory inside the repository, or None for its root.

    Returns:
        Local adapter directory inside the cache snapshot, which names the resolved commit.
    """
    from ukrscisumm.llm import load_model_config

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
    from ukrscisumm.llm import load_model_config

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
    import requests

    from ukrscisumm.fetch import PoliteSession
    from ukrscisumm.llm.openai_compatible import SESSION_SETTINGS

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


def connect_to_server(has_adapter: bool) -> LLMBackend:
    """Load a client of the running server, which keeps one copy of the base weights and applies
    the adapter only to requests that name it.

    Args:
        has_adapter: Whether requests of this client use the adapter.

    Returns:
        A loaded backend for the base checkpoint or for the adapter.
    """
    from ukrscisumm.llm import create_llm, load_model_config

    model = load_model_config(MODEL_CONFIG)
    llm = create_llm(
        replace(
            model,
            backend="openai",
            base_url=f"{SERVER_URL}/v1",
            model=SERVED_ADAPTER if has_adapter else model.model_id,
        )
    )
    llm.load()
    return llm
