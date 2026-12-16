import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ukrscisumm.llm import GenerationError, LLMBackend, ModelConfig, create_llm, load_model_config
from ukrscisumm.llm.huggingface import checkpoint_revision, load_checkpoint_metadata
from ukrscisumm.summarization import (
    DocumentSection,
    SummarizationConfig,
    SummarizationError,
    create_summarizer,
    load_section,
)
from ukrscisumm.summarization.prompts import (
    PROMPT_VERSION,
    section_summary_messages,
    section_summary_template,
)
from ukrscisumm.training.artifacts import (
    collect_code_revision,
    collect_hardware,
    collect_library_versions,
    collect_scheduler_environment,
    utc_timestamp,
    write_json,
)

logger = logging.getLogger(__name__)

MERGED_FILE = "summaries.jsonl"
REPORT_FILE = "summaries.report.json"
MAX_REPORTED_IDS = 20


class SummaryStrategy(StrEnum):
    """Scientific summarization strategy selectable on the command line."""

    DIRECT = "direct"
    HIERARCHICAL = "hierarchical"
    AUTO = "auto"


class TextSection(BaseModel):
    """An externally prepared section given as text.

    Attributes:
        id: Unique request identifier repeated in its output record.
        text: Section text, used without normalization.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class SilverSpan(BaseModel):
    """A section selected from silver clean pages by structure offsets.

    Attributes:
        id: Unique request identifier repeated in its output record.
        pages_path: Clean page JSONL, absolute or relative to the request file.
        start: Inclusive global offset in the joined clean text.
        end: Exclusive global offset in the joined clean text.
        heading_starts: Global offsets of subsection headings inside the span.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    pages_path: Path
    start: int
    end: int
    heading_starts: tuple[int, ...] = ()


type SectionRequest = TextSection | SilverSpan
REQUEST_ADAPTER: TypeAdapter[TextSection | SilverSpan] = TypeAdapter(TextSection | SilverSpan)


@dataclass(frozen=True, slots=True)
class InferenceJob:
    """Settings of one batch inference worker.

    Attributes:
        requests_path: JSONL file of section requests.
        output_dir: Run directory shared by all workers of the run.
        model: Model settings after command-line overrides.
        summarization: Budgets and strategy of scientific summarization.
        prompt_version: Section summary prompt version for plain-text summaries, or None for
            scientific summarization.
        config_paths: Configuration files recorded with their SHA-256 in the run manifest.
        shard_index: Zero-based worker index.
        shard_count: Number of workers sharing the requests.
        should_resume: Whether to append to an existing shard file, skipping completed requests.
    """

    requests_path: Path
    output_dir: Path
    model: ModelConfig
    summarization: SummarizationConfig
    prompt_version: str | None = None
    config_paths: tuple[Path, ...] = ()
    shard_index: int = 0
    shard_count: int = 1
    should_resume: bool = False


def load_requests(path: Path) -> list[SectionRequest]:
    """Read section requests from JSONL, one object per line, with unique identifiers.

    Validation messages omit input values, so source text never reaches the logs.

    Args:
        path: Request file; blank lines are ignored.

    Returns:
        Requests in file order, which fixes shard assignment and merged output order.
    """
    requests: list[SectionRequest] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            requests.append(REQUEST_ADAPTER.validate_json(line))
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            )
            raise ValueError(f"{path}:{number}: invalid section request: {problems}") from None
    counts = Counter(request.id for request in requests)
    duplicates = sorted(identifier for identifier, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"{path} repeats request ids {duplicates[:MAX_REPORTED_IDS]}")
    return requests


def build_section(request: SectionRequest, base_dir: Path) -> DocumentSection:
    """Build the summarization input of a request with the existing section loaders.

    Args:
        request: Text section or silver span.
        base_dir: Directory that relative pages paths are resolved against.

    Returns:
        The section with its source locators, and original PDF pages for silver spans.
    """
    if isinstance(request, TextSection):
        return DocumentSection(request.id, request.text)
    return load_section(
        base_dir / request.pages_path,
        request.start,
        request.end,
        request.id,
        request.heading_starts,
    )


def shard_records_path(output_dir: Path, shard_index: int, shard_count: int) -> Path:
    """Return the record file of one worker, so workers never write the same file.

    Args:
        output_dir: Run directory.
        shard_index: Zero-based worker index.
        shard_count: Number of workers.

    Returns:
        The shard JSONL path.
    """
    return output_dir / f"summaries.shard-{shard_index:02d}-of-{shard_count:02d}.jsonl"


def read_records(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read JSONL records and detect an unterminated final line left by an interrupted write.

    Args:
        path: Shard or merged record file.

    Returns:
        Complete records in file order, and whether an incomplete final line follows them.
    """
    complete, _, partial = path.read_text(encoding="utf-8").rpartition("\n")
    return [json.loads(line) for line in complete.splitlines() if line.strip()], bool(partial)


def configure_model(
    path: Path,
    model_id: str | None = None,
    revision: str | None = None,
    adapter_path: str | None = None,
    is_local_files_only: bool = False,
    max_new_tokens: str | None = None,
) -> ModelConfig:
    """Load a model configuration and apply command-line overrides.

    Base inference keeps the configured checkpoint. LoRA inference sets adapter_path on the
    same base checkpoint; Full SFT inference replaces model_id with the exported model
    directory and attaches no adapter.

    Args:
        path: Model TOML.
        model_id: Replacement checkpoint identifier or local directory.
        revision: Replacement checkpoint revision.
        adapter_path: PEFT adapter directory or Hub identifier to attach without merging.
        is_local_files_only: Whether loading must use local or cached artifacts only.
        max_new_tokens: Positive default output limit, or auto for the remaining context.

    Returns:
        Validated model settings.
    """
    settings = load_model_config(path)
    overrides: dict[str, Any] = {
        name: value
        for name, value in (
            ("model_id", model_id),
            ("revision", revision),
            ("adapter_path", adapter_path),
        )
        if value is not None
    }
    if is_local_files_only:
        overrides["local_files_only"] = True
    if max_new_tokens is not None:
        limit = None if max_new_tokens == "auto" else int(max_new_tokens)
        overrides["generation"] = replace(settings.generation, max_new_tokens=limit)
    return replace(settings, **overrides)


def summarize_with_prompt(
    llm: LLMBackend, prompt_version: str, section: DocumentSection
) -> dict[str, object]:
    """Generate a plain-text summary with the versioned prompt used for fine-tuning.

    An empty completion raises GenerationError instead of producing an empty summary.

    Args:
        llm: Loaded backend.
        prompt_version: Section summary prompt template version.
        section: Section to summarize.

    Returns:
        The summary with prompt, source hash, generation settings, and token usage, without
        the source text.
    """
    response = llm.generate(section_summary_messages(section.text, prompt_version))
    if not response.text.strip():
        raise GenerationError("Model returned an empty completion")
    return {
        "text": response.text,
        "model_id": response.model_id,
        "prompt_version": prompt_version,
        "prompt_sha256": sha256(section_summary_template(prompt_version).encode()).hexdigest(),
        "document_id": section.id,
        "document_sha256": sha256(section.text.encode()).hexdigest(),
        "source_start": section.source_start,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "max_new_tokens": response.max_new_tokens,
    }


def check_inference_inputs(job: InferenceJob) -> dict[str, object]:
    """Validate a planned run on a login node without model weights or a GPU.

    Requests and their sources are loaded with the same functions as the run, and the
    configuration and tokenizer or processor are read from the local cache. An existing shard
    file without should_resume raises FileExistsError, as the run would.

    Args:
        job: Planned worker settings; every shard of the run is checked.

    Returns:
        Request count, invalid requests with their errors, existing shard files, and the
        resolved checkpoint revision.
    """
    requests = load_requests(job.requests_path)
    invalid: dict[str, str] = {}
    for request in requests:
        try:
            build_section(request, job.requests_path.parent)
        except (ValueError, OSError) as error:
            invalid[request.id] = f"{type(error).__name__}: {error}"
    existing = [
        str(path)
        for index in range(job.shard_count)
        if (path := shard_records_path(job.output_dir, index, job.shard_count)).exists()
    ]
    if existing and not job.should_resume:
        raise FileExistsError(f"Shard files exist, pass --resume or a new output dir: {existing}")
    checkpoint, _ = load_checkpoint_metadata(job.model)
    return {
        "requests": len(requests),
        "invalid_requests": invalid,
        "existing_shard_files": existing,
        "model_id": job.model.model_id,
        "revision": checkpoint_revision(checkpoint, job.model),
        "adapter_path": job.model.adapter_path,
    }


def run_inference_shard(job: InferenceJob) -> dict[str, int]:
    """Run one worker's share of the requests and append one record per request.

    Worker i takes every request whose position modulo shard_count equals i, so each request
    belongs to exactly one shard file. The model is loaded once; a summarizer, which needs the
    backend's token counter, is created only for scientific summarization. A request failing source
    loading, budgeting, generation, or structured output is recorded as failed and the worker
    continues; a model loading failure stops the worker. Records are flushed one at a time.
    With should_resume, completed requests are skipped, failed ones are retried, and an
    incomplete final line from an interrupted write is dropped first. Each invocation writes
    its own manifest with configuration hashes, versions, runtime, scheduler allocation, and
    counts, marked failed when the worker stops early.

    Args:
        job: Worker settings.

    Returns:
        Numbers of completed, failed, and skipped requests.
    """
    requests = load_requests(job.requests_path)
    records_path = shard_records_path(job.output_dir, job.shard_index, job.shard_count)
    if records_path.exists() and not job.should_resume:
        raise FileExistsError(f"{records_path} exists; pass --resume or choose a new output dir")
    completed: set[str] = set()
    if records_path.exists():
        content = records_path.read_bytes()
        if not content.endswith(b"\n") and content:
            logger.warning("Dropping an incomplete final record in %s", records_path)
            with records_path.open("r+b") as stream:
                stream.truncate(content.rfind(b"\n") + 1)
        records, _ = read_records(records_path)
        completed = {record["id"] for record in records if record["status"] == "completed"}
    assigned = requests[job.shard_index :: job.shard_count]
    pending = [request for request in assigned if request.id not in completed]
    prompt_version = job.prompt_version
    task = "scientific" if prompt_version is None else "section-summary"
    scheduler = collect_scheduler_environment()
    run_id = scheduler["SLURM_JOB_ID"] or datetime.now(UTC).strftime("local-%Y%m%dT%H%M%SZ")
    manifest_path = records_path.with_name(f"{records_path.stem}.run-{run_id}.json")
    environment: dict[str, object] = {
        "libraries": collect_library_versions(),
        "code": collect_code_revision(),
        "scheduler": scheduler,
    }
    manifest: dict[str, object] = {
        "status": "running",
        "started_at": utc_timestamp(),
        "task": task,
        "requests": {
            "path": str(job.requests_path.resolve()),
            "sha256": sha256(job.requests_path.read_bytes()).hexdigest(),
            "total": len(requests),
            "assigned": len(assigned),
        },
        "shard": {"index": job.shard_index, "count": job.shard_count, "records": str(records_path)},
        "is_resumed": job.should_resume,
        "configuration": {
            "model": asdict(job.model),
            "summarization": asdict(job.summarization) if prompt_version is None else None,
            "prompt_version": PROMPT_VERSION if prompt_version is None else prompt_version,
            "files": {
                str(path): sha256(path.read_bytes()).hexdigest() for path in job.config_paths
            },
        },
        "environment": environment,
    }
    job.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    counts = {"completed": 0, "failed": 0, "skipped": len(assigned) - len(pending)}
    logger.info("Shard %s: %d assigned, %d pending", records_path.name, len(assigned), len(pending))
    is_finished = False
    try:
        llm = create_llm(job.model)
        runtime = asdict(llm.load())
        summarizer = create_summarizer(llm, job.summarization) if prompt_version is None else None
        manifest["runtime"] = runtime
        environment["hardware"] = collect_hardware()
        write_json(manifest_path, manifest)
        with records_path.open("a", encoding="utf-8") as stream:
            for request in pending:
                started = time.perf_counter()
                result: dict[str, object] | None = None
                failure = None
                try:
                    section = build_section(request, job.requests_path.parent)
                    if summarizer is not None:
                        result = summarizer.summarize(section).to_dict()
                    elif prompt_version is not None:
                        result = summarize_with_prompt(llm, prompt_version, section)
                except (SummarizationError, GenerationError, ValueError, OSError) as error:
                    logger.warning(
                        "Request %s failed with %s; see its record",
                        request.id,
                        type(error).__name__,
                    )
                    failure = repr(error)
                status = "completed" if failure is None else "failed"
                counts[status] += 1
                record = {
                    "id": request.id,
                    "task": task,
                    "status": status,
                    "result": result,
                    "error": failure,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "runtime": runtime,
                    "slurm_job_id": scheduler["SLURM_JOB_ID"],
                    "shard": {"index": job.shard_index, "count": job.shard_count},
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                logger.info("Request %s %s", request.id, status)
        is_finished = True
    finally:
        write_json(
            manifest_path,
            {
                **manifest,
                "status": "completed" if is_finished else "failed",
                "finished_at": utc_timestamp(),
                "counts": counts,
            },
        )
    return counts


def merge_inference_shards(
    requests_path: Path, output_dir: Path, shard_count: int, should_overwrite: bool = False
) -> dict[str, object]:
    """Merge shard records into summaries.jsonl in request order and report coverage.

    The last record of a request wins, so a retried failure replaces the earlier attempt.
    A record found in another worker's shard is an error. Requests without a record,
    including those of a missing shard file or an unterminated final line, are reported as
    missing. The report is also written to summaries.report.json.

    Args:
        requests_path: Request file of the run.
        output_dir: Run directory holding the shard files.
        shard_count: Number of workers used for the run.
        should_overwrite: Whether to replace an existing merged file.

    Returns:
        Request, completed, failed, and missing counts, the first missing and failed request
        identifiers, missing or incomplete shard files, and the merged file path.
    """
    requests = load_requests(requests_path)
    merged_path = output_dir / MERGED_FILE
    if merged_path.exists() and not should_overwrite:
        raise FileExistsError(f"{merged_path} exists; pass --overwrite to rebuild it")
    latest: dict[str, dict[str, Any]] = {}
    missing_shards: list[str] = []
    incomplete_shards: list[str] = []
    for index in range(shard_count):
        path = shard_records_path(output_dir, index, shard_count)
        if not path.exists():
            missing_shards.append(str(path))
            continue
        records, has_partial_record = read_records(path)
        if has_partial_record:
            incomplete_shards.append(str(path))
        assigned = {request.id for request in requests[index::shard_count]}
        for record in records:
            if record["id"] not in assigned:
                raise ValueError(
                    f"{path} holds request {record['id']!r} of another shard; "
                    "shard files were edited or the request file changed after the run"
                )
            latest[record["id"]] = record
    ordered = [latest[request.id] for request in requests if request.id in latest]
    missing = [request.id for request in requests if request.id not in latest]
    failed = [record["id"] for record in ordered if record["status"] != "completed"]
    temporary = merged_path.with_name(f"{merged_path.name}.tmp")
    temporary.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in ordered),
        encoding="utf-8",
    )
    temporary.replace(merged_path)
    report: dict[str, object] = {
        "requests": len(requests),
        "completed": len(ordered) - len(failed),
        "failed": len(failed),
        "missing": len(missing),
        "failed_ids": failed[:MAX_REPORTED_IDS],
        "missing_ids": missing[:MAX_REPORTED_IDS],
        "missing_shards": missing_shards,
        "incomplete_shards": incomplete_shards,
        "output": str(merged_path),
    }
    write_json(output_dir / REPORT_FILE, report)
    return report
