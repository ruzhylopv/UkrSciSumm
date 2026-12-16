import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from ukrscisumm import cli, inference
from ukrscisumm.inference import (
    InferenceJob,
    SilverSpan,
    TextSection,
    build_section,
    configure_model,
    load_requests,
    merge_inference_shards,
    run_inference_shard,
    shard_records_path,
)
from ukrscisumm.llm import (
    GenerationConfig,
    GenerationResult,
    Message,
    PromptMeasurement,
    RuntimeInfo,
)
from ukrscisumm.storage import write_pages
from ukrscisumm.summarization import SummarizationConfig

CATEGORIES = (
    "objectives",
    "methods",
    "claims",
    "results",
    "quantitative_evidence",
    "limitations",
)
SECRET = "Унікальний текст джерела 7319."
PROMPT_VERSION = "example-uk-section-summary-v1"


class FakeLLM:
    """A deterministic backend returning valid notes, or a fixed plain completion."""

    def __init__(self, completion: str | None = None) -> None:
        self.completion = completion
        self.requests: list[Sequence[Message]] = []

    def load(self) -> RuntimeInfo:
        """Report a CPU runtime without artifacts."""
        return RuntimeInfo("fake", "cpu", "float32", "test-revision")

    def count_tokens(self, text: str) -> int:
        """Count characters as tokens."""
        return len(text)

    def encode_text(self, text: str) -> list[int]:
        """Encode characters as tokens."""
        return list(map(ord, text))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Decode character tokens."""
        return "".join(map(chr, tokens))

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Measure characters with a fixed chat overhead."""
        return PromptMeasurement(
            sum(len(message.content) for message in messages) + 17, 8192, "fake", "test-revision"
        )

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Cite every visible source, or return the fixed completion."""
        self.requests.append(messages)
        if self.completion is not None:
            return GenerationResult(self.completion, "fake", 40, 3, 256)
        request = json.loads(messages[-1].content)
        data, stage = request["data"], request["stage"]
        if stage in ("direct", "map"):
            sources = [fragment["source_id"] for fragment in data["fragments"]]
        else:
            sources = list(
                dict.fromkeys(
                    source
                    for name in CATEGORIES
                    for item in data[name]
                    for source in item["source_ids"]
                )
            )
        notes: dict[str, Any] = {"summary": "Похибка становить 3 %.", **{n: [] for n in CATEGORIES}}
        notes["claims"] = [{"text": "Похибка 3 % за наведених умов.", "source_ids": sources}]
        return GenerationResult(json.dumps(notes, ensure_ascii=False), "fake")


@pytest.fixture
def requests_path(tmp_path: Path) -> Path:
    """Write five text sections, one silver span and one span with invalid offsets."""
    pages = tmp_path / "docs" / "clean.jsonl"
    write_pages(pages, ["ВСТУП\nАктуальність теми.", "РОЗДІЛ 1\n\nПохибка методу становить 3 %."])
    lines: list[dict[str, object]] = [
        {"id": f"text-{index}", "text": f"{SECRET} Результат {index}."} for index in range(5)
    ]
    lines.append({"id": "silver", "pages_path": "docs/clean.jsonl", "start": 25, "end": 64})
    lines.append({"id": "broken", "pages_path": "docs/clean.jsonl", "start": 5, "end": 10**6})
    path = tmp_path / "requests.jsonl"
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    return path


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> list[FakeLLM]:
    """Replace model construction and hardware probing; collect created backends."""
    backends: list[FakeLLM] = []

    def create(config: object) -> FakeLLM:
        backends.append(FakeLLM())
        return backends[-1]

    monkeypatch.setattr(inference, "create_llm", create)
    monkeypatch.setattr(inference, "collect_hardware", lambda: {"machine": "test"})
    return backends


def build_job(requests_path: Path, **values: Any) -> InferenceJob:
    """Create a scientific summarization job with small explicit budgets."""
    summarization = SummarizationConfig(
        max_context_tokens=4096,
        max_input_tokens=3500,
        safety_margin_tokens=32,
        chunk_tokens=400,
        overlap_tokens=20,
        max_output_tokens=256,
        map_output_tokens=512,
        reduce_output_tokens=256,
    )
    defaults: dict[str, Any] = {
        "requests_path": requests_path,
        "output_dir": requests_path.parent / "run",
        "model": configure_model(Path("config/lapa.toml")),
        "summarization": summarization,
        "config_paths": (Path("config/lapa.toml"), Path("config/summarization.toml")),
    }
    return InferenceJob(**(defaults | values))


def test_requests_accept_text_and_silver_spans_without_logging_source(
    requests_path: Path, tmp_path: Path
) -> None:
    """Validate request lines at the boundary and build sections with existing loaders."""
    requests = load_requests(requests_path)
    assert [type(request) for request in requests[4:6]] == [TextSection, SilverSpan]
    section = build_section(requests[5], requests_path.parent)
    assert section.text.startswith("РОЗДІЛ 1")
    assert section.source_start == 25
    assert section.blocks[0].source_pages == (2,)
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(
        '{"id": "a", "text": "Текст."}\n\n'
        + json.dumps({"id": "b", "text": SECRET, "start": 1}, ensure_ascii=False)
    )
    with pytest.raises(ValueError, match="invalid.jsonl:3") as error:
        load_requests(invalid)
    assert SECRET not in str(error.value)
    invalid.write_text('{"id": "a", "text": "Текст."}\n{"id": "a", "text": "Інший."}\n')
    with pytest.raises(ValueError, match="repeats request ids"):
        load_requests(invalid)


def test_workers_cover_each_request_once_and_merge_in_request_order(
    requests_path: Path, fake_runtime: list[FakeLLM]
) -> None:
    """Shard by position, record failures without stopping, and merge deterministically."""
    counts = [
        run_inference_shard(build_job(requests_path, shard_index=i, shard_count=2)) for i in (0, 1)
    ]
    assert [count["completed"] + count["failed"] for count in counts] == [4, 3]
    assert len(fake_runtime) == 2
    output_dir = requests_path.parent / "run"
    shards = [
        {record["id"] for record in map(json.loads, path.read_text().splitlines())}
        for path in (shard_records_path(output_dir, i, 2) for i in (0, 1))
    ]
    assert not shards[0] & shards[1]
    report = merge_inference_shards(requests_path, output_dir, 2)
    assert (report["completed"], report["failed"], report["missing"]) == (6, 1, 0)
    assert report["failed_ids"] == ["broken"]
    merged = [
        json.loads(line) for line in (output_dir / "summaries.jsonl").read_text().splitlines()
    ]
    assert [record["id"] for record in merged] == [r.id for r in load_requests(requests_path)]
    silver = merged[5]
    assert silver["result"]["strategy"] == "direct"
    assert silver["result"]["source_start"] == 25
    assert silver["result"]["source_references"]
    assert silver["runtime"]["revision"] == "test-revision"
    assert "ValueError" in merged[6]["error"]
    manifests = sorted(output_dir.glob("summaries.shard-*.run-*.json"))
    assert len(manifests) == 2
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["counts"] == {"completed": 3, "failed": 1, "skipped": 0}
    assert set(manifest["configuration"]["files"]) == {
        "config/lapa.toml",
        "config/summarization.toml",
    }
    assert SECRET not in manifests[0].read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        merge_inference_shards(requests_path, output_dir, 2)


def test_resume_skips_completed_requests_and_drops_a_partial_record(
    requests_path: Path, fake_runtime: list[FakeLLM]
) -> None:
    """Never overwrite shard records; continue them after an interrupted write."""
    job = build_job(requests_path)
    run_inference_shard(job)
    with pytest.raises(FileExistsError, match="resume"):
        run_inference_shard(job)
    records_path = shard_records_path(job.output_dir, 0, 1)
    with records_path.open("a") as stream:
        stream.write('{"id": "text-0", "status": "comp')
    assert run_inference_shard(replace(job, should_resume=True)) == {
        "completed": 0,
        "failed": 1,
        "skipped": 6,
    }
    assert not fake_runtime[-1].requests
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    assert [record["id"] for record in records][-2:] == ["broken", "broken"]
    report = merge_inference_shards(job.requests_path, job.output_dir, 1)
    assert (report["completed"], report["failed"], report["incomplete_shards"]) == (6, 1, [])


def test_prompt_version_writes_plain_summaries_and_rejects_empty_output(
    requests_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the fine-tuning prompt through llm.generate and keep source text out of results."""
    monkeypatch.setattr(inference, "collect_hardware", lambda: {})
    monkeypatch.setattr(inference, "create_llm", lambda config: FakeLLM("Стислий підсумок."))
    job = build_job(requests_path, prompt_version=PROMPT_VERSION)
    assert run_inference_shard(job)["completed"] == 6
    record = json.loads(shard_records_path(job.output_dir, 0, 1).read_text().splitlines()[0])
    assert record["task"] == "section-summary"
    assert record["result"]["text"] == "Стислий підсумок."
    assert record["result"]["prompt_version"] == PROMPT_VERSION
    assert (record["result"]["input_tokens"], record["result"]["output_tokens"]) == (40, 3)
    assert SECRET not in json.dumps(record, ensure_ascii=False)
    monkeypatch.setattr(inference, "create_llm", lambda config: FakeLLM(" "))
    empty = replace(job, output_dir=requests_path.parent / "empty")
    assert run_inference_shard(empty) == {"completed": 0, "failed": 7, "skipped": 0}


class ServedLLM:
    """A backend without token counting, like a client of an inference server."""

    def load(self) -> RuntimeInfo:
        """Report a served runtime."""
        return RuntimeInfo("served", "openai:http://server/v1", "bfloat16", "test-revision")

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Return a fixed completion."""
        return GenerationResult("Стислий підсумок.", "served", 40, 3, 256)


def test_prompt_version_runs_on_a_backend_without_token_counting(
    requests_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Create the scientific summarizer, which needs a token counter, only when it is used."""
    monkeypatch.setattr(inference, "collect_hardware", lambda: {})
    monkeypatch.setattr(inference, "create_llm", lambda config: ServedLLM())
    assert run_inference_shard(build_job(requests_path, prompt_version=PROMPT_VERSION)) == {
        "completed": 6,
        "failed": 1,
        "skipped": 0,
    }
    with pytest.raises(ValueError, match="TokenCounter"):
        run_inference_shard(build_job(requests_path, output_dir=requests_path.parent / "science"))


def test_merge_reports_missing_shards_and_rejects_foreign_records(
    requests_path: Path, fake_runtime: list[FakeLLM]
) -> None:
    """Detect unfinished workers and shard count mismatches before trusting a merge."""
    job = build_job(requests_path, shard_count=2)
    run_inference_shard(job)
    report = merge_inference_shards(requests_path, job.output_dir, 2)
    assert report["missing"] == 3
    assert report["missing_shards"] == [str(shard_records_path(job.output_dir, 1, 2))]
    wrong_count = merge_inference_shards(requests_path, job.output_dir, 1, should_overwrite=True)
    assert (wrong_count["missing"], wrong_count["completed"]) == (7, 0)
    first_record = shard_records_path(job.output_dir, 0, 2).read_text().splitlines()[0]
    shard_records_path(job.output_dir, 1, 2).write_text(first_record + "\n")
    with pytest.raises(ValueError, match="another shard"):
        merge_inference_shards(requests_path, job.output_dir, 2, should_overwrite=True)


def test_model_overrides_select_base_lora_and_full_checkpoints() -> None:
    """Attach adapters only on request and load Full SFT exports through model_id."""
    base = configure_model(Path("config/lapa.toml"))
    assert (base.model_id, base.adapter_path) == ("lapa-llm/lapa-v0.1.3-instruct", None)
    lora = configure_model(Path("config/lapa.toml"), adapter_path="runs/lora/adapter")
    assert (lora.model_id, lora.adapter_path) == (base.model_id, "runs/lora/adapter")
    full = configure_model(
        Path("config/lapa.toml"),
        model_id="runs/full/model",
        is_local_files_only=True,
        max_new_tokens="auto",
    )
    assert (full.model_id, full.adapter_path, full.local_files_only) == (
        "runs/full/model",
        None,
        True,
    )
    assert full.generation.max_new_tokens is None


def test_cli_routes_options_to_one_worker(
    requests_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the summarize command a thin wrapper and validate options before any loading."""
    jobs: list[InferenceJob] = []
    monkeypatch.setattr(cli, "run_inference_shard", jobs.append)
    runner = CliRunner()
    common = ["summarize", "--input", str(requests_path), "--output-dir", "run"]
    result = runner.invoke(
        cli.app,
        [
            *common,
            "--strategy",
            "hierarchical",
            "--adapter-path",
            "runs/lora/adapter",
            "--local-files-only",
            "--shard-index",
            "3",
            "--shard-count",
            "4",
            "--resume",
        ],
    )
    assert result.exit_code == 0, result.output
    job = jobs[0]
    assert job.summarization.strategy == "hierarchical"
    assert (job.model.adapter_path, job.model.local_files_only) == ("runs/lora/adapter", True)
    assert (job.shard_index, job.shard_count, job.should_resume) == (3, 4, True)
    assert job.prompt_version is None
    assert runner.invoke(cli.app, [*common, "--shard-index", "1"]).exit_code == 2
    assert runner.invoke(cli.app, [*common, "--prompt-version", "missing-v0"]).exit_code == 2
    assert len(jobs) == 1


def test_cli_check_only_reports_invalid_requests_without_weights(
    requests_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read only configuration and tokenizer metadata and fail on unusable requests."""
    checkpoint = SimpleNamespace(_commit_hash="abc123")
    monkeypatch.setattr(inference, "load_checkpoint_metadata", lambda config: (checkpoint, None))
    monkeypatch.setattr(cli, "run_inference_shard", pytest.fail)
    arguments = ["summarize", "--input", str(requests_path), "--output-dir", "run", "--check-only"]
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == 1
    report = json.loads(result.output[result.output.index("{") :])
    assert list(report["invalid_requests"]) == ["broken"]
    assert report["revision"] == "abc123"


def test_cli_merge_fails_until_every_request_completed(
    requests_path: Path, fake_runtime: list[FakeLLM]
) -> None:
    """Signal failed or missing requests through the exit code used by the batch job."""
    job = build_job(requests_path)
    run_inference_shard(job)
    arguments = [
        "merge-summaries",
        "--input",
        str(requests_path),
        "--output-dir",
        str(job.output_dir),
        "--shard-count",
        "1",
    ]
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == 1
    assert json.loads(result.output[result.output.index("{") :])["failed_ids"] == ["broken"]
    valid_path = requests_path.with_name("valid.jsonl")
    valid_path.write_text("\n".join(requests_path.read_text().splitlines()[:-1]) + "\n")
    valid_job = build_job(valid_path, output_dir=requests_path.parent / "valid")
    run_inference_shard(valid_job)
    arguments[2], arguments[4] = str(valid_path), str(valid_job.output_dir)
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
