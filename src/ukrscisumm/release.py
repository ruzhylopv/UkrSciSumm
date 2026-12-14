import hashlib
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from ukrscisumm.export import TASKS, file_digest
from ukrscisumm.inference import TextSection, load_requests
from ukrscisumm.llm import load_model_config
from ukrscisumm.llm.huggingface import (
    checkpoint_revision,
    is_gemma3_checkpoint,
    load_checkpoint_metadata,
)
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings
from ukrscisumm.splits import load_test_authors
from ukrscisumm.storage import load_json, save_json
from ukrscisumm.summarization.prompts import section_summary_messages
from ukrscisumm.training.artifacts import collect_code_revision, utc_timestamp

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")
EXAMPLE_COLUMNS = ("example_id", "pair_id", "task", "split", "source_text", "target_text")
TRAIN_FILE = "train.jsonl"
VALIDATION_FILE = "validation.jsonl"
REQUESTS_FILE = "test/requests.jsonl"
REFERENCES_FILE = "test/references.jsonl"
MANIFEST_FILE = "manifest.json"
QUANTILES = (0.5, 0.9, 0.95, 0.99)
MAX_REPORTED_IDS = 20
TOKEN_BATCH_SIZE = 64

TokenCounter = Callable[[list[str]], list[int]]
SequenceCounter = Callable[[list[str], list[str], str], list[int]]


class ReferenceRecord(BaseModel):
    """One test reference of a dataset release.

    Attributes:
        id: Example identifier, equal to the request id.
        task: Benchmark task of the example.
        group_id: Pair id; examples of one group are resampled together.
        summary: Reference summary.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class EvaluationSplit:
    """The test split of a dataset release, verified against its manifest.

    Attributes:
        version: Release version.
        test_hash: SHA-256 identifying the test files.
        requests: Source text by example id.
        references: References in file order.
    """

    version: str
    test_hash: str
    requests: dict[str, str]
    references: list[ReferenceRecord]


def file_sha256(path: Path) -> str:
    """Hash a file completely.

    Args:
        path: File to hash.

    Returns:
        The hex SHA-256 of its bytes.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_test_hash(requests_sha256: str, references_sha256: str) -> str:
    """Combine the digests of the two test files into the identity of the test split.

    Args:
        requests_sha256: SHA-256 of test/requests.jsonl.
        references_sha256: SHA-256 of test/references.jsonl.

    Returns:
        SHA-256 of both digests.
    """
    return hashlib.sha256(f"{requests_sha256}:{references_sha256}".encode()).hexdigest()


def load_token_counters(
    model_config_path: Path, local_files_only: bool
) -> tuple[TokenCounter, SequenceCounter, dict[str, str | None]]:
    """Load the tokenizer of the configured model to count text and training sequence tokens.

    A training sequence is counted as TRL counts a conversational prompt-completion example:
    the native chat template renders the section summary prompt of a prompt version followed
    by the summary as the assistant turn, and the rendered text is tokenized without adding
    special tokens, since the template already holds them.

    Args:
        model_config_path: Model TOML such as config/lapa.toml.
        local_files_only: Whether to use only cached files.

    Returns:
        A function counting tokens without special tokens for a batch of texts, a function
        counting formatted training sequence tokens for batches of sources and summaries
        under a prompt version, and the tokenizer's model id and resolved revision.
    """
    model = load_model_config(model_config_path)
    model = replace(model, local_files_only=local_files_only or model.local_files_only)
    checkpoint, processor = load_checkpoint_metadata(model)
    tokenizer = processor.tokenizer if is_gemma3_checkpoint(checkpoint) else processor

    def count_tokens(texts: list[str]) -> list[int]:
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    def count_sequence_tokens(
        sources: list[str], summaries: list[str], prompt_version: str
    ) -> list[int]:
        conversations = [
            [
                {"role": message.role, "content": message.content}
                for message in section_summary_messages(source, prompt_version)
            ]
            + [{"role": "assistant", "content": summary}]
            for source, summary in zip(sources, summaries, strict=True)
        ]
        return count_tokens(
            [
                processor.apply_chat_template(conversation, tokenize=False)
                for conversation in conversations
            ]
        )

    return (
        count_tokens,
        count_sequence_tokens,
        {
            "model_id": model.model_id,
            "revision": checkpoint_revision(checkpoint, model),
        },
    )


def refuse_ids(frame: pl.DataFrame, message: str) -> None:
    """Raise with the first example ids of a nonempty selection of violating rows.

    Args:
        frame: Violating rows with an example_id column.
        message: What the rows violate.
    """
    if frame.height:
        ids = sorted(frame["example_id"].unique().to_list())
        raise ValueError(f"{message}: {frame.height} rows, for example {ids[:MAX_REPORTED_IDS]}")


def assign_release_splits(layers: Layers, tasks: list[str]) -> pl.DataFrame:
    """Join the gold examples of the tasks with the split assignment of splits.py and check
    that the release cannot leak test examples into training.

    Refuses a pair without a split, a gold split that differs from splits.parquet (gold
    exported before the last pairing), a pair or author in two splits, empty texts, and a
    source or reference text that occurs in test and in train or validation.

    Args:
        layers: Data layers holding gold/benchmark/examples.parquet and
            silver/pairs/splits.parquet.
        tasks: Benchmark tasks to release.

    Returns:
        The examples with their split, author key and texts.
    """
    examples = pl.read_parquet(
        layers.gold / "benchmark" / "examples.parquet", columns=list(EXAMPLE_COLUMNS)
    ).filter(pl.col("task").is_in(tasks))
    assignments = pl.read_parquet(
        layers.pairs / "splits.parquet", columns=["pair_id", "author_key", "split"]
    ).rename({"split": "assigned_split"})
    duplicated = assignments.filter(pl.col("pair_id").is_duplicated())
    if duplicated.height:
        raise ValueError(f"splits.parquet assigns {duplicated.height} rows to repeated pair ids")
    joined = examples.join(assignments, on="pair_id", how="left")
    refuse_ids(joined.filter(pl.col("assigned_split").is_null()), "Examples without a split")
    refuse_ids(
        joined.filter(pl.col("split") != pl.col("assigned_split")),
        "Gold split differs from silver/pairs/splits.parquet; rerun ukrscisumm gold",
    )
    mixed = (
        joined.group_by("author_key")
        .agg(pl.col("split").n_unique())
        .filter(pl.col("split") > 1)
        .select("author_key")
    )
    refuse_ids(joined.join(mixed, on="author_key", how="semi"), "Authors in several splits")
    refuse_ids(
        joined.filter(
            pl.any_horizontal(
                pl.col(name).is_null() | (pl.col(name).str.strip_chars() == "")
                for name in ("source_text", "target_text")
            )
        ),
        "Examples with an empty source or reference",
    )
    test = joined.filter(pl.col("split") == "test")
    training = joined.filter(pl.col("split") != "test")
    for column in ("source_text", "target_text"):
        shared = test.join(training.select(column), on=column, how="semi")
        refuse_ids(shared, f"Test examples whose {column} also occurs in train or validation")
    return joined


def count_examples(kept: pl.DataFrame, excluded: pl.DataFrame, tasks: list[str]) -> dict:
    """Count kept and excluded examples per split and task.

    Args:
        kept: Released examples.
        excluded: Examples over the length limit.
        tasks: Released tasks.

    Returns:
        Split, then task, mapped to `kept` and `excluded` counts, zeros included.
    """
    counts = {split: {task: {"kept": 0, "excluded": 0} for task in tasks} for split in SPLITS}
    for name, frame in (("kept", kept), ("excluded", excluded)):
        for split, task, number in frame.group_by("split", "task").len().iter_rows():
            counts[split][task][name] = number
    return counts


def reference_length_quantiles(
    train: pl.DataFrame, tasks: list[str], count_tokens: TokenCounter
) -> dict[str, dict[str, int]]:
    """Describe reference token lengths of the train split, the basis for max_new_tokens.

    Args:
        train: Released train examples.
        tasks: Released tasks.
        count_tokens: Token counter of the model tokenizer.

    Returns:
        Per task the number of examples, quantiles `p50`, `p90`, `p95`, `p99` and `max`;
        zeros for a task without examples.
    """
    lengths = train.select(
        "task",
        reference_tokens=pl.Series(count_tokens(train["target_text"].to_list()), dtype=pl.Int64),
    )
    summary = {}
    for task in tasks:
        values = lengths.filter(pl.col("task") == task)["reference_tokens"]
        summary[task] = {"examples": values.len()} | {
            f"p{round(quantile * 100)}": int(values.quantile(quantile, "nearest") or 0)
            for quantile in QUANTILES
        }
        summary[task]["max"] = max(values.to_list(), default=0)
    return summary


def build_dataset_release(
    root: Path,
    version: str,
    tasks: list[str],
    max_source_tokens: int,
    max_sequence_tokens: int,
    prompt_version: str,
    output_dir: Path,
    count_tokens: TokenCounter,
    count_sequence_tokens: SequenceCounter,
    tokenizer_identity: dict[str, str | None],
) -> dict[str, object]:
    """Freeze train, validation and test files of the gold benchmark from the existing split
    assignment, never recomputing it.

    Joins the gold examples of the tasks with silver/pairs/splits.parquet (written by
    ukrscisumm.splits), runs the leakage checks of assign_release_splits, drops examples whose
    source exceeds max_source_tokens in every split alike, drops train and validation examples
    whose formatted prompt and summary exceed max_sequence_tokens, which training would
    reject, and writes train.jsonl and
    validation.jsonl in the training dataset contract, test/requests.jsonl in the summarize
    request format, test/references.jsonl and manifest.json, each sorted by example id. The
    files are written into a temporary directory renamed at the end; an existing output
    directory is refused.

    Args:
        root: Data root.
        version: Release version, recorded by training as dataset_version.
        tasks: Benchmark tasks to release.
        max_source_tokens: Largest source length in model tokens.
        max_sequence_tokens: Training max_seq_length, the largest formatted prompt and
            summary length of a train or validation example.
        prompt_version: Training prompt version used to format train and validation examples.
        output_dir: New release directory.
        count_tokens: Token counter of the model tokenizer.
        count_sequence_tokens: Counter of formatted training sequence tokens.
        tokenizer_identity: Model id and revision of the tokenizer.

    Returns:
        The manifest.
    """
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown or not tasks:
        raise ValueError(f"Tasks must be a nonempty subset of {TASKS}, got unknown {unknown}")
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; a release is frozen, choose a new version")
    layers = Layers(root)
    examples = assign_release_splits(layers, tasks)
    examples = examples.with_columns(
        source_tokens=pl.Series(count_tokens(examples["source_text"].to_list()), dtype=pl.Int64)
    ).sort("example_id")
    fits_source = pl.col("source_tokens") <= max_source_tokens
    is_training = pl.col("split") != "test"
    candidates = examples.filter(fits_source & is_training)
    sequences = candidates.select(
        "example_id",
        sequence_tokens=pl.Series(
            count_sequence_tokens(
                candidates["source_text"].to_list(),
                candidates["target_text"].to_list(),
                prompt_version,
            ),
            dtype=pl.Int64,
        ),
    )
    examples = examples.join(sequences, on="example_id", how="left")
    fits_sequence = pl.col("sequence_tokens").is_null() | (
        pl.col("sequence_tokens") <= max_sequence_tokens
    )
    is_kept = fits_source & fits_sequence
    kept = examples.filter(is_kept)
    excluded = examples.filter(~is_kept)
    sequence_excluded = examples.filter(fits_source & ~fits_sequence)
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "test").mkdir(parents=True)
    for name, split in ((TRAIN_FILE, "train"), (VALIDATION_FILE, "validation")):
        kept.filter(pl.col("split") == split).select(
            source="source_text",
            summary="target_text",
            example_id="example_id",
            document_id="pair_id",
            task="task",
        ).write_ndjson(staging / name)
    test = kept.filter(pl.col("split") == "test")
    test.select(id="example_id", text="source_text").write_ndjson(staging / REQUESTS_FILE)
    test.select(
        id="example_id", task="task", group_id="pair_id", summary="target_text"
    ).write_ndjson(staging / REFERENCES_FILE)
    files = {
        name: file_sha256(staging / name)
        for name in (TRAIN_FILE, VALIDATION_FILE, REQUESTS_FILE, REFERENCES_FILE)
    }
    pairing = load_settings().pairing
    test_authors = load_test_authors(layers.test_authors)
    manifest: dict[str, object] = {
        "version": version,
        "created_at": utc_timestamp(),
        "code": collect_code_revision(),
        "sources": {
            "gold_manifest": file_digest(layers.gold / "benchmark" / "manifest.json"),
            "splits": file_digest(layers.pairs / "splits.parquet"),
            "test_authors": file_digest(layers.test_authors),
        },
        "split_settings": {
            "split_seed": pairing.split_seed,
            "train_share": pairing.train_share,
            "validation_share": pairing.validation_share,
            "is_published": test_authors.is_published,
            "frozen_test_authors": len(test_authors.authors),
        },
        "tasks": tasks,
        "length_limit": {
            "max_source_tokens": max_source_tokens,
            "max_sequence_tokens": max_sequence_tokens,
            "prompt_version": prompt_version,
            "tokenizer": tokenizer_identity,
        },
        "counts": count_examples(kept, excluded, tasks),
        "excluded_ids": {
            split: excluded.filter(pl.col("split") == split)["example_id"].to_list()
            for split in SPLITS
        },
        "sequence_excluded_ids": {
            split: sequence_excluded.filter(pl.col("split") == split)["example_id"].to_list()
            for split in SPLITS
        },
        "train_reference_tokens": reference_length_quantiles(
            kept.filter(pl.col("split") == "train"), tasks, count_tokens
        ),
        "files": files,
        "test_hash": compute_test_hash(files[REQUESTS_FILE], files[REFERENCES_FILE]),
    }
    save_json(staging / MANIFEST_FILE, manifest)
    staging.rename(output_dir)
    logger.info(
        "release %s: %s kept, %d excluded over %d source tokens, %d over %d sequence tokens",
        version,
        dict(kept.group_by("split").len().iter_rows()),
        excluded.height - sequence_excluded.height,
        max_source_tokens,
        sequence_excluded.height,
        max_sequence_tokens,
    )
    return manifest


def add_sequence_tokens(
    examples: pl.DataFrame, prompt_version: str, count_sequence_tokens: SequenceCounter
) -> pl.DataFrame:
    """Add the training sequence length of every example of a release file.

    Args:
        examples: Train or validation examples with source and summary columns.
        prompt_version: Training prompt version used to format examples.
        count_sequence_tokens: Counter of formatted training sequence tokens.

    Returns:
        The examples with a sequence_tokens column.
    """
    tokens = [
        length
        for batch in examples.iter_slices(TOKEN_BATCH_SIZE)
        for length in count_sequence_tokens(
            batch["source"].to_list(), batch["summary"].to_list(), prompt_version
        )
    ]
    return examples.with_columns(sequence_tokens=pl.Series(tokens, dtype=pl.Int64))


def write_examples_within_length(
    release_dir: Path,
    output_dir: Path,
    prompt_version: str,
    count_sequence_tokens: SequenceCounter,
    max_sequence_tokens: int,
) -> dict[str, dict[str, object]]:
    """Copy the train and validation examples that fit a shorter training sequence length, in
    release order, for a method that cannot train on the longest ones. The test split is
    not affected.

    Args:
        release_dir: Dataset release directory.
        output_dir: Destination directory, created if needed.
        prompt_version: Training prompt version used to format examples.
        count_sequence_tokens: Counter of formatted training sequence tokens.
        max_sequence_tokens: Training max_seq_length.

    Returns:
        Per file name the number of kept examples and the ids of excluded ones.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict[str, object]] = {}
    for name in (TRAIN_FILE, VALIDATION_FILE):
        examples = add_sequence_tokens(
            pl.read_ndjson(release_dir / name), prompt_version, count_sequence_tokens
        )
        kept = examples.filter(pl.col("sequence_tokens") <= max_sequence_tokens)
        excluded = examples.filter(pl.col("sequence_tokens") > max_sequence_tokens)
        kept.drop("sequence_tokens").write_ndjson(output_dir / name)
        report[name] = {"kept": kept.height, "excluded_ids": excluded["example_id"].to_list()}
    save_json(
        output_dir / "length_limit.json", {"max_sequence_tokens": max_sequence_tokens, **report}
    )
    return report


def write_longest_examples(
    release_dir: Path,
    output_dir: Path,
    prompt_version: str,
    count_sequence_tokens: SequenceCounter,
    train_count: int,
    validation_count: int,
) -> dict[str, dict[str, int]]:
    """Copy the train and validation examples with the most training sequence tokens, the
    worst case for GPU memory, into files of the same names for a training smoke test.

    Args:
        release_dir: Dataset release directory.
        output_dir: Destination directory, created if needed.
        prompt_version: Training prompt version used to format examples.
        count_sequence_tokens: Counter of formatted training sequence tokens.
        train_count: Number of train examples.
        validation_count: Number of validation examples.

    Returns:
        Per file name the sequence tokens of every copied example id, longest first.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = {}
    for name, count in ((TRAIN_FILE, train_count), (VALIDATION_FILE, validation_count)):
        longest = (
            add_sequence_tokens(
                pl.read_ndjson(release_dir / name), prompt_version, count_sequence_tokens
            )
            .sort("sequence_tokens", "example_id", descending=[True, False])
            .head(count)
        )
        longest.drop("sequence_tokens").write_ndjson(output_dir / name)
        selected[name] = dict(longest.select("example_id", "sequence_tokens").iter_rows())
    return selected


def load_test_split(release_dir: Path) -> EvaluationSplit:
    """Read the test split of a release after verifying its files against the manifest.

    Refuses changed files, ids missing on either side, and requests that are not text
    sections.

    Args:
        release_dir: Release directory written by build_dataset_release.

    Returns:
        The version, test hash, source texts and references.
    """
    manifest = load_json(release_dir / MANIFEST_FILE)
    for name in (REQUESTS_FILE, REFERENCES_FILE):
        if file_sha256(release_dir / name) != manifest["files"][name]:
            raise ValueError(f"{release_dir / name} differs from the release manifest")
    requests = load_requests(release_dir / REQUESTS_FILE)
    texts = {request.id: request.text for request in requests if isinstance(request, TextSection)}
    if len(texts) != len(requests):
        raise ValueError(f"{release_dir / REQUESTS_FILE} holds requests that are not text")
    references = [
        ReferenceRecord.model_validate_json(line)
        for line in (release_dir / REFERENCES_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [reference.id for reference in references] != list(texts):
        raise ValueError(f"Requests and references of {release_dir} differ in ids or order")
    return EvaluationSplit(manifest["version"], manifest["test_hash"], texts, references)
