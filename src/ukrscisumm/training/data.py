import hashlib
import importlib
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from ukrscisumm.summarization.prompts import section_summary_messages

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
REQUIRED_FIELDS = ("source", "summary")
RESERVED_COLUMNS = frozenset(
    {
        "prompt",
        "completion",
        "messages",
        "text",
        "input_ids",
        "labels",
        "attention_mask",
        "completion_mask",
        "assistant_masks",
        "image",
        "images",
    }
)
MAX_REPORTED_ISSUES = 20


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A prepared dissertation section paired with its reference summary.

    This is the canonical training record. Prepared datasets provide these fields as
    columns; training inserts source into the versioned task instruction and supervises
    summary as the assistant completion. Identifiers are used for diagnostics and leakage
    checks and are never added to the prompt. Additional columns are preserved but unused.

    Attributes:
        source: Original Ukrainian dissertation section text.
        summary: Reference scientific summary in Ukrainian.
        example_id: Optional stable example identifier.
        document_id: Optional source dissertation identifier.
        section_id: Optional section identifier within the source dissertation.
    """

    source: str
    summary: str
    example_id: str | None = None
    document_id: str | None = None
    section_id: str | None = None

    def __post_init__(self) -> None:
        for name in REQUIRED_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("example_id", "document_id", "section_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string when provided")


EXAMPLE_FIELDS = tuple(field.name for field in fields(TrainingExample))


@dataclass(frozen=True, slots=True)
class SequenceIssue:
    """A tokenized example that cannot be trained without changing its target.

    Attributes:
        example: Example identifier, or the zero-based row index when none is available.
        input_tokens: Masked prompt tokens, including chat formatting.
        target_tokens: Supervised completion tokens, including the end-of-turn marker.
        reason: Why the example was rejected.
    """

    example: str
    input_tokens: int
    target_tokens: int
    reason: str


class DatasetValidationError(ValueError):
    """Training data violating the dataset contract or the sequence budget.

    Attributes:
        issues: Rejected tokenized examples with token counts, when applicable.

    Args:
        message: Failure summary without source text.
        issues: All rejected tokenized examples.
    """

    def __init__(self, message: str, issues: tuple[SequenceIssue, ...] = ()) -> None:
        super().__init__(message)
        self.issues = issues


@dataclass(frozen=True, slots=True)
class SplitSummary:
    """Reproducibility statistics of one prepared dataset split.

    Streaming splits are validated lazily, so their statistics remain unknown.

    Attributes:
        rows: Number of examples, or None for streaming datasets.
        content_sha256: SHA-256 of canonical fields in row order, or None when streaming.
        max_tokens: Longest formatted sequence, or None when streaming.
        target_tokens: Total supervised tokens, or None when streaming.
    """

    rows: int | None = None
    content_sha256: str | None = None
    max_tokens: int | None = None
    target_tokens: int | None = None


def create_dataset(examples: Iterable[TrainingExample]) -> Any:
    """Build an in-memory Hugging Face dataset following the canonical schema.

    Args:
        examples: Validated canonical training records.

    Returns:
        A datasets.Dataset with string columns for every canonical field.
    """
    datasets = importlib.import_module("datasets")
    features = datasets.Features(
        {name: datasets.Value("string") for name in EXAMPLE_FIELDS}
    )
    return datasets.Dataset.from_list(
        [asdict(example) for example in examples], features=features
    )


def is_map_style(dataset: Any) -> bool:
    """Return whether a dataset supports random access and a known length.

    Args:
        dataset: A Hugging Face Dataset or IterableDataset.

    Returns:
        True for datasets.Dataset, False for streaming datasets.
    """
    return isinstance(dataset, importlib.import_module("datasets").Dataset)


def _describe(record: Mapping[str, Any], index: int) -> str:
    example_id = record.get("example_id")
    return str(example_id) if example_id is not None else f"row {index}"


def format_record(
    record: Mapping[str, Any], index: int, prompt_version: str
) -> dict[str, list[dict[str, str]]]:
    """Validate one canonical record and convert it to a conversational TRL example.

    Args:
        record: Dataset row with canonical fields and optional extra columns.
        index: Zero-based row position used when the record has no example_id.
        prompt_version: Explicit task instruction template version.

    Returns:
        TRL prompt and completion message lists with plain string content.
    """
    values: dict[str, Any] = {name: record.get(name) for name in EXAMPLE_FIELDS}
    try:
        example = TrainingExample(**values)
    except ValueError as error:
        raise DatasetValidationError(
            f"Invalid training record {_describe(record, index)}: {error}"
        ) from error
    prompt = section_summary_messages(example.source, prompt_version)
    return {
        "prompt": [
            {"role": message.role, "content": message.content} for message in prompt
        ],
        "completion": [{"role": "assistant", "content": example.summary}],
    }


def prepare_split(dataset: Any, prompt_version: str) -> Any:
    """Validate canonical records and format them as TRL prompt-completion examples.

    Map-style datasets are validated completely before returning. Streaming datasets are
    validated lazily, so an invalid record fails the run when it is reached.

    Args:
        dataset: A Hugging Face Dataset or IterableDataset with canonical columns.
        prompt_version: Explicit task instruction template version.

    Returns:
        The formatted dataset retaining identifier and extra columns.
    """
    columns = dataset.column_names
    if columns is not None:
        missing = [name for name in REQUIRED_FIELDS if name not in columns]
        if missing:
            raise DatasetValidationError(
                f"Dataset is missing required columns {missing}"
            )
        reserved = sorted(RESERVED_COLUMNS & set(columns))
        if reserved:
            raise DatasetValidationError(
                f"Dataset contains reserved trainer columns {reserved}; supply the "
                "canonical source and summary columns instead"
            )
    return dataset.map(
        format_record,
        with_indices=True,
        fn_kwargs={"prompt_version": prompt_version},
        remove_columns=list(REQUIRED_FIELDS),
    )


def hash_records(dataset: Any) -> str:
    """Hash the canonical fields of a map-style dataset in row order.

    Args:
        dataset: A datasets.Dataset with canonical columns.

    Returns:
        A hexadecimal SHA-256 digest identifying the exact split content.
    """
    digest = hashlib.sha256()
    columns = [name for name in EXAMPLE_FIELDS if name in dataset.column_names]
    for batch in dataset.select_columns(columns).iter(batch_size=1000):
        for values in zip(*(batch[name] for name in columns)):
            digest.update(
                json.dumps(dict(zip(columns, values)), ensure_ascii=False).encode()
            )
            digest.update(b"\n")
    return digest.hexdigest()


def _column_values(dataset: Any, name: str) -> set[str]:
    if name not in dataset.column_names:
        return set()
    return {value for value in dataset[name] if value is not None}


def _source_hashes(dataset: Any) -> set[str]:
    if "source" not in dataset.column_names:
        return set()
    return {
        hashlib.sha256(source.encode()).hexdigest()
        for batch in dataset.select_columns(["source"]).iter(batch_size=1000)
        for source in batch["source"]
        if isinstance(source, str)
    }


def check_split_separation(train_dataset: Any, eval_dataset: Any) -> None:
    """Reject examples shared by training and validation and warn about shared documents.

    Shared example_id values and identical source sections are errors, regardless of
    identifiers. Shared document_id values only warn, because document-level grouping
    is a dataset preparation decision. Streaming splits are not scanned because that
    would consume their iterators.

    Args:
        train_dataset: Training split in the canonical schema.
        eval_dataset: Validation split in the canonical schema.
    """
    if train_dataset is eval_dataset:
        raise DatasetValidationError("Training and validation datasets must differ")
    if not is_map_style(train_dataset) or not is_map_style(eval_dataset):
        logger.info("Skipping split overlap checks for streaming datasets")
        return
    shared_examples = sorted(
        _column_values(train_dataset, "example_id")
        & _column_values(eval_dataset, "example_id")
    )
    if shared_examples:
        raise DatasetValidationError(
            f"{len(shared_examples)} example_id values occur in both training and "
            f"validation splits: {shared_examples[:MAX_REPORTED_ISSUES]}"
        )
    shared_sources = _source_hashes(train_dataset) & _source_hashes(eval_dataset)
    if shared_sources:
        raise DatasetValidationError(
            f"{len(shared_sources)} identical source sections occur in both training "
            "and validation splits; keep each section in one split"
        )
    shared_documents = sorted(
        _column_values(train_dataset, "document_id")
        & _column_values(eval_dataset, "document_id")
    )
    if shared_documents:
        logger.warning(
            "%d document_id values occur in both splits; validation may leak "
            "document-specific information: %s",
            len(shared_documents),
            shared_documents[:MAX_REPORTED_ISSUES],
        )


def find_sequence_issue(
    record: Mapping[str, Any], index: int, max_seq_length: int
) -> SequenceIssue | None:
    """Check one tokenized example against the supervised sequence budget.

    Args:
        record: Tokenized example with input_ids and labels using -100 for masked tokens.
        index: Zero-based row position used when the record has no example_id.
        max_seq_length: Maximum formatted prompt and completion tokens.

    Returns:
        The rejection details, or None when the example is trainable unchanged.
    """
    target_tokens = sum(1 for label in record["labels"] if label != IGNORE_INDEX)
    input_tokens = len(record["input_ids"]) - target_tokens
    if target_tokens == 0:
        reason = "no supervised completion tokens"
    elif input_tokens + target_tokens > max_seq_length:
        reason = f"exceeds max_seq_length={max_seq_length}"
    else:
        return None
    return SequenceIssue(_describe(record, index), input_tokens, target_tokens, reason)


def _report(split: str, issues: list[SequenceIssue]) -> str:
    listed = "; ".join(
        f"{issue.example}: input_tokens={issue.input_tokens} "
        f"target_tokens={issue.target_tokens} ({issue.reason})"
        for issue in issues[:MAX_REPORTED_ISSUES]
    )
    remainder = len(issues) - MAX_REPORTED_ISSUES
    return (
        f"{len(issues)} {split} examples cannot be trained without truncation or a "
        f"missing target. Shorten or split them during dataset preparation. {listed}"
        + (f"; and {remainder} more" if remainder > 0 else "")
    )


def validate_sequences(
    records: Iterable[Mapping[str, Any]], max_seq_length: int, split: str
) -> tuple[int, int]:
    """Validate tokenized examples eagerly, reporting every rejected identifier.

    Args:
        records: Tokenized examples with input_ids, labels, and optional example_id.
        max_seq_length: Maximum formatted prompt and completion tokens.
        split: Split name used in the error report.

    Returns:
        The longest sequence length and the total number of supervised tokens.
    """
    issues: list[SequenceIssue] = []
    max_tokens = target_tokens = 0
    for index, record in enumerate(records):
        issue = find_sequence_issue(record, index, max_seq_length)
        if issue is not None:
            issues.append(issue)
            continue
        max_tokens = max(max_tokens, len(record["input_ids"]))
        target_tokens += sum(1 for label in record["labels"] if label != IGNORE_INDEX)
    if issues:
        raise DatasetValidationError(_report(split, issues), tuple(issues))
    return max_tokens, target_tokens


def check_sequence(
    record: Mapping[str, Any], index: int, max_seq_length: int, split: str
) -> dict[str, object]:
    """Reject one streamed tokenized example that does not fit the sequence budget.

    Args:
        record: Tokenized example with input_ids and labels.
        index: Zero-based stream position used when the record has no example_id.
        max_seq_length: Maximum formatted prompt and completion tokens.
        split: Split name used in the error report.

    Returns:
        An empty update that leaves a valid example unchanged.
    """
    issue = find_sequence_issue(record, index, max_seq_length)
    if issue is not None:
        raise DatasetValidationError(_report(split, [issue]), (issue,))
    return {}


def validate_prepared_split(
    raw_dataset: Any, prepared_dataset: Any, max_seq_length: int, split: str
) -> tuple[Any, SplitSummary]:
    """Validate a TRL-tokenized split without modifying any example.

    Map-style splits are scanned immediately and summarized. Streaming splits receive a
    lazy check that fails training at the first invalid example.

    Args:
        raw_dataset: Canonical split supplied by the caller, used for the content hash.
        prepared_dataset: Tokenized split produced by the trainer.
        max_seq_length: Maximum formatted prompt and completion tokens.
        split: Split name used in reports.

    Returns:
        The split to train on and its reproducibility statistics.
    """
    if not is_map_style(prepared_dataset):
        checked = prepared_dataset.map(
            check_sequence,
            with_indices=True,
            fn_kwargs={"max_seq_length": max_seq_length, "split": split},
        )
        return checked, SplitSummary()
    columns = [
        name
        for name in ("input_ids", "labels", "example_id")
        if name in prepared_dataset.column_names
    ]
    max_tokens, target_tokens = validate_sequences(
        prepared_dataset.select_columns(columns), max_seq_length, split
    )
    summary = SplitSummary(
        rows=len(prepared_dataset),
        content_sha256=hash_records(raw_dataset),
        max_tokens=max_tokens,
        target_tokens=target_tokens,
    )
    logger.info("Validated %s split: %s", split, summary)
    return prepared_dataset, summary
