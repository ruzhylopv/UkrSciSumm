from typing import Any

import pytest

from ukrscisumm.summarization.prompts import section_summary_template
from ukrscisumm.training import DatasetValidationError
from ukrscisumm.training.data import IGNORE_INDEX, format_record, validate_sequences

PROMPT_VERSION = "example-uk-section-summary-v1"
SOURCE = "У розділі 3 запропоновано метод {k} із точністю 94,2 %."
SUMMARY = "Запропоновано метод; точність становить 94,2 %."


def test_record_is_formatted_with_the_versioned_prompt() -> None:
    """Insert the source once, supervise the summary, and keep metadata out of prompts."""
    record = {
        "source": SOURCE,
        "summary": SUMMARY,
        "document_id": "dis-001",
        "dataset_version": "gold-v0",
    }
    formatted = format_record(record, 0, PROMPT_VERSION)
    assert formatted["completion"] == [{"role": "assistant", "content": SUMMARY}]
    (prompt,) = formatted["prompt"]
    assert prompt["role"] == "user"
    assert f"<document>\n{SOURCE}\n</document>" in prompt["content"]
    assert prompt["content"].count(SOURCE) == 1
    assert "dis-001" not in prompt["content"]
    assert "gold-v0" not in prompt["content"]
    with pytest.raises(FileNotFoundError):
        section_summary_template("missing-version")


@pytest.mark.parametrize(
    "record, message",
    [
        ({"summary": SUMMARY}, "row 4: source"),
        ({"source": SOURCE, "summary": " ", "example_id": "dis-9"}, "dis-9: summary"),
        ({"source": SOURCE, "summary": SUMMARY, "document_id": 12}, "document_id"),
    ],
)
def test_invalid_records_are_reported_with_their_identity(
    record: dict[str, Any], message: str
) -> None:
    """Reject missing prompts, empty completions, and malformed identifiers."""
    with pytest.raises(DatasetValidationError, match=message):
        format_record(record, 4, PROMPT_VERSION)


def tokenized(
    prompt_tokens: int, target_tokens: int, example_id: str | None
) -> dict[str, Any]:
    """Build a tokenized record with masked prompt and supervised target tokens."""
    return {
        "input_ids": list(range(prompt_tokens + target_tokens)),
        "labels": [IGNORE_INDEX] * prompt_tokens + list(range(target_tokens)),
        "example_id": example_id,
    }


def test_sequence_budget_rejects_instead_of_truncating() -> None:
    """Report oversized and fully masked examples with identifiers and token counts."""
    valid = [tokenized(5, 3, "a"), tokenized(2, 2, None)]
    assert validate_sequences(valid, max_seq_length=8, split="train") == (8, 5)
    invalid = [tokenized(5, 3, "ok"), tokenized(7, 4, "long"), tokenized(6, 0, None)]
    with pytest.raises(DatasetValidationError) as caught:
        validate_sequences(invalid, max_seq_length=8, split="train")
    issues = caught.value.issues
    assert [issue.example for issue in issues] == ["long", "row 2"]
    assert issues[1].reason == "no supervised completion tokens"
    assert "long: input_tokens=7 target_tokens=4" in str(caught.value)


class TestHuggingFaceDatasets:
    """Behavior that requires the optional datasets library."""

    @pytest.fixture(autouse=True)
    def datasets(self) -> Any:
        """Skip when the training extra is not installed."""
        return pytest.importorskip("datasets")

    def test_prepare_split_keeps_provenance_and_rejects_bad_columns(
        self, datasets: Any
    ) -> None:
        """Format valid rows and fail before model loading on schema violations."""
        from ukrscisumm.training.data import prepare_split

        rows = [
            {"source": SOURCE, "summary": SUMMARY, "example_id": "e1", "split": "t"}
        ]
        formatted = prepare_split(datasets.Dataset.from_list(rows), PROMPT_VERSION)
        assert set(formatted.column_names) == {
            "prompt",
            "completion",
            "example_id",
            "split",
        }
        for invalid, message in (
            ({"summary": SUMMARY}, "missing required columns"),
            ({"source": SOURCE, "summary": SUMMARY, "input_ids": [1]}, "reserved"),
        ):
            with pytest.raises(DatasetValidationError, match=message):
                prepare_split(datasets.Dataset.from_list([invalid]), PROMPT_VERSION)

    def test_streaming_records_are_validated_lazily(self, datasets: Any) -> None:
        """Avoid scanning streaming data early, but fail when an invalid row arrives."""
        from ukrscisumm.training.data import prepare_split

        rows = [
            {"source": SOURCE, "summary": SUMMARY},
            {"source": SOURCE, "summary": ""},
        ]
        stream = datasets.IterableDataset.from_generator(lambda: iter(rows))
        iterator = iter(prepare_split(stream, PROMPT_VERSION))
        assert next(iterator)["completion"][0]["content"] == SUMMARY
        with pytest.raises(DatasetValidationError, match="row 1"):
            next(iterator)

    def test_split_overlap_is_rejected_and_shared_documents_warn(
        self, datasets: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Keep training and validation splits separate."""
        from ukrscisumm.training.data import check_split_separation

        def split(source: str, example_id: str, document_id: str) -> Any:
            row = {"source": source, "summary": SUMMARY}
            row.update(example_id=example_id, document_id=document_id)
            return datasets.Dataset.from_list([row])

        train = split(SOURCE, "a", "d1")
        with pytest.raises(DatasetValidationError, match="must differ"):
            check_split_separation(train, train)
        with pytest.raises(DatasetValidationError, match="example_id"):
            check_split_separation(train, split("Інший розділ.", "a", "d2"))
        with pytest.raises(DatasetValidationError, match="identical source"):
            check_split_separation(train, split(SOURCE, "b", "d2"))
        check_split_separation(train, split("Інший розділ.", "c", "d1"))
        assert "d1" in caplog.text
