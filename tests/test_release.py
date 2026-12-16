import json
from pathlib import Path

import polars as pl
import pytest

from ukrscisumm import splits as splits_module
from ukrscisumm.pipeline import Layers
from ukrscisumm.release import (
    MANIFEST_FILE,
    REFERENCES_FILE,
    REQUESTS_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
    build_dataset_release,
    load_test_split,
    write_examples_within_length,
    write_longest_examples,
)
from ukrscisumm.settings import load_settings
from ukrscisumm.splits import TestAuthors, assign_split, build_splits, write_splits
from ukrscisumm.training.data import TrainingExample

NO_SINGLES = pl.DataFrame(schema={"pair_id": pl.String, "dissertation": pl.String})
TOKENIZER = {"model_id": "fake-tokenizer", "revision": None}
PROMPT_VERSION = "example-uk-section-summary-v1"


def count_words(texts: list[str]) -> list[int]:
    return [len(text.split()) for text in texts]


def count_sequence_words(
    sources: list[str], summaries: list[str], prompt_version: str
) -> list[int]:
    assert prompt_version == PROMPT_VERSION
    return [
        len(source.split()) + len(summary.split()) for source, summary in zip(sources, summaries)
    ]


def author_in(split: str, taken: set[str]) -> str:
    settings = load_settings().pairing
    return next(
        author
        for author in (f"автор{number}|аб" for number in range(1000))
        if author not in taken and assign_split(author, settings, TestAuthors()) == split
    )


def build_root(root: Path) -> dict[str, str]:
    """Write gold examples and splits.parquet for a train, a validation and a frozen test
    author, whose hash would put them into train."""
    train = author_in("train", set())
    validation = author_in("validation", {train})
    frozen = author_in("train", {train, validation})
    authors = [train, validation, frozen]
    pairs = pl.DataFrame(
        {
            "pair_id": ["p-0", "p-1", "p-2"],
            "dissertation": ["d-0", "d-1", "d-2"],
            "autoreferat": ["a-0", "a-1", "a-2"],
            "decision": ["accepted"] * 3,
        }
    )
    documents = pl.DataFrame({"doc_id": ["d-0", "d-1", "d-2"], "author_key": authors})
    assignment = build_splits(pairs, NO_SINGLES, documents, TestAuthors(authors=[frozen]))
    layers = Layers(root)
    layers.test_authors.write_text("is_published = false\nauthors = []\n", encoding="utf-8")
    write_splits(layers, assignment)
    examples = pl.DataFrame(
        [
            {
                "example_id": f"e-{pair_id}-{task}",
                "pair_id": pair_id,
                "task": task,
                "source_text": f"Розділ {pair_id} {task} описує метод оцінювання ґрунтів",
                "target_text": f"Підсумок {pair_id} {task}",
                "compression_ratio": 2.0,
            }
            for pair_id in ("p-0", "p-1", "p-2")
            for task in ("chapter_summary", "conclusions")
        ]
    ).join(assignment.select("pair_id", "split"), on="pair_id")
    (layers.gold / "benchmark").mkdir(parents=True)
    examples.write_parquet(layers.gold / "benchmark" / "examples.parquet")
    (layers.gold / "benchmark" / "manifest.json").write_text("{}", encoding="utf-8")
    return dict(assignment.select("pair_id", "split").iter_rows())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def release(root: Path, output_dir: Path, **options: object) -> dict:
    arguments: dict = {
        "root": root,
        "version": "v-test",
        "tasks": ["chapter_summary", "conclusions"],
        "max_source_tokens": 100,
        "max_sequence_tokens": 1000,
        "prompt_version": PROMPT_VERSION,
        "output_dir": output_dir,
        "count_tokens": count_words,
        "count_sequence_tokens": count_sequence_words,
        "tokenizer_identity": TOKENIZER,
    } | options
    return build_dataset_release(**arguments)


def rewrite_gold(root: Path, change: pl.Expr, column: str) -> None:
    path = Layers(root).gold / "benchmark" / "examples.parquet"
    pl.read_parquet(path).with_columns(change.alias(column)).write_parquet(path)


def test_release_takes_the_three_splits_from_splits_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assigned = build_root(tmp_path)
    assert assigned == {"p-0": "train", "p-1": "validation", "p-2": "test"}

    def reject(*arguments: object) -> str:
        raise AssertionError("the release must not assign splits")

    monkeypatch.setattr(splits_module, "assign_split", reject)
    manifest = release(tmp_path, tmp_path / "release")

    train = read_jsonl(tmp_path / "release" / TRAIN_FILE)
    validation = read_jsonl(tmp_path / "release" / VALIDATION_FILE)
    requests = read_jsonl(tmp_path / "release" / REQUESTS_FILE)
    references = read_jsonl(tmp_path / "release" / REFERENCES_FILE)
    assert {row["document_id"] for row in train} == {"p-0"}
    assert {row["document_id"] for row in validation} == {"p-1"}
    assert {row["group_id"] for row in references} == {"p-2"}
    assert [row["id"] for row in requests] == sorted(row["id"] for row in requests)
    assert [row["id"] for row in requests] == [row["id"] for row in references]
    assert all(set(row) == {"id", "text"} for row in requests)
    for row in train + validation:
        TrainingExample(row["source"], row["summary"], row["example_id"], row["document_id"])
    assert manifest["split_settings"]["frozen_test_authors"] == 0
    assert manifest["counts"]["test"]["conclusions"] == {"kept": 1, "excluded": 0}
    assert sorted(path.name for path in (tmp_path / "release").iterdir()) == [
        MANIFEST_FILE,
        "test",
        TRAIN_FILE,
        VALIDATION_FILE,
    ]
    split = load_test_split(tmp_path / "release")
    assert split.version == "v-test"
    assert split.test_hash == manifest["test_hash"]
    assert [reference.id for reference in split.references] == list(split.requests)


def test_length_limit_applies_to_every_split_and_quantiles_use_train_only(
    tmp_path: Path,
) -> None:
    build_root(tmp_path)
    rewrite_gold(
        tmp_path,
        pl.when(pl.col("split") == "test")
        .then(pl.lit("Дуже довгий еталонний підсумок тестового прикладу з багатьма словами"))
        .otherwise(pl.col("target_text")),
        "target_text",
    )
    rewrite_gold(
        tmp_path,
        pl.when(pl.col("task") == "conclusions")
        .then(pl.col("source_text") + " " + "слово " * 50)
        .otherwise(pl.col("source_text")),
        "source_text",
    )
    manifest = release(tmp_path, tmp_path / "release", max_source_tokens=20)
    for split in ("train", "validation", "test"):
        assert manifest["counts"][split]["conclusions"] == {"kept": 0, "excluded": 1}
        assert manifest["counts"][split]["chapter_summary"] == {"kept": 1, "excluded": 0}
    assert manifest["excluded_ids"]["test"] == ["e-p-2-conclusions"]
    assert manifest["train_reference_tokens"]["chapter_summary"]["max"] == 3
    assert manifest["train_reference_tokens"]["conclusions"] == {
        "examples": 0,
        "p50": 0,
        "p90": 0,
        "p95": 0,
        "p99": 0,
        "max": 0,
    }


def test_sequence_limit_drops_long_training_examples_but_never_test(tmp_path: Path) -> None:
    build_root(tmp_path)
    rewrite_gold(
        tmp_path,
        pl.when(pl.col("task") == "chapter_summary")
        .then(pl.col("target_text") + " " + "підсумок " * 30)
        .otherwise(pl.col("target_text")),
        "target_text",
    )
    manifest = release(tmp_path, tmp_path / "release", max_sequence_tokens=20)
    for split in ("train", "validation"):
        assert manifest["counts"][split]["chapter_summary"] == {"kept": 0, "excluded": 1}
        assert manifest["counts"][split]["conclusions"] == {"kept": 1, "excluded": 0}
    assert manifest["counts"]["test"]["chapter_summary"] == {"kept": 1, "excluded": 0}
    assert manifest["sequence_excluded_ids"] == {
        "train": ["e-p-0-chapter_summary"],
        "validation": ["e-p-1-chapter_summary"],
        "test": [],
    }
    assert manifest["length_limit"]["max_sequence_tokens"] == 20
    assert manifest["length_limit"]["prompt_version"] == PROMPT_VERSION
    train = read_jsonl(tmp_path / "release" / TRAIN_FILE)
    assert [row["example_id"] for row in train] == ["e-p-0-conclusions"]


def test_gold_split_that_differs_from_splits_parquet_is_refused(tmp_path: Path) -> None:
    build_root(tmp_path)
    rewrite_gold(
        tmp_path,
        pl.when(pl.col("pair_id") == "p-2").then(pl.lit("train")).otherwise(pl.col("split")),
        "split",
    )
    with pytest.raises(ValueError, match="Gold split differs"):
        release(tmp_path, tmp_path / "release")


def test_example_without_a_split_is_refused(tmp_path: Path) -> None:
    build_root(tmp_path)
    path = Layers(tmp_path).pairs / "splits.parquet"
    pl.read_parquet(path).filter(pl.col("pair_id") != "p-1").write_parquet(path)
    with pytest.raises(ValueError, match="without a split"):
        release(tmp_path, tmp_path / "release")


@pytest.mark.parametrize("column", ["source_text", "target_text"])
def test_test_text_shared_with_training_is_refused(tmp_path: Path, column: str) -> None:
    build_root(tmp_path)
    rewrite_gold(
        tmp_path,
        pl.when(pl.col("example_id") == "e-p-2-conclusions")
        .then(pl.lit("Спільний текст"))
        .when(pl.col("example_id") == "e-p-0-conclusions")
        .then(pl.lit("Спільний текст"))
        .otherwise(pl.col(column)),
        column,
    )
    with pytest.raises(ValueError, match=f"{column} also occurs in train or validation"):
        release(tmp_path, tmp_path / "release")


def test_author_in_two_splits_is_refused(tmp_path: Path) -> None:
    build_root(tmp_path)
    path = Layers(tmp_path).pairs / "splits.parquet"
    assignment = pl.read_parquet(path)
    shared_author = assignment.filter(pl.col("pair_id") == "p-0")["author_key"][0]
    assignment.with_columns(
        author_key=pl.when(pl.col("pair_id") == "p-2")
        .then(pl.lit(shared_author))
        .otherwise(pl.col("author_key"))
    ).write_parquet(path)
    with pytest.raises(ValueError, match="Authors in several splits"):
        release(tmp_path, tmp_path / "release")


def test_existing_release_and_unknown_task_are_refused(tmp_path: Path) -> None:
    build_root(tmp_path)
    with pytest.raises(ValueError, match="Tasks must be"):
        release(tmp_path, tmp_path / "release", tasks=["abstract"])
    release(tmp_path, tmp_path / "release")
    with pytest.raises(FileExistsError, match="frozen"):
        release(tmp_path, tmp_path / "release")


def test_changed_test_file_is_refused_when_loading(tmp_path: Path) -> None:
    build_root(tmp_path)
    release(tmp_path, tmp_path / "release")
    path = tmp_path / "release" / REFERENCES_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("Підсумок", "Інше"), "utf-8")
    with pytest.raises(ValueError, match="differs from the release manifest"):
        load_test_split(tmp_path / "release")


def test_longest_examples_are_ranked_by_sequence_tokens(tmp_path: Path) -> None:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    rows = [
        {"example_id": "e-characters", "source": "Найдовшеслововсьогоприкладу", "summary": "Так"},
        {"example_id": "e-tokens", "source": "а б в г ґ д", "summary": "е є ж"},
        {"example_id": "e-short", "source": "а", "summary": "б"},
    ]
    for name in (TRAIN_FILE, VALIDATION_FILE):
        (release_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    selected = write_longest_examples(
        release_dir, tmp_path / "smoke", PROMPT_VERSION, count_sequence_words, 2, 1
    )
    assert list(selected[TRAIN_FILE])[0] == "e-tokens"
    assert len(selected[TRAIN_FILE]) == 2
    assert read_jsonl(tmp_path / "smoke" / VALIDATION_FILE) == [rows[1]]


def test_length_limit_keeps_release_order_and_reports_excluded_ids(tmp_path: Path) -> None:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    rows = [
        {"example_id": "e-2", "source": "а б", "summary": "в"},
        {"example_id": "e-long", "source": " ".join("абвгґдеєжз"), "summary": "и"},
        {"example_id": "e-1", "source": "а", "summary": "б"},
    ]
    for name in (TRAIN_FILE, VALIDATION_FILE):
        (release_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    limit = count_sequence_words(["а б"], ["в"], PROMPT_VERSION)[0]
    report = write_examples_within_length(
        release_dir, tmp_path / "limited", PROMPT_VERSION, count_sequence_words, limit
    )
    assert read_jsonl(tmp_path / "limited" / TRAIN_FILE) == [rows[0], rows[2]]
    assert report[VALIDATION_FILE] == {"kept": 2, "excluded_ids": ["e-long"]}
