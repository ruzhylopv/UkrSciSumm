from pathlib import Path

import polars as pl
import pytest

from ukrscisumm.settings import load_settings
from ukrscisumm.splits import TestAuthors, assign_split, build_splits, load_test_authors

NO_SINGLES = pl.DataFrame(schema={"pair_id": pl.String, "dissertation": pl.String})


def pairs_of(*authors: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    pairs = pl.DataFrame(
        {
            "pair_id": [f"p-{n}" for n in range(len(authors))],
            "dissertation": [f"d-{n}" for n in range(len(authors))],
            "autoreferat": [f"a-{n}" for n in range(len(authors))],
            "decision": ["accepted"] * len(authors),
        }
    )
    documents = pl.DataFrame(
        {
            "doc_id": [f"d-{n}" for n in range(len(authors))],
            "author_key": list(authors),
        }
    )
    return pairs, documents


def test_assignment_is_deterministic_and_covers_the_three_splits() -> None:
    settings = load_settings().pairing
    frozen = TestAuthors()
    authors = [f"автор{n}|аб" for n in range(300)]
    first = [assign_split(author, settings, frozen) for author in authors]
    assert first == [assign_split(author, settings, frozen) for author in authors]
    shares = {split: first.count(split) / len(first) for split in set(first)}
    assert set(shares) == {"train", "validation", "test"}
    assert abs(shares["train"] - settings.train_share) < 0.1


def test_all_pairs_of_one_author_share_a_split() -> None:
    pairs, documents = pairs_of("мічурін|ео", "мічурін|ео", "боснюк|оп")
    splits = build_splits(pairs, NO_SINGLES, documents, TestAuthors())
    by_author = splits.group_by("author_key").agg(pl.col("split").n_unique())
    assert by_author["split"].to_list() == [1] * by_author.height


def test_only_accepted_pairs_get_a_split() -> None:
    pairs, documents = pairs_of("мічурін|ео", "боснюк|оп")
    pairs = pairs.with_columns(decision=pl.Series(["accepted", "review"]))
    assert build_splits(pairs, NO_SINGLES, documents, TestAuthors())["pair_id"].to_list() == ["p-0"]


def test_a_frozen_author_stays_in_test_when_its_pair_id_changes() -> None:
    settings = load_settings().pairing
    author = next(
        f"автор{n}|аб"
        for n in range(1000)
        if assign_split(f"автор{n}|аб", settings, TestAuthors()) == "train"
    )
    frozen = TestAuthors(authors=[author])
    for pair_number in (1, 2):
        pairs, documents = pairs_of(author)
        pairs = pairs.with_columns(pair_id=pl.lit(f"p-new{pair_number}"))
        assert build_splits(pairs, NO_SINGLES, documents, frozen)["split"].to_list() == ["test"]


def test_after_publication_the_hash_moves_nobody_into_test() -> None:
    settings = load_settings().pairing
    published = TestAuthors(is_published=True)
    authors = [f"автор{n}|аб" for n in range(300)]
    assert "test" not in {assign_split(author, settings, published) for author in authors}


def test_test_authors_are_read_from_the_file_and_a_missing_file_is_refused(
    tmp_path: Path,
) -> None:
    path = tmp_path / "test_authors.toml"
    with pytest.raises(FileNotFoundError):
        load_test_authors(path)
    path.write_text('is_published = true\nauthors = ["мічурін|ео"]\n', encoding="utf-8")
    assert load_test_authors(path) == TestAuthors(is_published=True, authors=["мічурін|ео"])


def test_a_single_dissertation_shares_the_split_of_its_authors_pair() -> None:
    pairs, documents = pairs_of("мічурін|ео", "боснюк|оп")
    documents = pl.concat(
        [documents, pl.DataFrame({"doc_id": ["d-single"], "author_key": ["мічурін|ео"]})]
    )
    singles = pl.DataFrame({"pair_id": ["s-single"], "dissertation": ["d-single"]})
    splits = build_splits(pairs, singles, documents, TestAuthors())
    by_unit = dict(splits.select("pair_id", "split").iter_rows())
    assert set(by_unit) == {"p-0", "p-1", "s-single"}
    assert by_unit["s-single"] == by_unit["p-0"]
