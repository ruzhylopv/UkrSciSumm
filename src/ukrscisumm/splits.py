import hashlib
import logging
import tomllib
from pathlib import Path

import polars as pl
from pydantic import BaseModel

from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import REPOSITORY_ROOT, PairingSettings, load_settings

logger = logging.getLogger(__name__)

TEST_AUTHORS_PATH = REPOSITORY_ROOT / "config" / "test_authors.toml"
HASH_BITS = 64


class TestAuthors(BaseModel):
    """The frozen test split, config/test_authors.toml.

    Attributes:
        is_published: Whether the test split has been published; from then on the hash never
            moves an author into test.
        authors: Folded author keys that stay in test whatever the hash says.
    """

    __test__ = False

    is_published: bool = False
    authors: list[str] = []


def load_test_authors(path: Path = TEST_AUTHORS_PATH) -> TestAuthors:
    """Read the frozen test authors.

    Args:
        path: TOML file with is_published and authors.

    Returns:
        The frozen split, empty without a file.
    """
    if not path.exists():
        return TestAuthors()
    with path.open("rb") as file:
        return TestAuthors.model_validate(tomllib.load(file))


def assign_split(author_key: str, settings: PairingSettings, frozen: TestAuthors) -> str:
    """Assign an author to train, validation or test deterministically from a hash of the folded
    author key and the seed. A frozen author is always in test; once the test split is published
    the hash puts nobody else into it, such authors go to validation.

    Args:
        author_key: Folded surname and initials.
        settings: Pairing options with the seed and the shares.
        frozen: The frozen test authors.

    Returns:
        train, validation or test.
    """
    if author_key in frozen.authors:
        return "test"
    digest = hashlib.sha256(f"{settings.split_seed}:{author_key}".encode()).digest()
    position = int.from_bytes(digest[:8]) / 2**HASH_BITS
    if position < settings.train_share:
        return "train"
    if position < settings.train_share + settings.validation_share or frozen.is_published:
        return "validation"
    return "test"


def build_splits(
    pairs: pl.DataFrame,
    singles: pl.DataFrame,
    documents: pl.DataFrame,
    frozen: TestAuthors | None = None,
) -> pl.DataFrame:
    """Assign every accepted pair and every single dissertation to a split by its author, so a
    candidate and a doctoral work of one author, which share text, never fall on both sides.

    Args:
        pairs: Pairs from build_pairs.
        singles: Single dissertations from single_dissertations, columns pair_id and dissertation.
        documents: Documents from select_documents, which know the author key.
        frozen: The frozen test authors, read from the config when omitted.

    Returns:
        Columns pair_id, author_key and split, one row per accepted pair and single dissertation.
    """
    settings = load_settings().pairing
    frozen = frozen or load_test_authors()
    keys = dict(documents.select("doc_id", "author_key").iter_rows())
    units = pl.concat(
        [
            pairs.filter(pl.col("decision") == "accepted").select(
                "pair_id", "dissertation", "autoreferat"
            ),
            singles.select("pair_id", "dissertation", autoreferat=pl.lit(None, dtype=pl.String)),
        ]
    )
    authors = [
        keys[unit["dissertation"]] or keys.get(unit["autoreferat"]) or unit["pair_id"]
        for unit in units.iter_rows(named=True)
    ]
    return pl.DataFrame(
        {
            "pair_id": units["pair_id"],
            "author_key": authors,
            "split": [assign_split(author, settings, frozen) for author in authors],
        },
        schema={"pair_id": pl.String, "author_key": pl.String, "split": pl.String},
    )


def write_splits(layers: Layers, splits: pl.DataFrame) -> None:
    """Write silver/pairs/splits.parquet and log the realized proportions, which are noisy at
    small size.

    Args:
        layers: Data layers.
        splits: Splits from build_splits.
    """
    layers.pairs.mkdir(parents=True, exist_ok=True)
    splits.write_parquet(layers.pairs / "splits.parquet")
    counts = dict(splits.group_by("split").len().iter_rows())
    logger.info("splits: %d pairs and single dissertations, %s", splits.height, counts)
