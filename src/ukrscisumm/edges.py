import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import polars as pl

from ukrscisumm.keys import are_authors_compatible, are_initials_compatible, fold_word
from ukrscisumm.models import Autoreferat, Dissertation
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, read_text
from ukrscisumm.text import (
    char_ngrams,
    containment,
    match_text,
    overlap_coefficient,
    squash,
)

logger = logging.getLogger(__name__)

CONCLUSIONS_NGRAM = 5
TITLE_NGRAM = 3
SIGNATURE_TOKENS = 3
MIN_SIGNATURE_LENGTH = 5
CHAPTER_PHRASE_WORDS = 5
SCORED_FEATURES = ("title", "author", "supervisor", "udc", "chapter_titles", "conclusions")
DOCUMENT_COLUMNS = (
    "doc_id",
    "sha256",
    "owner",
    "pages",
    "defense_year",
    "author_key",
    "author_key_pdf",
    "author_key_repository",
    "title_key",
    "title_key_pdf",
    "title_key_repository",
    "author_full",
    "supervisor_key",
    "udc_key",
    "degree_level",
    "specialty_code",
    "field",
    "council",
    "collection_path",
    "repository",
    "chapters",
    "summaries",
    "stated_chapters",
    "flagged",
)


@dataclass(frozen=True)
class Content:
    """What the content features read from one document's structure and clean text.

    Attributes:
        chapter_titles: Dissertation chapter titles, empty for an autoreferat.
        main_text: Normalized main content of an autoreferat, None for a dissertation or one
            without it.
        conclusions: Character 5-grams of the normalized conclusions, empty without conclusions.
    """

    chapter_titles: tuple[str, ...]
    main_text: str | None
    conclusions: frozenset[str]


def select_documents(catalog: pl.DataFrame) -> pl.DataFrame:
    """Choose the documents the pair step pairs: dissertations and autoreferats that passed the
    identity check, one row per document, held by its owner.

    Args:
        catalog: The silver catalog.

    Returns:
        The documents with the columns matching reads.
    """
    return (
        catalog.filter(
            pl.col("is_owner")
            & (pl.col("status") == "ok")
            & pl.col("is_identity_ok")
            & pl.col("role").is_in(["dissertation", "autoreferat"])
        )
        .unique("doc_id")
        .select("role", *DOCUMENT_COLUMNS)
        .sort("doc_id")
    )


def title_signature(title_key: str | None) -> str | None:
    """Build a key that two titles share when a title page was extracted a little differently:
    the three longest distinct words, or the whole title when it has fewer.

    Args:
        title_key: Normalized title.

    Returns:
        The signature, None without a title.
    """
    if not title_key:
        return None
    words = {word for word in title_key.split() if len(word) >= MIN_SIGNATURE_LENGTH}
    longest = sorted(words, key=lambda word: (-len(word), word))[:SIGNATURE_TOKENS]
    return "|".join(sorted(longest)) if len(longest) == SIGNATURE_TOKENS else title_key


def author_keys(documents: pl.DataFrame) -> pl.DataFrame:
    """List every author key of every document, from the title page and from the repository,
    split into the folded surname and the initials.

    Args:
        documents: Documents from select_documents.

    Returns:
        Columns doc_id, role, defense_year, surname and initials, one row per distinct key.
    """
    keys = pl.concat(
        documents.select("doc_id", "role", "defense_year", key=pl.col(column))
        for column in ("author_key_pdf", "author_key_repository")
    )
    return (
        keys.drop_nulls("key")
        .unique(["doc_id", "key"])
        .with_columns(
            surname=pl.col("key").str.split("|").list.get(0),
            initials=pl.col("key").str.split("|").list.get(1),
        )
        .drop("key")
    )


def is_within_window(first: pl.Expr, second: pl.Expr, window: int) -> pl.Expr:
    """Build the blocking condition on two defense years; a missing year passes.

    Args:
        first: Year expression of one side.
        second: Year expression of the other side.
        window: Largest allowed difference.

    Returns:
        A boolean expression.
    """
    return first.is_null() | second.is_null() | ((first - second).abs() <= window)


def build_candidates(documents: pl.DataFrame) -> pl.DataFrame:
    """Block autoreferats against dissertations. The author block joins on the folded surname,
    from either key source, with compatible initials and defense years within year_window; the
    title block joins on an equal title or a shared title signature, for authors whose names
    were extracted badly. A pair found by both blocks appears once. The join spans repositories.

    Args:
        documents: Documents from select_documents.

    Returns:
        Columns dissertation, autoreferat and block (author, title or author+title).
    """
    window = load_settings().pairing.year_window
    keys = author_keys(documents)
    dissertations = keys.filter(pl.col("role") == "dissertation")
    autoreferats = keys.filter(pl.col("role") == "autoreferat")
    by_author = (
        autoreferats.join(dissertations, on="surname", suffix="_dissertation")
        .filter(
            is_within_window(pl.col("defense_year"), pl.col("defense_year_dissertation"), window)
            & pl.struct("initials", "initials_dissertation").map_elements(
                lambda pair: are_initials_compatible(
                    pair["initials"], pair["initials_dissertation"]
                ),
                return_dtype=pl.Boolean,
            )
        )
        .select(
            dissertation=pl.col("doc_id_dissertation"),
            autoreferat=pl.col("doc_id"),
            block=pl.lit("author"),
        )
    )
    titled = documents.with_columns(
        title=pl.coalesce("title_key_pdf", "title_key"),
    ).with_columns(
        signature=pl.col("title").map_elements(title_signature, return_dtype=pl.String),
    )
    dissertation_titles = titled.filter(pl.col("role") == "dissertation")
    autoreferat_titles = titled.filter(pl.col("role") == "autoreferat")
    by_title = pl.concat(
        autoreferat_titles.join(dissertation_titles, on=column, suffix="_dissertation")
        .filter(
            is_within_window(pl.col("defense_year"), pl.col("defense_year_dissertation"), window)
        )
        .select(
            dissertation=pl.col("doc_id_dissertation"),
            autoreferat=pl.col("doc_id"),
            block=pl.lit("title"),
        )
        for column in ("title", "signature")
    )
    return (
        pl.concat([by_author, by_title])
        .group_by("dissertation", "autoreferat")
        .agg(pl.col("block").unique().sort().str.join("+"))
        .sort("dissertation", "autoreferat")
    )


@cache
def read_content(layers: Layers, doc_id: str) -> Content:
    """Read the chapter titles, main content and conclusions of a document from its structure
    and clean text, once per document.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        The content; empty for a document without a structure.
    """
    folder = layers.documents / doc_id
    path = folder / "structure.json"
    if not path.exists():
        return Content((), None, frozenset())
    structure = load_json(path)
    if structure["role"] == "dissertation":
        dissertation = Dissertation.model_validate(structure)
        conclusions = dissertation.conclusions.text if dissertation.conclusions else ""
        titles = tuple(chapter.title for chapter in dissertation.chapters)
        return Content(titles, None, grams(conclusions))
    autoreferat = Autoreferat.model_validate(structure)
    text, _ = read_text(folder / "clean.jsonl")
    main = autoreferat.main_content
    conclusions = autoreferat.conclusions.text if autoreferat.conclusions else ""
    main_text = match_text(text[main.start : main.end]) if main else None
    return Content((), main_text, grams(conclusions))


def grams(text: str) -> frozenset[str]:
    """Collect the character 5-grams of a normalized text.

    Args:
        text: Conclusions as written.

    Returns:
        The n-grams, empty for an empty text.
    """
    return frozenset(char_ngrams(match_text(text), CONCLUSIONS_NGRAM))


def title_similarity(first: str | None, second: str | None) -> tuple[float | None, ...]:
    """Compare two normalized titles: the overlap coefficient of their character 3-grams, which
    holds when one title is truncated or overlong, the overlap of their words, and equality.

    Args:
        first: Normalized title.
        second: Normalized title.

    Returns:
        (character 3-gram overlap, word overlap, 1.0 for equal titles), None where a title is
        missing.
    """
    if not first or not second:
        return None, None, None
    return (
        overlap_coefficient(char_ngrams(first, TITLE_NGRAM), char_ngrams(second, TITLE_NGRAM)),
        overlap_coefficient(set(first.split()), set(second.split())),
        float(first == second),
    )


def chapter_title_share(dissertation: Content, autoreferat: Content) -> float | None:
    """Compute the share of dissertation chapters whose title, as its first words, occurs in the
    main content of the autoreferat.

    Args:
        dissertation: Content of the dissertation.
        autoreferat: Content of the autoreferat.

    Returns:
        The share from 0 to 1, None without chapters or a main content.
    """
    if not dissertation.chapter_titles or autoreferat.main_text is None:
        return None
    phrases = [
        " ".join(match_text(title).split()[:CHAPTER_PHRASE_WORDS])
        for title in dissertation.chapter_titles
    ]
    found = sum(bool(phrase) and phrase in autoreferat.main_text for phrase in phrases)
    return found / len(phrases)


def chapters_agree(chapters: int | None, summaries: int | None, stated: int | None) -> float | None:
    """Compare the chapter count of a dissertation with what its autoreferat states or
    summarizes.

    Args:
        chapters: Chapters found in the dissertation.
        summaries: Chapter summaries found in the autoreferat.
        stated: Chapter count the autoreferat states.

    Returns:
        1.0 when the counts agree, 0.0 when they do not, None when the autoreferat gives none.
    """
    expected = stated or summaries
    if not chapters or not expected:
        return None
    return float(chapters == expected)


def author_agreement(first: str | None, second: str | None) -> float | None:
    """Compare two full names from title pages, spellings folded together.

    Args:
        first: Full name.
        second: Full name.

    Returns:
        1.0 for equal names, 0.0 for different ones, None when a name is missing.
    """
    if not first or not second:
        return None
    return float(
        [fold_word(word) for word in first.split()] == [fold_word(w) for w in second.split()]
    )


def edge_features(layers: Layers, documents: pl.DataFrame, edges: pl.DataFrame) -> pl.DataFrame:
    """Compute every feature of every edge. Metadata features have three states: agree,
    disagree, or null when one side cannot state the value. The scored features use evidence of
    the PDFs only: title page title, full name, supervisor, UDC and the texts, so an edge inside
    one item gains nothing from repository fields both documents share. Repository titles,
    council, defense year and provenance are reported.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.
        edges: Columns dissertation and autoreferat.

    Returns:
        The edges with one column per feature.
    """
    side = {
        column: documents.select("doc_id", *(c for c in DOCUMENT_COLUMNS if c != "doc_id"))
        for column in ("dissertation", "autoreferat")
    }
    joined = edges
    for column, prefix in (("dissertation", "d_"), ("autoreferat", "a_")):
        renamed = side[column].rename(lambda name, p=prefix: f"{p}{name}")
        joined = joined.join(renamed, left_on=column, right_on=f"{prefix}doc_id")
    rows = []
    for row in joined.iter_rows(named=True):
        dissertation = read_content(layers, row["dissertation"])
        autoreferat = read_content(layers, row["autoreferat"])
        ngram, tokens, equal = title_similarity(row["d_title_key_pdf"], row["a_title_key_pdf"])
        repository_ngram, *_ = title_similarity(
            row["d_title_key_repository"], row["a_title_key_repository"]
        )
        supervisor = (
            float(are_authors_compatible(row["d_supervisor_key"], row["a_supervisor_key"]))
            if row["d_supervisor_key"] and row["a_supervisor_key"]
            else None
        )
        udc = (
            float(row["d_udc_key"] == row["a_udc_key"])
            if row["d_udc_key"] and row["a_udc_key"]
            else None
        )
        is_degree_known = row["d_degree_level"] and row["a_degree_level"]
        is_specialty_known = (
            row["d_specialty_code"]
            and row["a_specialty_code"]
            and ("." in row["d_specialty_code"]) == ("." in row["a_specialty_code"])
        )
        rows.append(
            {
                "dissertation": row["dissertation"],
                "autoreferat": row["autoreferat"],
                "block": row["block"],
                "is_degree_veto": bool(
                    is_degree_known and row["d_degree_level"] != row["a_degree_level"]
                ),
                "is_specialty_veto": bool(
                    is_specialty_known
                    and squash(row["d_specialty_code"]) != squash(row["a_specialty_code"])
                ),
                "supervisor": supervisor,
                "udc": udc,
                "title_ngram": ngram,
                "title_tokens": tokens,
                "title_equal": equal,
                "title": (
                    max(value for value in (ngram, tokens) if value is not None)
                    if ngram is not None
                    else None
                ),
                "title_repository": repository_ngram,
                "author": author_agreement(row["d_author_full"], row["a_author_full"]),
                "chapters_agree": chapters_agree(
                    row["d_chapters"], row["a_summaries"], row["a_stated_chapters"]
                ),
                "chapter_titles": chapter_title_share(dissertation, autoreferat),
                "conclusions": containment(autoreferat.conclusions, dissertation.conclusions),
                "is_council_equal": (
                    row["d_council"] == row["a_council"]
                    if row["d_council"] and row["a_council"]
                    else None
                ),
                "defense_year_gap": (
                    abs(row["d_defense_year"] - row["a_defense_year"])
                    if row["d_defense_year"] is not None and row["a_defense_year"] is not None
                    else None
                ),
                "is_same_item": row["d_owner"] == row["a_owner"],
                "is_same_collection": bool(row["d_collection_path"])
                and row["d_collection_path"] == row["a_collection_path"],
                "is_same_repository": row["d_repository"] == row["a_repository"],
            }
        )
    schema = {
        "dissertation": pl.String,
        "autoreferat": pl.String,
        "block": pl.String,
        "is_degree_veto": pl.Boolean,
        "is_specialty_veto": pl.Boolean,
        **{name: pl.Float64 for name in ("supervisor", "udc", "title_ngram", "title_tokens")},
        "title_equal": pl.Float64,
        "title": pl.Float64,
        "title_repository": pl.Float64,
        "author": pl.Float64,
        "chapters_agree": pl.Float64,
        "chapter_titles": pl.Float64,
        "conclusions": pl.Float64,
        "is_council_equal": pl.Boolean,
        "defense_year_gap": pl.Int64,
        "is_same_item": pl.Boolean,
        "is_same_collection": pl.Boolean,
        "is_same_repository": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def score_edges(edges: pl.DataFrame) -> pl.DataFrame:
    """Score every edge: zero when a veto fired, else the weighted mean of the scored features
    observed on both sides, so a dissertation, which never states a defense date, can still reach
    the acceptance threshold.

    Args:
        edges: Edges with features from edge_features.

    Returns:
        The edges with columns is_vetoed and score.
    """
    weights = load_settings().pairing.weights
    numerator = pl.sum_horizontal(
        pl.col(name).fill_null(0.0) * weight for name, weight in weights.items()
    )
    denominator = pl.sum_horizontal(
        pl.when(pl.col(name).is_not_null()).then(weight).otherwise(0.0)
        for name, weight in weights.items()
    )
    return edges.with_columns(
        is_vetoed=pl.col("is_degree_veto") | pl.col("is_specialty_veto"),
        score=numerator / denominator,
    ).with_columns(
        score=pl.when(pl.col("is_vetoed") | (denominator == 0))
        .then(0.0)
        .otherwise(pl.col("score"))
        .alias("score")
    )


def build_edges(layers: Layers, documents: pl.DataFrame) -> pl.DataFrame:
    """Block, featurize and score the candidate edges of the documents and write
    silver/pairs/edges.parquet.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.

    Returns:
        The scored edges.
    """
    candidates = build_candidates(documents)
    edges = score_edges(edge_features(layers, documents, candidates))
    layers.pairs.mkdir(parents=True, exist_ok=True)
    edges.write_parquet(layers.pairs / "edges.parquet")
    logger.info("pair: %d edges between %d documents", edges.height, documents.height)
    return edges


def load_documents(root: Path) -> pl.DataFrame:
    """Read the silver catalog and select the documents the pair step pairs.

    Args:
        root: Data root.

    Returns:
        Documents from select_documents.
    """
    return select_documents(pl.read_parquet(Layers(root).silver / "_catalog.parquet"))
