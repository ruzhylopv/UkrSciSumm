import hashlib
import logging
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from ukrscisumm.edges import SCORED_FEATURES, build_edges, read_content, select_documents
from ukrscisumm.keys import are_authors_compatible, author_key, key_surname
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import REPOSITORY_ROOT, load_settings
from ukrscisumm.splits import build_splits, load_test_authors, write_splits
from ukrscisumm.storage import markdown_table, write_text
from ukrscisumm.text import containment, translit

logger = logging.getLogger(__name__)

OVERRIDES_PATH = REPOSITORY_ROOT / "config" / "pair_overrides.toml"
UNSUPPORTED_FORMATS = ("doc", "docx")


class Override(BaseModel):
    """A human decision on one pair, keyed by the document ids.

    Attributes:
        dissertation: Document id of the dissertation.
        autoreferat: Document id of the autoreferat.
        note: Why the decision was made.
    """

    dissertation: str
    autoreferat: str
    note: str


class PairOverrides(BaseModel):
    """Manual accepts and rejects, config/pair_overrides.toml; they beat the score and survive
    reruns.

    Attributes:
        accept: Pairs that are accepted whatever their score.
        reject: Pairs that never become a pair.
    """

    accept: list[Override] = []
    reject: list[Override] = []


def load_overrides(path: Path = OVERRIDES_PATH) -> PairOverrides:
    """Read the manual pair decisions.

    Args:
        path: TOML file with [[accept]] and [[reject]] tables.

    Returns:
        The decisions, empty without a file.
    """
    if not path.exists():
        return PairOverrides()
    with path.open("rb") as file:
        return PairOverrides.model_validate(tomllib.load(file))


def pair_id(dissertation_sha256: str, autoreferat_sha256: str) -> str:
    """Build the id of a pair from the contents of its documents, so it does not depend on
    handles or on which items were fetched.

    Args:
        dissertation_sha256: SHA-256 of the dissertation PDF.
        autoreferat_sha256: SHA-256 of the autoreferat PDF.

    Returns:
        «p-» and the first 12 hex digits of the SHA-256 of both hashes.
    """
    digest = hashlib.sha256((dissertation_sha256 + autoreferat_sha256).encode()).hexdigest()
    return f"p-{digest[:12]}"


def find_variants(
    layers: Layers, documents: pl.DataFrame, edges: pl.DataFrame
) -> dict[str, list[str]]:
    """Find documents that are near duplicates of another document of their role: two versions
    of one autoreferat, or of one dissertation, that both score high against the same partner and
    whose conclusions are near identical. The one with fewer quality flags and more pages is
    kept, the others are its variants.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.
        edges: Scored edges.

    Returns:
        The variant ids per kept document id.
    """
    settings = load_settings().pairing
    rows = {row["doc_id"]: row for row in documents.iter_rows(named=True)}
    high = edges.filter(~pl.col("is_vetoed") & (pl.col("score") >= settings.accept_score))
    parent = {doc_id: doc_id for doc_id in rows}

    def find(doc_id: str) -> str:
        while parent[doc_id] != doc_id:
            parent[doc_id] = parent[parent[doc_id]]
            doc_id = parent[doc_id]
        return doc_id

    for own, partner in (("autoreferat", "dissertation"), ("dissertation", "autoreferat")):
        for _, group in high.group_by(partner):
            ids = sorted(group[own].to_list())
            for i, first in enumerate(ids):
                for second in ids[i + 1 :]:
                    one, other = read_content(layers, first), read_content(layers, second)
                    shares = (
                        containment(set(one.conclusions), set(other.conclusions)),
                        containment(set(other.conclusions), set(one.conclusions)),
                    )
                    if all(s is not None and s >= settings.near_duplicate for s in shares):
                        parent[find(second)] = find(first)
    groups: dict[str, list[str]] = defaultdict(list)
    for doc_id in parent:
        groups[find(doc_id)].append(doc_id)
    variants = {}
    for members in groups.values():
        if len(members) > 1:
            ranked = sorted(
                members,
                key=lambda doc_id: (
                    len(rows[doc_id]["flagged"] or []),
                    -(rows[doc_id]["pages"] or 0),
                    doc_id,
                ),
            )
            variants[ranked[0]] = ranked[1:]
    return variants


def assign_edges(
    edges: pl.DataFrame, overrides: PairOverrides, variants: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """Take edges in descending score while both endpoints are free, after the manual decisions:
    forced accepts are fixed and their endpoints leave the graph, forced rejects and the edges of
    variants are removed. Each assigned edge gets its margin over the best competing edge of
    either endpoint and a decision.

    Args:
        edges: Scored edges.
        overrides: Manual decisions.
        variants: Variant ids per kept document id; their edges are not competitors.

    Returns:
        One record per assigned pair: dissertation, autoreferat, score, margin, decision, source.
    """
    settings = load_settings().pairing
    skipped = {doc_id for ids in variants.values() for doc_id in ids}
    rejected = {(o.dissertation, o.autoreferat) for o in overrides.reject}
    known = {
        (row[0], row[1]): row[2]
        for row in edges.select("dissertation", "autoreferat", "score").rows()
    }
    taken_dissertations = {o.dissertation for o in overrides.accept}
    taken_autoreferats = {o.autoreferat for o in overrides.accept}
    pairs: list[dict[str, Any]] = [
        {
            "dissertation": o.dissertation,
            "autoreferat": o.autoreferat,
            "score": known.get((o.dissertation, o.autoreferat)),
            "margin": None,
            "decision": "accepted",
            "source": "override",
        }
        for o in overrides.accept
    ]
    pool = (
        edges.filter(
            ~pl.col("is_vetoed")
            & (pl.col("score") > 0)
            & ~pl.col("dissertation").is_in(skipped | taken_dissertations)
            & ~pl.col("autoreferat").is_in(skipped | taken_autoreferats)
        )
        .sort(["score", "dissertation", "autoreferat"], descending=[True, False, False])
        .rows(named=True)
    )
    pool = [e for e in pool if (e["dissertation"], e["autoreferat"]) not in rejected]
    best: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for edge in pool:
        best[edge["dissertation"]].append((edge["score"], edge["autoreferat"]))
        best[edge["autoreferat"]].append((edge["score"], edge["dissertation"]))
    taken: set[str] = set()
    for edge in pool:
        dissertation, autoreferat, score = edge["dissertation"], edge["autoreferat"], edge["score"]
        if dissertation in taken or autoreferat in taken:
            continue
        taken |= {dissertation, autoreferat}
        competitors = [
            other
            for doc_id, partner in ((dissertation, autoreferat), (autoreferat, dissertation))
            for other, name in best[doc_id]
            if name != partner
        ]
        margin = score - max(competitors, default=0.0)
        if score < settings.review_score:
            continue
        is_accepted = score >= settings.accept_score and margin >= settings.ambiguity_margin
        pairs.append(
            {
                "dissertation": dissertation,
                "autoreferat": autoreferat,
                "score": score,
                "margin": margin,
                "decision": "accepted" if is_accepted else "review",
                "source": "score",
            }
        )
    return pairs


def make_slugs(pairs: pl.DataFrame, documents: pl.DataFrame) -> list[str]:
    """Name every pair by its work: the defense year, the transliterated surname of the author
    and the specialty code. Two works with one name get the pair id appended.

    Args:
        pairs: Pairs with pair_id, dissertation and autoreferat.
        documents: Documents from select_documents.

    Returns:
        A unique slug per pair, in the order of the pairs.
    """
    rows = {row["doc_id"]: row for row in documents.iter_rows(named=True)}
    slugs = []
    for pair in pairs.iter_rows(named=True):
        dissertation, autoreferat = rows[pair["dissertation"]], rows[pair["autoreferat"]]
        year = autoreferat["defense_year"] or dissertation["defense_year"] or "nodate"
        full_name = dissertation["author_full"] or autoreferat["author_full"]
        key = dissertation["author_key"] or autoreferat["author_key"] or "|"
        surname = full_name.split()[0] if full_name else key_surname(key)
        code = dissertation["specialty_code"] or autoreferat["specialty_code"] or "nocode"
        slugs.append(f"{year}_{translit(surname or 'unknown').replace(' ', '-')}_{code}")
    counts = pairs.with_columns(slug=pl.Series(slugs)).group_by("slug").len()
    duplicated = set(counts.filter(pl.col("len") > 1)["slug"])
    return [
        f"{slug}_{pair[2:8]}" if slug in duplicated else slug
        for slug, pair in zip(slugs, pairs["pair_id"], strict=True)
    ]


def build_pairs(
    layers: Layers,
    documents: pl.DataFrame,
    edges: pl.DataFrame,
    overrides: PairOverrides,
) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    """Match the documents one to one and describe the pairs.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.
        edges: Scored edges.
        overrides: Manual decisions.

    Returns:
        The pairs table (pair_id, slug, both document ids, score, margin, decision, source, the
        scored features, variants) and the variant ids per kept document id.
    """
    variants = find_variants(layers, documents, edges)
    assigned = assign_edges(edges, overrides, variants)
    shas = dict(documents.select("doc_id", "sha256").iter_rows())
    known = set(shas)
    kept = [pair for pair in assigned if {pair["dissertation"], pair["autoreferat"]} <= known]
    for pair in assigned:
        if pair not in kept:
            logger.warning("override %s is not among the documents, skipped", pair)
    schema = {
        "dissertation": pl.String,
        "autoreferat": pl.String,
        "score": pl.Float64,
        "margin": pl.Float64,
        "decision": pl.String,
        "source": pl.String,
    }
    pairs = pl.DataFrame(kept, schema=schema)
    features = edges.select("dissertation", "autoreferat", *SCORED_FEATURES, "title_equal")
    pairs = (
        pairs.join(features, on=["dissertation", "autoreferat"], how="left")
        .with_columns(
            pair_id=pl.struct("dissertation", "autoreferat").map_elements(
                lambda pair: pair_id(shas[pair["dissertation"]], shas[pair["autoreferat"]]),
                return_dtype=pl.String,
            ),
            variants=pl.struct("dissertation", "autoreferat").map_elements(
                lambda pair: sorted(
                    variants.get(pair["dissertation"], []) + variants.get(pair["autoreferat"], [])
                ),
                return_dtype=pl.List(pl.String),
            ),
        )
        .sort("dissertation", "autoreferat")
    )
    pairs = pairs.with_columns(slug=pl.Series(make_slugs(pairs, documents), dtype=pl.String))
    return (
        pairs.select(
            "pair_id",
            "slug",
            "dissertation",
            "autoreferat",
            "score",
            "margin",
            "decision",
            "source",
            *SCORED_FEATURES,
            "title_equal",
            "variants",
        ),
        variants,
    )


def explain_unmatched(
    layers: Layers,
    documents: pl.DataFrame,
    edges: pl.DataFrame,
    pairs: pl.DataFrame,
    variants: dict[str, list[str]],
    catalog: pl.DataFrame,
) -> pl.DataFrame:
    """List the documents without an accepted partner and say why. A document in the review
    queue says review; otherwise the strongest evidence wins: all its edges vetoed, a competing
    claim on its best partner, an edge below the review score; with no edge at all, a partner
    that exists only as a .doc or .docx in the owner item, a partner that was harvested but not
    fetched, or no candidate.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.
        edges: Scored edges.
        pairs: Pairs from build_pairs.
        variants: Variant ids per kept document id.
        catalog: The silver catalog, which knows the files of every owner item.

    Returns:
        Columns doc_id, role, owner, reason, best_partner, best_score and, for a harvested
        partner, harvested_handle, harvested_is_candidate and harvested_signals.
    """
    review = load_settings().pairing.review_score
    accepted = pairs.filter(pl.col("decision") == "accepted")
    matched = set(accepted["dissertation"]) | set(accepted["autoreferat"])
    in_review = pairs.filter(pl.col("decision") == "review")
    review_partner = {
        **dict(zip(in_review["dissertation"], in_review["autoreferat"], strict=True)),
        **dict(zip(in_review["autoreferat"], in_review["dissertation"], strict=True)),
    }
    folded = {doc_id for ids in variants.values() for doc_id in ids}
    unsupported = set(
        catalog.filter(pl.col("format").is_in(UNSUPPORTED_FORMATS))["item"].unique().to_list()
    )
    harvested_index = harvested_authors(layers, catalog)
    rows = []
    for document in documents.iter_rows(named=True):
        doc_id, role = document["doc_id"], document["role"]
        if doc_id in matched or doc_id in folded:
            continue
        own, other = (
            ("dissertation", "autoreferat")
            if role == "dissertation"
            else (
                "autoreferat",
                "dissertation",
            )
        )
        mine = edges.filter(pl.col(own) == doc_id).sort("score", descending=True)
        best = mine.row(0, named=True) if mine.height else None
        harvested: dict[str, Any] = {}
        if doc_id in review_partner:
            reason = "review"
        elif best is not None and mine["is_vetoed"].all():
            reason = "vetoed"
        elif best is not None and best["score"] >= review:
            reason = "ambiguous"
        elif best is not None:
            reason = "below_threshold"
        elif document["owner"] in unsupported:
            reason = "partner_unsupported_format"
        elif harvested := harvested_partner(harvested_index, document):
            reason = "partner_not_fetched"
        else:
            reason = "no_candidate"
        rows.append(
            {
                "doc_id": doc_id,
                "role": role,
                "owner": document["owner"],
                "reason": reason,
                "best_partner": best[other] if best else None,
                "best_score": best["score"] if best else None,
                "harvested_handle": harvested.get("handle"),
                "harvested_is_candidate": harvested.get("is_candidate"),
                "harvested_signals": harvested.get("signals"),
            }
        )
    schema = {
        "doc_id": pl.String,
        "role": pl.String,
        "owner": pl.String,
        "reason": pl.String,
        "best_partner": pl.String,
        "best_score": pl.Float64,
        "harvested_handle": pl.String,
        "harvested_is_candidate": pl.Boolean,
        "harvested_signals": pl.List(pl.String),
    }
    return pl.DataFrame(rows, schema=schema)


def harvested_authors(
    layers: Layers, catalog: pl.DataFrame
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Index the harvested items that bronze lacks by repository and folded surname, to name the
    partner of an unmatched document that the prefilter did not select or that was not fetched.

    Args:
        layers: Data layers.
        catalog: The silver catalog; its items are the ones bronze holds.

    Returns:
        Harvested items per (repository, folded surname) with handle, is_candidate, signals and the
        author key.
    """
    path = layers.prefilter / "catalog.parquet"
    if not path.exists():
        return {}
    fetched = set(catalog["item_uuid"].drop_nulls())
    repositories = catalog["repository"].unique().to_list()
    unfetched = (
        pl.scan_parquet(path)
        .filter(pl.col("repository").is_in(repositories) & ~pl.col("uuid").is_in(fetched))
        .filter(pl.col("authors").is_not_null())
        .select("repository", "handle", "authors", "is_candidate", "signals")
        .collect()
    )
    index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unfetched.iter_rows(named=True):
        for author in row["authors"].split(";"):
            key = author_key(author)
            if key:
                index[(row["repository"], key_surname(key))].append({**row, "key": key})
    return index


def harvested_partner(
    index: dict[tuple[str, str], list[dict[str, Any]]], document: dict[str, Any]
) -> dict[str, Any]:
    """Find a harvested item of the same repository with a compatible author that could hold the
    partner of a document.

    Args:
        index: Harvested items from harvested_authors.
        document: Row of the unmatched document.

    Returns:
        The first compatible harvested item, empty if there is none.
    """
    key = document["author_key"]
    if not key:
        return {}
    for candidate in index.get((document["repository"], key_surname(key)), []):
        if are_authors_compatible(key, candidate["key"]):
            return candidate
    return {}


def single_dissertations(unmatched: pl.DataFrame) -> pl.DataFrame:
    """List the dissertations without an accepted partner as single units, whose own Ukrainian
    annotation align uses as the target. A single's id is «s-» and the hex digits of its
    document id.

    Args:
        unmatched: Unmatched documents from explain_unmatched.

    Returns:
        Columns pair_id and dissertation, one row per unmatched dissertation.
    """
    return unmatched.filter(pl.col("role") == "dissertation").select(
        pl.concat_str(pl.lit("s-"), pl.col("doc_id").str.strip_prefix("d-")).alias("pair_id"),
        pl.col("doc_id").alias("dissertation"),
    )


def write_report(layers: Layers, pairs: pl.DataFrame, unmatched: pl.DataFrame) -> None:
    """Write silver/pairs/_pairs.md: counts and the review queue with the evidence side by side, for
    filling in config/pair_overrides.toml.

    Args:
        layers: Data layers.
        pairs: Pairs from build_pairs.
        unmatched: Unmatched documents from explain_unmatched.
    """
    decisions = dict(pairs.group_by("decision").len().iter_rows())
    reasons = dict(unmatched.group_by("reason").len().sort("len", descending=True).iter_rows())
    lines = [
        "# Pairs",
        "",
        f"{decisions.get('accepted', 0)} accepted, {decisions.get('review', 0)} in review, "
        f"{unmatched.height} unmatched documents.",
        "",
        "## Unmatched by reason",
        "",
        *markdown_table(["reason", "documents"], [[k, v] for k, v in reasons.items()]),
        "",
        "## Review queue",
        "",
    ]
    columns = ["dissertation", "autoreferat", "score", "margin", *SCORED_FEATURES]
    review = pairs.filter(pl.col("decision") == "review").select(columns)
    lines += markdown_table(
        columns,
        [[round(v, 3) if isinstance(v, float) else v for v in row] for row in review.rows()],
    )
    write_text(layers.pairs / "_pairs.md", "\n".join(lines) + "\n")


def run_pairing(root: Path) -> None:
    """Silver step 7: block, featurize and score the candidate edges, match them one to one,
    explain every unmatched document, list the single dissertations, assign the splits and write
    silver/pairs/edges.parquet, pairs.parquet, unmatched.parquet, singles.parquet, splits.parquet
    and _pairs.md.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    catalog = pl.read_parquet(layers.silver / "_catalog.parquet")
    documents = select_documents(catalog)
    edges = build_edges(layers, documents)
    pairs, variants = build_pairs(layers, documents, edges, load_overrides())
    unmatched = explain_unmatched(layers, documents, edges, pairs, variants, catalog)
    pairs.write_parquet(layers.pairs / "pairs.parquet")
    unmatched.write_parquet(layers.pairs / "unmatched.parquet")
    singles = single_dissertations(unmatched)
    singles.write_parquet(layers.pairs / "singles.parquet")
    frozen = load_test_authors(layers.test_authors)
    write_splits(layers, build_splits(pairs, singles, documents, frozen))
    write_report(layers, pairs, unmatched)
    logger.info(
        "pair: %s pairs, %d unmatched %s, %d single dissertations",
        dict(pairs.group_by("decision").len().iter_rows()),
        unmatched.height,
        dict(unmatched.group_by("reason").len().iter_rows()),
        singles.height,
    )
