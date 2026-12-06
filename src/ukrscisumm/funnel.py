import datetime
import logging
from pathlib import Path
from typing import Any

import polars as pl

from ukrscisumm.pipeline import Layers
from ukrscisumm.storage import markdown_table, save_json, write_text

logger = logging.getLogger(__name__)

ROLES = ("dissertation", "autoreferat", "review", "other")
STATUSES = ("ok", "quarantined", "incomplete")


def harvest_counts(layers: Layers) -> pl.DataFrame:
    """Count the harvested items and prefilter candidates per repository from the prefilter catalog.

    Args:
        layers: Data layers.

    Returns:
        Columns repository, harvested_items and candidates, empty without a prefilter catalog.
    """
    path = layers.prefilter / "catalog.parquet"
    schema = {"repository": pl.String, "harvested_items": pl.UInt32, "candidates": pl.UInt32}
    if not path.exists():
        return pl.DataFrame(schema=schema)
    return (
        pl.scan_parquet(path)
        .group_by("repository")
        .agg(
            harvested_items=pl.len(),
            candidates=pl.col("is_candidate").sum().cast(pl.UInt32),
        )
        .collect()
    )


def repository_funnel(catalog: pl.DataFrame, harvested: pl.DataFrame) -> pl.DataFrame:
    """Count items, files and documents per repository: harvested items, prefilter candidates,
    bronze items (fetched, without files), files by kind, documents by role, and the dissertations
    and autoreferats by status. A shared PDF counts once, in the repository of its owner.

    Args:
        catalog: The silver catalog, one row per bronze file.
        harvested: Harvested item and candidate counts per repository.

    Returns:
        One row per repository with bronze items.
    """
    items = catalog.group_by("repository").agg(
        bronze_items=pl.col("item").n_unique(),
        items_without_files=(pl.col("format") == "none").sum(),
        files=(pl.col("format") != "none").sum(),
        pdfs=(pl.col("format") == "pdf").sum(),
    )
    owned = catalog.filter(pl.col("doc_id").is_not_null() & pl.col("is_owner")).unique("doc_id")
    roles = owned.group_by("repository").agg(
        documents=pl.len(),
        **{role: (pl.col("role") == role).sum() for role in ROLES},
        **{status: (pl.col("status") == status).sum() for status in STATUSES},
        flagged=(pl.col("flagged").list.len() > 0).sum(),
    )
    return (
        items.join(roles, on="repository", how="left")
        .join(harvested, on="repository", how="left")
        .fill_null(0)
        .select(
            "repository",
            "harvested_items",
            "candidates",
            "bronze_items",
            "items_without_files",
            "files",
            "pdfs",
            "documents",
            *ROLES,
            *STATUSES,
            "flagged",
        )
        .sort("repository")
    )


def pairs_funnel(layers: Layers, catalog: pl.DataFrame) -> dict[str, Any]:
    """Count the outcomes of the pair, align and license steps from the files they wrote: edges,
    pairs by decision, unmatched documents by reason, and examples by task and split, each also
    per repository of the dissertation or document.

    Args:
        layers: Data layers.
        catalog: The silver catalog, which maps documents to repositories.

    Returns:
        Empty without pairs; else counts of edges, pairs, unmatched reasons and examples,
        and one row per repository.
    """
    if not (layers.pairs / "pairs.parquet").exists():
        return {}
    repositories = (
        catalog.filter(pl.col("doc_id").is_not_null() & pl.col("is_owner"))
        .unique("doc_id")
        .select("doc_id", "repository")
    )
    pairs = pl.read_parquet(layers.pairs / "pairs.parquet")
    unmatched = pl.read_parquet(layers.pairs / "unmatched.parquet")
    pair_rows = (
        pairs.join(repositories, left_on="dissertation", right_on="doc_id", how="left")
        .group_by("repository")
        .agg(
            accepted_pairs=(pl.col("decision") == "accepted").sum(),
            review_pairs=(pl.col("decision") == "review").sum(),
        )
    )
    unmatched_rows = (
        unmatched.join(repositories, on="doc_id", how="left")
        .group_by("repository")
        .agg(unmatched=pl.len())
    )
    examples_path = layers.alignments / "examples.parquet"
    examples = (
        pl.read_parquet(examples_path, columns=["pair_id", "task"])
        if examples_path.exists()
        else None
    )
    per_repository = pair_rows.join(unmatched_rows, on="repository", how="full", coalesce=True)
    counts: dict[str, Any] = {
        "edges": pl.scan_parquet(layers.pairs / "edges.parquet").select(pl.len()).collect().item(),
        "pairs": dict(pairs.group_by("decision").len().iter_rows()),
        "unmatched": dict(
            unmatched.group_by("reason").len().sort("len", descending=True).iter_rows()
        ),
    }
    licenses_path = layers.silver / "licenses.parquet"
    if licenses_path.exists():
        licenses = pl.read_parquet(licenses_path).join(repositories, on="doc_id", how="left")
        counts["licenses"] = [
            {
                "repository": repository,
                "license_id": license_id,
                "license_source": source,
                "documents": n,
            }
            for repository, license_id, source, n in licenses.group_by(
                "repository", "license_id", "license_source"
            )
            .len()
            .sort("repository", "license_id")
            .iter_rows()
        ]
    if examples is not None:
        by_pair = examples.join(pairs.select("pair_id", "dissertation"), on="pair_id").join(
            repositories, left_on="dissertation", right_on="doc_id", how="left"
        )
        per_repository = per_repository.join(
            by_pair.group_by("repository").agg(examples=pl.len()),
            on="repository",
            how="full",
            coalesce=True,
        )
        counts["examples"] = dict(examples.group_by("task").len().sort("task").iter_rows())
    return {
        **counts,
        "repositories": per_repository.fill_null(0).sort("repository").to_dicts(),
    }


def build_funnel(root: Path) -> dict[str, Any]:
    """Count items, files and documents per layer from what is on disk: the prefilter catalog and
    the silver catalog, which accounts for every bronze file.

    Args:
        root: Data root.

    Returns:
        Totals and one row per repository, the files by format, and the quarantined documents by
        step and reason.
    """
    layers = Layers(root)
    catalog = pl.read_parquet(layers.silver / "_catalog.parquet")
    per_repository = repository_funnel(catalog, harvest_counts(layers))
    owned = catalog.filter(pl.col("doc_id").is_not_null() & pl.col("is_owner")).unique("doc_id")
    quarantined = (
        owned.filter(pl.col("status") == "quarantined")
        .group_by("quarantine_stage", "quarantine_reason")
        .len()
        .sort("len", descending=True)
    )
    formats = catalog.filter(pl.col("format") != "none").group_by("format").len()
    return {
        "pairs": pairs_funnel(layers, catalog),
        "totals": per_repository.drop("repository").sum().row(0, named=True),
        "repositories": per_repository.to_dicts(),
        "formats": dict(formats.sort("len", descending=True).iter_rows()),
        "quarantined": [
            {"step": step, "reason": reason, "documents": count}
            for step, reason, count in quarantined.iter_rows()
        ],
    }


def funnel_markdown(report: dict[str, Any]) -> str:
    """Render the funnel report as Markdown.

    Args:
        report: Report from build_funnel with the time it was built.

    Returns:
        The Markdown report.
    """
    rows = [*report["repositories"], {"repository": "total", **report["totals"]}]
    header = list(rows[0])
    lines = [
        "# Funnel",
        "",
        report["at"],
        "",
        "Harvested items and candidates count the whole repository, bronze items only what the "
        "data root holds.",
        "",
        *markdown_table(header, [[row[column] for column in header] for row in rows]),
        "",
        "## Files by format",
        "",
        *markdown_table(["format", "files"], [[f, n] for f, n in report["formats"].items()]),
        "",
        "## Quarantined dissertations and autoreferats",
        "",
        *markdown_table(
            ["step", "reason", "documents"],
            [[q["step"], q["reason"], q["documents"]] for q in report["quarantined"]],
        ),
    ]
    pairs = report["pairs"]
    if pairs:
        lines += [
            "",
            "## Pairs and examples",
            "",
            f"{pairs['edges']} edges, pairs {pairs['pairs']}, "
            f"examples {pairs.get('examples', {})}.",
            "",
            *markdown_table(
                ["reason", "unmatched documents"], [[k, v] for k, v in pairs["unmatched"].items()]
            ),
        ]
        if pairs.get("licenses"):
            lines += [
                "",
                "## Licenses of aligned documents",
                "",
                *markdown_table(
                    ["repository", "license", "source", "documents"],
                    [
                        [r["repository"], r["license_id"], r["license_source"], r["documents"]]
                        for r in pairs["licenses"]
                    ],
                ),
            ]
        rows = pairs["repositories"]
        if rows:
            header = list(rows[0])
            lines += [
                "",
                *markdown_table(header, [[row[column] for column in header] for row in rows]),
            ]
    return "\n".join(lines) + "\n"


def write_funnel(root: Path) -> None:
    """Write silver/_funnel.json and silver/_funnel.md and log the totals.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    funnel = build_funnel(root)
    report = {"at": datetime.datetime.now().isoformat(timespec="seconds"), **funnel}
    save_json(layers.silver / "_funnel.json", report)
    write_text(layers.silver / "_funnel.md", funnel_markdown(report))
    width = max(map(len, funnel["totals"]))
    for name, value in funnel["totals"].items():
        logger.info("  %s  %d", name.ljust(width), value)
    logger.info("report: %s", layers.silver / "_funnel.md")
