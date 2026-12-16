import datetime
import hashlib
import logging
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from ukrscisumm.align import PARQUET_ROW_GROUP_ROWS
from ukrscisumm.edges import select_documents
from ukrscisumm.licenses import FLAGS
from ukrscisumm.pipeline import Layers, load_diagnostics
from ukrscisumm.settings import CONFIG_PATH, REPOSITORY_ROOT
from ukrscisumm.storage import save_json

logger = logging.getLogger(__name__)

TOKEN = re.compile(r"\w+")
TEXT_COLUMNS = ("source_text", "target_text")
METADATA_COLUMNS = ("degree_level", "specialty_code", "field", "defense_year")
LICENSE_COLUMNS = ("dissertation_license_id", "autoreferat_license_id", *FLAGS)
TASKS = ("chapter_summary", "conclusions", "annotation")


def extractive_fragments(source: str, target: str) -> tuple[list[int], int]:
    """Split a target into the greedy extractive fragments of Grusky et al.: walking the target,
    take the longest token sequence that also occurs in the source.

    Args:
        source: Source text.
        target: Target text.

    Returns:
        The fragment lengths in tokens, in target order, with 0 for each target token absent
        from the source, and the number of target tokens.
    """
    source_tokens = TOKEN.findall(source.lower())
    target_tokens = TOKEN.findall(target.lower())
    positions: dict[str, list[int]] = defaultdict(list)
    for index, token in enumerate(source_tokens):
        positions[token].append(index)
    fragments = []
    i = 0
    while i < len(target_tokens):
        longest = 0
        for j in positions.get(target_tokens[i], []):
            length = 0
            while (
                i + length < len(target_tokens)
                and j + length < len(source_tokens)
                and target_tokens[i + length] == source_tokens[j + length]
            ):
                length += 1
            longest = max(longest, length)
        fragments.append(longest)
        i += max(longest, 1)
    return fragments, len(target_tokens)


def extractive_overlap(source: str, target: str) -> tuple[float | None, float | None]:
    """Measure how much of a target is copied from its source with the greedy extractive
    fragments of Grusky et al.: coverage is the share of target tokens inside a fragment, density
    the mean squared fragment length per target token.

    Args:
        source: Source text.
        target: Target text.

    Returns:
        (coverage, density), None for an empty target.
    """
    fragments, target_length = extractive_fragments(source, target)
    if not target_length:
        return None, None
    return (
        sum(fragments) / target_length,
        sum(length * length for length in fragments) / target_length,
    )


def git_revision() -> str:
    """Read the code revision of the repository, marked when the working tree has changes.

    Returns:
        The commit hash, with «+dirty» for uncommitted changes, «unknown» outside a repository.
    """
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True, text=True
    )
    if head.returncode:
        return "unknown"
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )
    return head.stdout.strip() + ("+dirty" if status.stdout.strip() else "")


def file_digest(path: Path) -> str | None:
    """Hash a file.

    Args:
        path: File.

    Returns:
        The first 16 hex digits of its SHA-256, None for a missing file.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def attach_metadata(
    examples: pl.DataFrame, pairs: pl.DataFrame, documents: pl.DataFrame
) -> pl.DataFrame:
    """Add the degree, specialty, field and defense year of the pair to every example, taking the
    metadata of the dissertation and the defense year of the autoreferat, which states it; a
    single dissertation takes its own defense year.

    Args:
        examples: Aligned examples.
        pairs: Aligned pairs and single dissertations with their dissertation and autoreferat
            ids, the autoreferat null for a single.
        documents: Documents from select_documents.

    Returns:
        The examples with the metadata columns.
    """
    dissertations = documents.select(
        "doc_id",
        "degree_level",
        "specialty_code",
        "field",
        dissertation_year="defense_year",
    )
    autoreferats = documents.select("doc_id", autoreferat_year="defense_year")
    return (
        examples.join(pairs.select("pair_id", "dissertation", "autoreferat"), on="pair_id")
        .join(dissertations, left_on="dissertation", right_on="doc_id", how="left")
        .join(autoreferats, left_on="autoreferat", right_on="doc_id", how="left")
        .with_columns(defense_year=pl.coalesce("autoreferat_year", "dissertation_year"))
        .drop("dissertation", "autoreferat", "autoreferat_year", "dissertation_year")
    )


def attach_licenses(
    examples: pl.DataFrame, pairs: pl.DataFrame, licenses: pl.DataFrame
) -> pl.DataFrame:
    """Add the license of both documents of a pair to every example: both license ids and, for
    each use, the logical AND of the two sides, since an example holds text from both documents.
    `unknown` allows nothing. An example of a single dissertation holds text of the dissertation
    only, so its license alone decides.

    Args:
        examples: Aligned examples.
        pairs: Aligned pairs and single dissertations with their dissertation and autoreferat
            ids, the autoreferat null for a single.
        licenses: silver/licenses.parquet.

    Returns:
        example_id, dissertation_license_id, autoreferat_license_id and the five booleans.
    """
    sides = []
    for side in ("dissertation", "autoreferat"):
        sides.append(
            licenses.select(
                pl.col("doc_id").alias(side),
                pl.col("license_id").alias(f"{side}_license_id"),
                *(pl.col(flag).alias(f"{side}_{flag}") for flag in FLAGS),
            )
        )
    joined = (
        examples.join(pairs.select("pair_id", "dissertation", "autoreferat"), on="pair_id")
        .join(sides[0], on="dissertation", how="left")
        .join(sides[1], on="autoreferat", how="left")
    )
    return joined.select(
        "example_id",
        "dissertation_license_id",
        "autoreferat_license_id",
        *(
            (
                pl.col(f"dissertation_{flag}").fill_null(False)
                & pl.col(f"autoreferat_{flag}").fill_null(pl.col("autoreferat").is_null())
            ).alias(flag)
            for flag in FLAGS
        ),
    )


def text_analytics(path: Path) -> pl.DataFrame:
    """Compute lengths and extractive overlap from the texts of the aligned examples, reading only
    the text columns, so the texts leave memory once it returns.

    Args:
        path: silver/alignments/examples.parquet.

    Returns:
        example_id with source and target words and characters, extractive coverage and density.
    """
    texts = pl.read_parquet(path, columns=["example_id", *TEXT_COLUMNS])
    overlaps = [
        extractive_overlap(source, target)
        for source, target in texts.select(*TEXT_COLUMNS).iter_rows()
    ]
    return texts.select(
        "example_id",
        *(
            (pl.col(f"{side}_text").str.count_matches(" ", literal=True) + 1)
            .cast(pl.Int64)
            .alias(f"{side}_words")
            for side in ("source", "target")
        ),
        *(
            pl.col(f"{side}_text").str.len_chars().cast(pl.Int64).alias(f"{side}_chars")
            for side in ("source", "target")
        ),
        extractive_coverage=pl.Series([c for c, _ in overlaps], dtype=pl.Float64),
        extractive_density=pl.Series([d for _, d in overlaps], dtype=pl.Float64),
    )


def pair_analytics(
    pairs: pl.DataFrame, examples: pl.DataFrame, alignments: pl.DataFrame
) -> pl.DataFrame:
    """Summarize every aligned pair and single dissertation without text: the pairing decision,
    the chapters and the examples per task; a single has no pairing decision.

    Args:
        pairs: Pairs with scores.
        examples: Benchmark examples with split and metadata.
        alignments: Aligned pair list of the align step.

    Returns:
        One row per pair.
    """
    per_task = (
        examples.group_by("pair_id", "task").len().pivot(on="task", index="pair_id", values="len")
    )
    for task in TASKS:
        if task not in per_task.columns:
            per_task = per_task.with_columns(pl.lit(0, dtype=pl.UInt32).alias(task))
    per_task = per_task.select("pair_id", *TASKS)
    metadata = examples.group_by("pair_id").agg(
        pl.col("split").first(),
        *(pl.col(name).first() for name in METADATA_COLUMNS + LICENSE_COLUMNS),
    )
    return (
        alignments.select("pair_id", "chapters", "summaries", "is_chapters_match", "examples")
        .join(
            pairs.select("pair_id", "slug", "score", "margin", "source"), on="pair_id", how="left"
        )
        .join(metadata, on="pair_id")
        .join(per_task.fill_null(0), on="pair_id")
        .sort("pair_id")
    )


def run_export(root: Path) -> None:
    """Gold step 2: write gold/benchmark/examples.parquet with the source and target texts,
    gold/analytics/examples.parquet and pairs.parquet with the same keys and metrics but no
    text, which are the only gold files allowed in Git, and a manifest of the export.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    documents = select_documents(pl.read_parquet(layers.silver / "_catalog.parquet"))
    alignments = pl.read_parquet(layers.alignments / "pairs.parquet")
    pairs = pl.read_parquet(layers.pairs / "pairs.parquet")
    splits = pl.read_parquet(layers.pairs / "splits.parquet").select("pair_id", "split")
    examples_path = layers.alignments / "examples.parquet"
    examples = pl.scan_parquet(examples_path).drop(*TEXT_COLUMNS).collect()
    licenses = pl.read_parquet(layers.silver / "licenses.parquet")
    analytics = (
        attach_metadata(examples, alignments, documents)
        .join(attach_licenses(examples, alignments, licenses), on="example_id")
        .join(splits, on="pair_id")
        .join(text_analytics(examples_path), on="example_id", maintain_order="left")
    )
    (layers.gold / "benchmark").mkdir(parents=True, exist_ok=True)
    (layers.gold / "analytics").mkdir(parents=True, exist_ok=True)
    analytics.write_parquet(layers.gold / "analytics" / "examples.parquet")
    aligned_columns = pl.scan_parquet(examples_path).collect_schema().names()
    added_columns = [name for name in analytics.columns if name not in aligned_columns]
    (
        analytics.lazy()
        .join(
            pl.scan_parquet(examples_path, low_memory=True).select("example_id", *TEXT_COLUMNS),
            on="example_id",
            maintain_order="left",
        )
        .select(*aligned_columns, *added_columns)
        .sink_parquet(
            layers.gold / "benchmark" / "examples.parquet",
            row_group_size=PARQUET_ROW_GROUP_ROWS,
        )
    )
    pair_analytics(pairs, analytics, alignments).write_parquet(
        layers.gold / "analytics" / "pairs.parquet"
    )
    poppler = sorted(
        {
            str(load_diagnostics(layers, doc_id).get("text", {}).get("pdftotext") or "unknown")
            for doc_id in set(alignments["dissertation"])
            | set(alignments["autoreferat"].drop_nulls())
        }
    )
    if len(poppler) > 1:
        logger.warning("documents were extracted with several poppler versions: %s", poppler)
    counts = (
        analytics.group_by("split", "task", "dissertation_license_id", "autoreferat_license_id")
        .len()
        .sort("split", "task", "dissertation_license_id", "autoreferat_license_id")
    )
    manifest: dict[str, Any] = {
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "config_hash": file_digest(CONFIG_PATH),
        "catalog_revision": file_digest(layers.silver / "_catalog.parquet"),
        "pairs_revision": file_digest(layers.pairs / "pairs.parquet"),
        "poppler_versions": poppler,
        "examples": analytics.height,
        "pairs": alignments["autoreferat"].is_not_null().sum(),
        "single_dissertations": alignments["autoreferat"].is_null().sum(),
        "counts": [
            {
                "split": split,
                "task": task,
                "dissertation_license_id": dissertation_license,
                "autoreferat_license_id": autoreferat_license,
                "examples": count,
            }
            for split, task, dissertation_license, autoreferat_license, count in counts.iter_rows()
        ],
    }
    save_json(layers.gold / "benchmark" / "manifest.json", manifest)
    logger.info(
        "export: %d examples from %d pairs and single dissertations",
        analytics.height,
        alignments.height,
    )
