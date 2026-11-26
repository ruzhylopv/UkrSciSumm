import gzip
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl

from ukrscisumm.models import HarvestReceipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.storage import load_json, markdown_table, save_json, write_text

logger = logging.getLogger(__name__)

VALUE_SEPARATOR = " | "
TEXT_COLUMNS = (
    "type",
    "titles",
    "bibliographic",
    "abstract",
    "degree",
    "collection_path",
    "rights",
)
RIGHTS_FIELDS = ["dc.rights", "dc.rights.uri", "dc.rights.license"]
CATALOG_COLUMNS = (
    "repository",
    "api_root",
    "uuid",
    "handle",
    "title",
    "type",
    "authors",
    "date_issued",
    "language",
    "collection_path",
)

AUTOREFERAT = (
    r"автореф|autoref|abstract\s+of\s+(the\s+|a\s+)?(thesis|dissertation)|synopsis"
    r"|\bреферат\w*\s+(дисерт|диссерт)"
)
DISSERTATION = (
    r"дисертац|диссертац|dissertation|кваліфікаційн\w*\s+науков\w*\s+прац|на\s+правах\s+рукопису"
)
SCIENTIFIC_DEGREE = r"кандидат|доктор|candidate|doctor|phd|дисерт|диссерт|dissert"
BOTH_ROLES = (
    r"(дисерт|диссерт)\w*\s+(та|і|й|и|and)\s+автореф|автореф\w*\s+(та|і|й|и|and)\s+(дисерт|диссерт)"
)
DEGREE_PHRASE = (
    r"(на\s+здобуття|на\s+соискание|for\s+the\s+degree)[^|]{0,80}?"
    r"(кандидат|доктор|candidate|doctor|філософ|philosophy)"
)

PRIMARY_SIGNALS = {
    "type_dissertation": (("type",), SCIENTIFIC_DEGREE),
    "type_autoreferat": (("type",), AUTOREFERAT),
    "degree_field": (("degree",), SCIENTIFIC_DEGREE),
    "title_autoreferat": (("titles",), AUTOREFERAT),
    "title_dissertation": (("titles",), DISSERTATION),
    "degree_phrase": (("titles", "bibliographic"), DEGREE_PHRASE),
}
SECONDARY_SIGNALS = {
    "bibliographic_mention": (
        ("bibliographic",),
        r"\bдис\.|\bдисс\.|" + AUTOREFERAT + "|" + DISSERTATION,
    ),
    "place_council": (
        ("collection_path",),
        r"дисерт|диссерт|dissert|автореф|autoref"
        r"|(спеціалізован|разов)\w*\s+(спеціалізован\w*\s+)?вчен\w*\s+рад"
        r"|специализированн\w*\s+учен\w*\s+совет|specialized\s+(academic\s+)?council"
        r"|\b[ДКС]Ф?\s?\d{2}\.\d{3}\.\d{2,3}\b",
    ),
    "place_specialty": (("collection_path",), r"(^|>\s*)\d{2}\.\d{2}\.\d{2}\b"),
    "abstract_mention": (("abstract",), AUTOREFERAT + "|" + DISSERTATION + "|" + DEGREE_PHRASE),
    "type_abstract": (("type",), r"^\s*abstract\s*$"),
}
EXCLUSIONS = {
    "excluded_student": (
        ("type", "collection_path"),
        r"бакалавр|магістр|магістер|магистр|master|bachelor|diplom|дипломн|курсов"
        r"|випускн\w*\s+(кваліфікаційн\w*\s+)?робот|кваліфікаційн\w*\s+випускн|студент",
    ),
    "excluded_conference": (
        ("type", "collection_path"),
        r"\bтези|\bтезисы|conference|конференц|proceedings|симпозі|семінар|форум"
        r"|науков\w*\s+заход|читан|кругл\w*\s+стол|кругл\w*\s+стіл",
    ),
    "excluded_review": (("titles",), r"^\s*(відгук|відзив|рецензі|отзыв|review)"),
}
SIGNALS = PRIMARY_SIGNALS | SECONDARY_SIGNALS


def joined(metadata: dict[str, list[str]], fields: list[str]) -> str:
    """Join the values of metadata fields into one string.

    Args:
        metadata: Field -> list of values.
        fields: Fields to join, in order.

    Returns:
        The values separated by « | », empty without any.
    """
    return VALUE_SEPARATOR.join(value for field in fields for value in metadata.get(field, []))


def catalog_row(
    item: dict[str, Any], receipt: HarvestReceipt, collections: dict[str, dict[str, str]]
) -> dict[str, str]:
    """Flatten one harvested item into the text columns the prefilter reads.

    Args:
        item: Harvested item record.
        receipt: Harvest receipt of its repository.
        collections: Collection uuid -> {"handle", "name", "path"} of its repository.

    Returns:
        Column -> text, every value a string, empty when the item has no such field.
    """
    metadata = item["metadata"]
    first = {field: (metadata.get(field) or [""])[0] for field in metadata}
    relations = sorted(field for field in metadata if field.startswith("dc.relation"))
    return {
        "repository": urlparse(receipt.api_root).netloc,
        "api_root": receipt.api_root,
        "uuid": item["uuid"],
        "handle": item.get("handle") or "",
        "title": first.get("dc.title", ""),
        "type": joined(metadata, ["dc.type"]),
        "authors": joined(metadata, ["dc.contributor.author"]),
        "date_issued": first.get("dc.date.issued", ""),
        "language": first.get("dc.language.iso", ""),
        "collection_path": collections.get(item.get("collection") or "", {}).get("path", ""),
        "titles": joined(metadata, ["dc.title", "dc.title.alternative"]),
        "bibliographic": joined(metadata, ["dc.identifier.citation", "dc.description", *relations]),
        "abstract": joined(metadata, ["dc.description.abstract"]),
        "degree": joined(metadata, sorted(field for field in metadata if "degree" in field)),
        "rights": joined(metadata, RIGHTS_FIELDS),
    }


def finished_repositories(layers: Layers) -> list[Path]:
    """List the metadata folders of repositories whose harvest finished.

    Args:
        layers: Data layers.

    Returns:
        Folders holding receipt.json, sorted by name.
    """
    return sorted(path.parent for path in layers.metadata.glob("*/receipt.json"))


def load_harvest(layers: Layers) -> pl.DataFrame:
    """Read every finished harvest into one table, one row per item.

    Args:
        layers: Data layers.

    Returns:
        The catalog columns and the signal text columns, all strings.
    """
    rows = []
    for folder in finished_repositories(layers):
        receipt = HarvestReceipt.model_validate(load_json(folder / "receipt.json"))
        collections = load_json(folder / "collections.json")
        with gzip.open(folder / "items.jsonl.gz", "rt", encoding="utf-8") as file:
            rows += [catalog_row(json.loads(line), receipt, collections) for line in file]
        logger.info("%s: %d items loaded", receipt.api_root, receipt.items)
    columns = dict.fromkeys(CATALOG_COLUMNS + TEXT_COLUMNS)
    return pl.DataFrame(rows, schema={column: pl.String for column in columns})


def matches(columns: tuple[str, ...], pattern: str) -> pl.Expr:
    """Build an expression that is true where any of the columns matches a pattern, ignoring case.

    Args:
        columns: Text columns searched together.
        pattern: Rust regular expression.

    Returns:
        A boolean expression.
    """
    text = pl.concat_str([pl.col(column) for column in columns], separator=VALUE_SEPARATOR)
    return text.str.contains(f"(?i){pattern}").fill_null(False)


def flag_candidates(catalog: pl.DataFrame) -> pl.DataFrame:
    """Flag the items that may be a dissertation or an autoreferat, favouring recall.

    Primary signals sit on the item's own metadata (type, title, degree fields, a degree phrase)
    and keep an item even in a student collection. Secondary signals (a bibliographic mention,
    a council or specialty collection, the abstract) keep it unless the type or collection marks
    student work or conference abstracts. A bare «Abstract» type is only secondary, since it
    means conference abstracts in some repositories and autoreferats in others. A title starting
    like a review drops the item either way. The role guess
    prefers the item's own metadata and falls back to the collection path unless it holds both
    kinds («Дисертації та автореферати»); the autoreferat marker goes first, since autoreferat
    titles and collections also say «дисертацій».

    Args:
        catalog: Catalog with the signal text columns, see load_harvest.

    Returns:
        The catalog with one boolean column per signal and exclusion, signals (names of the
        fired signals), role_guess (dissertation, autoreferat or unknown) and is_candidate.
    """
    own_text = ("type", "titles", "bibliographic", "degree")
    flagged = catalog.with_columns(
        *(matches(columns, pattern).alias(name) for name, (columns, pattern) in SIGNALS.items()),
        *(matches(columns, pattern).alias(name) for name, (columns, pattern) in EXCLUSIONS.items()),
        matches(own_text, AUTOREFERAT).alias("own_autoreferat"),
        (
            matches(own_text, DISSERTATION)
            | pl.col("type").str.contains(f"(?i){SCIENTIFIC_DEGREE}")
            | pl.col("degree").str.contains(f"(?i){SCIENTIFIC_DEGREE}")
        ).alias("own_dissertation"),
        matches(("collection_path",), AUTOREFERAT).alias("place_autoreferat"),
        matches(("collection_path",), DISSERTATION).alias("place_dissertation"),
        matches(("collection_path",), BOTH_ROLES).alias("place_both"),
    )
    is_primary = pl.any_horizontal(*PRIMARY_SIGNALS)
    is_secondary = pl.any_horizontal(*SECONDARY_SIGNALS)
    return flagged.with_columns(
        pl.concat_list([pl.when(pl.col(name)).then(pl.lit(name)) for name in SIGNALS])
        .list.drop_nulls()
        .alias("signals"),
        pl.when("own_autoreferat")
        .then(pl.lit("autoreferat"))
        .when("own_dissertation")
        .then(pl.lit("dissertation"))
        .when(pl.col("place_autoreferat") & ~pl.col("place_both"))
        .then(pl.lit("autoreferat"))
        .when(pl.col("place_dissertation") & ~pl.col("place_autoreferat"))
        .then(pl.lit("dissertation"))
        .otherwise(pl.lit("unknown"))
        .alias("role_guess"),
        (
            (
                is_primary
                | (is_secondary & ~pl.col("excluded_student") & ~pl.col("excluded_conference"))
            )
            & ~pl.col("excluded_review")
        ).alias("is_candidate"),
        (pl.col("rights").str.len_chars() > 0).alias("has_rights"),
    ).drop(
        "own_autoreferat",
        "own_dissertation",
        "place_autoreferat",
        "place_dissertation",
        "place_both",
    )


def summarize_candidates(
    flagged: pl.DataFrame, layers: Layers
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Count candidates per repository, per signal and items dropped per exclusion.

    Args:
        flagged: Output of flag_candidates.
        layers: Data layers.

    Returns:
        Per repository: items, expected, candidates, and candidates per role guess. Per signal:
        candidates it fired on and candidates it alone fired on; per exclusion: items with a
        signal it dropped. And the metadata folders of unfinished harvests.
    """
    receipts = {
        receipt.api_root: receipt
        for receipt in (
            HarvestReceipt.model_validate(load_json(folder / "receipt.json"))
            for folder in finished_repositories(layers)
        )
    }
    candidates = flagged.filter("is_candidate")
    roles = candidates.pivot(
        on="role_guess", index="api_root", values="uuid", aggregate_function="len"
    ).fill_null(0)
    per_repository = (
        flagged.group_by("api_root")
        .agg(
            pl.len().alias("items"),
            pl.col("is_candidate").sum().alias("candidates"),
            (pl.col("is_candidate") & pl.col("has_rights")).sum().alias("candidates_with_rights"),
        )
        .join(roles, on="api_root", how="left")
        .fill_null(0)
        .with_columns(
            pl.col("api_root")
            .replace_strict({root: r.expected for root, r in receipts.items()}, default=0)
            .alias("expected")
        )
        .sort("api_root")
    )
    per_signal = [
        {
            "signal": name,
            "candidates": candidates[name].sum(),
            "alone": candidates.filter(pl.col("signals").list.len() == 1)[name].sum(),
        }
        for name in SIGNALS
    ]
    has_signal = pl.any_horizontal(*SIGNALS) & ~pl.col("is_candidate")
    per_signal += [
        {"signal": name, "dropped": flagged.filter(has_signal & pl.col(name)).height}
        for name in EXCLUSIONS
    ]
    unfinished = sorted(
        path.name
        for path in layers.metadata.glob("*")
        if path.is_dir() and not (path / "receipt.json").exists()
    )
    return per_repository.to_dicts(), per_signal, unfinished


def write_prefilter_report(flagged: pl.DataFrame, layers: Layers) -> dict[str, Any]:
    """Write bronze/_prefilter/report.json and report.md: candidates per repository and role,
    how many candidates each signal fired on and on how many it was the only one, how many items
    each exclusion dropped, and the repositories whose harvest has not finished.

    Args:
        flagged: Output of flag_candidates.
        layers: Data layers.

    Returns:
        The report as written to report.json.
    """
    per_repository, per_signal, unfinished = summarize_candidates(flagged, layers)
    report = {
        "items": flagged.height,
        "candidates": int(flagged["is_candidate"].sum()),
        "repositories": per_repository,
        "signals": per_signal,
        "unfinished": unfinished,
    }
    save_json(layers.prefilter / "report.json", report)
    roles = ["dissertation", "autoreferat", "unknown"]
    lines = [
        "# Prefilter",
        "",
        f"{report['candidates']} candidates of {report['items']} items.",
        "",
        *markdown_table(
            ["repository", "expected", "items", "candidates", "with dc.rights", *roles],
            [
                [
                    row["api_root"],
                    row["expected"],
                    row["items"],
                    row["candidates"],
                    row["candidates_with_rights"],
                ]
                + [row.get(role, 0) for role in roles]
                for row in per_repository
            ],
        ),
        "",
        "With dc.rights: candidates whose item metadata states `dc.rights`, `dc.rights.uri` or "
        "`dc.rights.license`, a lower bound on stated licenses since bundle and bitstream licenses "
        "are fetched later.",
        "",
        "Signals: candidates each one fired on, and on how many it was the only one. "
        "Exclusions: items with a signal they dropped.",
        "",
        *markdown_table(
            ["signal", "candidates", "alone", "dropped"],
            [
                [
                    row["signal"],
                    row.get("candidates", ""),
                    row.get("alone", ""),
                    row.get("dropped", ""),
                ]
                for row in per_signal
            ],
        ),
        "",
        "Unfinished harvests: " + (", ".join(unfinished) or "none"),
    ]
    write_text(layers.prefilter / "report.md", "\n".join(lines) + "\n")
    return report


def run_prefilter(root: Path) -> pl.DataFrame:
    """Bronze: flag dissertation and autoreferat candidates among the harvested items and
    write bronze/_prefilter/catalog.parquet with every item, its signals and is_candidate, plus
    the report.

    Args:
        root: Data root.

    Returns:
        The flagged catalog.
    """
    layers = Layers(root)
    flagged = flag_candidates(load_harvest(layers))
    layers.prefilter.mkdir(parents=True, exist_ok=True)
    flagged.drop("titles", "bibliographic", "abstract", "degree", "rights").write_parquet(
        layers.prefilter / "catalog.parquet"
    )
    report = write_prefilter_report(flagged, layers)
    logger.info(
        "prefilter: %d candidates of %d items -> %s",
        report["candidates"],
        report["items"],
        layers.prefilter,
    )
    return flagged
