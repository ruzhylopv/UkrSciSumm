import itertools
import logging
import tomllib
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from ukrscisumm.edges import edge_features, score_edges, select_documents
from ukrscisumm.matching import PairOverrides, load_overrides
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import REPOSITORY_ROOT, load_settings
from ukrscisumm.storage import markdown_table, save_json, write_text

logger = logging.getLogger(__name__)

WITNESSES_PATH = REPOSITORY_ROOT / "config" / "witnesses.toml"
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


class Witness(BaseModel):
    """A real case of the first snapshot with the outcome the pipeline must produce.

    Attributes:
        case: Name of the case.
        items: Bronze items involved.
        expect: accepted_pair (an accepted pair joins documents of the two items), no_pair (none
            does), accepted_same_item (each item has an accepted pair of its own documents),
            unmatched (every dissertation and autoreferat of the items is unmatched), role (the
            file has the given role) or no_documents (no dissertation or autoreferat in silver).
        reason: Required unmatched reason, for unmatched.
        file: File name, for role.
        role: Expected role, for role.
    """

    case: str
    items: list[str]
    expect: str
    reason: str | None = None
    file: str | None = None
    role: str | None = None


def load_witnesses(path: Path = WITNESSES_PATH) -> list[Witness]:
    """Read the witness cases.

    Args:
        path: TOML file of [[witness]] tables.

    Returns:
        The witnesses, empty without a file.
    """
    if not path.exists():
        return []
    with path.open("rb") as file:
        return [Witness.model_validate(w) for w in tomllib.load(file).get("witness", [])]


def known_positives(documents: pl.DataFrame) -> pl.DataFrame:
    """Find the silver-standard positive pairs: items that hold exactly one dissertation and one
    autoreferat after ownership resolution.

    Args:
        documents: Documents from select_documents.

    Returns:
        Columns dissertation and autoreferat.
    """
    counts = documents.group_by("owner").agg(
        dissertations=(pl.col("role") == "dissertation").sum(),
        autoreferats=(pl.col("role") == "autoreferat").sum(),
    )
    single = counts.filter((pl.col("dissertations") == 1) & (pl.col("autoreferats") == 1))["owner"]
    owned = documents.filter(pl.col("owner").is_in(single.implode()))
    return (
        owned.filter(pl.col("role") == "dissertation")
        .select("owner", dissertation="doc_id")
        .join(
            owned.filter(pl.col("role") == "autoreferat").select("owner", autoreferat="doc_id"),
            on="owner",
        )
        .drop("owner")
    )


def same_day_negatives(documents: pl.DataFrame, positives: pl.DataFrame) -> pl.DataFrame:
    """Cross the dissertation of one known positive with the autoreferat of another that shares
    its council and defense year: the realistic confusions of a council that defends several
    works a day.

    Args:
        documents: Documents from select_documents.
        positives: Pairs from known_positives.

    Returns:
        Columns dissertation and autoreferat.
    """
    stated = documents.select("doc_id", "council", "defense_year")
    grouped = (
        positives.join(stated, left_on="autoreferat", right_on="doc_id")
        .drop_nulls(["council", "defense_year"])
        .group_by("council", "defense_year")
        .agg(pl.col("dissertation"), pl.col("autoreferat"))
    )
    rows = [
        {"dissertation": d, "autoreferat": a}
        for group in grouped.iter_rows(named=True)
        for (d, _), (_, a) in itertools.permutations(
            zip(group["dissertation"], group["autoreferat"], strict=True), 2
        )
    ]
    return pl.DataFrame(rows, schema={"dissertation": pl.String, "autoreferat": pl.String})


def calibration_set(
    layers: Layers, documents: pl.DataFrame, edges: pl.DataFrame, overrides: PairOverrides
) -> pl.DataFrame:
    """Build the labelled edges that thresholds are set on. Positives: same-item pairs of known
    positives, scored on the evidence of the PDFs only, since every repository field is identical
    on both sides by construction. Hard negatives: every other edge of a known positive's
    document (the same author in another item), and the same-day crosses. Overrides add labelled
    edges.

    Args:
        layers: Data layers.
        documents: Documents from select_documents.
        edges: Scored edges from the pair step.
        overrides: Manual decisions.

    Returns:
        The edges with columns label (True for a positive), kind and every feature and score.
    """
    positives = known_positives(documents)
    positive_pairs = set(positives.rows())
    members = {doc for pair in positive_pairs for doc in pair}
    labelled = edges.with_columns(
        label=pl.struct("dissertation", "autoreferat").map_elements(
            lambda pair: (pair["dissertation"], pair["autoreferat"]) in positive_pairs,
            return_dtype=pl.Boolean,
        ),
        involves=pl.col("dissertation").is_in(members) | pl.col("autoreferat").is_in(members),
    )
    base = labelled.filter(pl.col("label") | pl.col("involves")).with_columns(
        kind=pl.when(pl.col("label")).then(pl.lit("positive")).otherwise(pl.lit("negative_edge"))
    )
    crosses = same_day_negatives(documents, positives)
    extra = pl.concat(
        [
            crosses.with_columns(kind=pl.lit("negative_same_day"), label=pl.lit(False)),
            pl.DataFrame(
                [
                    {"dissertation": o.dissertation, "autoreferat": o.autoreferat}
                    for o in overrides.accept
                ],
                schema={"dissertation": pl.String, "autoreferat": pl.String},
            ).with_columns(kind=pl.lit("override_accept"), label=pl.lit(True)),
            pl.DataFrame(
                [
                    {"dissertation": o.dissertation, "autoreferat": o.autoreferat}
                    for o in overrides.reject
                ],
                schema={"dissertation": pl.String, "autoreferat": pl.String},
            ).with_columns(kind=pl.lit("override_reject"), label=pl.lit(False)),
        ]
    )
    known = set(documents["doc_id"])
    extra = extra.filter(
        pl.col("dissertation").is_in(known) & pl.col("autoreferat").is_in(known)
    ).unique(["dissertation", "autoreferat"])
    scored_extra = score_edges(
        edge_features(
            layers,
            documents,
            extra.select("dissertation", "autoreferat").with_columns(block=pl.lit("calibration")),
        )
    ).join(extra, on=["dissertation", "autoreferat"])
    both = pl.concat(
        [base.drop("involves").select(scored_extra.columns), scored_extra], how="vertical_relaxed"
    )
    return both.unique(["dissertation", "autoreferat"], keep="first", maintain_order=True)


def evaluate_calibration(calibration: pl.DataFrame) -> dict[str, Any]:
    """Measure the calibration set at the configured thresholds.

    Args:
        calibration: Set from calibration_set.

    Returns:
        Counts per kind, precision and recall at accept_score and review_score, the false
        accepts and the score quantiles of positives and negatives.
    """
    settings = load_settings().pairing
    result: dict[str, Any] = {
        "counts": dict(calibration.group_by("kind").len().sort("kind").iter_rows()),
        "thresholds": {},
    }
    for name, threshold in (
        ("accept_score", settings.accept_score),
        ("review_score", settings.review_score),
    ):
        predicted = calibration.filter(pl.col("score") >= threshold)
        true_positives = predicted.filter(pl.col("label")).height
        positives = calibration.filter(pl.col("label")).height
        result["thresholds"][name] = {
            "value": threshold,
            "predicted": predicted.height,
            "true_positives": true_positives,
            "false_accepts": predicted.height - true_positives,
            "precision": true_positives / predicted.height if predicted.height else None,
            "recall": true_positives / positives if positives else None,
        }
    for label, name in ((True, "positives"), (False, "negatives")):
        scores = calibration.filter(pl.col("label") == label)["score"]
        result[f"{name}_quantiles"] = (
            {str(q): scores.quantile(q) for q in QUANTILES} if scores.len() else {}
        )
    result["false_accepts"] = (
        calibration.filter(~pl.col("label") & (pl.col("score") >= settings.accept_score))
        .select("dissertation", "autoreferat", "kind", "score")
        .to_dicts()
    )
    return result


def evaluate_witnesses(
    witnesses: list[Witness],
    catalog: pl.DataFrame,
    pairs: pl.DataFrame,
    unmatched: pl.DataFrame,
) -> list[dict[str, Any]]:
    """Check every witness case against the outputs of the pair step.

    Args:
        witnesses: Cases from the witness config.
        catalog: The silver catalog.
        pairs: silver/pairs/pairs.parquet.
        unmatched: silver/pairs/unmatched.parquet.

    Returns:
        Per witness: case, expectation, is_present (every item is in the data root), is_ok and a
        detail.
    """
    owners = dict(
        catalog.filter(pl.col("is_owner") & pl.col("doc_id").is_not_null())
        .select("doc_id", "owner")
        .iter_rows()
    )
    roles = dict(
        catalog.filter(pl.col("is_owner") & pl.col("doc_id").is_not_null())
        .select("doc_id", "role")
        .iter_rows()
    )
    accepted = [
        (owners[d], owners[a])
        for d, a in pairs.filter(pl.col("decision") == "accepted")
        .select("dissertation", "autoreferat")
        .rows()
    ]
    reasons = {row["owner"]: [] for row in unmatched.iter_rows(named=True)}
    for row in unmatched.iter_rows(named=True):
        reasons[row["owner"]].append(row["reason"])
    results = []
    present_items = set(catalog["item"])
    for witness in witnesses:
        items = set(witness.items)
        text_docs = [
            d
            for d, owner in owners.items()
            if owner in items and roles[d] in ("dissertation", "autoreferat")
        ]
        if not items <= present_items:
            results.append(
                {
                    "case": witness.case,
                    "expect": witness.expect,
                    "is_present": False,
                    "is_ok": None,
                    "detail": "items missing from the data root",
                }
            )
            continue
        cross = [(d, a) for d, a in accepted if d in items and a in items and d != a]
        if witness.expect == "accepted_pair":
            ok = bool(cross)
            detail = f"{len(cross)} accepted pairs between the items"
        elif witness.expect == "no_pair":
            ok = not cross
            detail = f"cross pairs: {cross}"
        elif witness.expect == "accepted_same_item":
            ok = all((item, item) in accepted for item in items)
            detail = (
                f"same-item pairs: {[item for item in sorted(items) if (item, item) in accepted]}"
            )
        elif witness.expect == "unmatched":
            wanted = witness.reason
            found = [reason for owner in items for reason in reasons.get(owner, [])]
            ok = (
                bool(text_docs)
                and len(found) == len(text_docs)
                and (wanted is None or all(r == wanted for r in found))
            )
            detail = f"{len(text_docs)} documents, reasons {found}"
        elif witness.expect == "role":
            rows = catalog.filter(
                pl.col("item").is_in(witness.items) & (pl.col("file") == witness.file)
            )
            found_role = rows["role"][0] if rows.height else None
            ok = found_role == witness.role
            detail = f"{witness.file}: {found_role}"
        else:
            ok = not text_docs
            detail = f"{len(text_docs)} dissertations or autoreferats"
        results.append(
            {
                "case": witness.case,
                "expect": witness.expect,
                "is_present": True,
                "is_ok": ok,
                "detail": detail,
            }
        )
    return results


def run_pairing_eval(root: Path, output: Path) -> None:
    """Score the calibration set and the witness cases of a data root and write the report to
    output as metrics.json and report.md.

    Args:
        root: Data root with the outputs of the pair step.
        output: Folder of the report.
    """
    layers = Layers(root)
    catalog = pl.read_parquet(layers.silver / "_catalog.parquet")
    documents = select_documents(catalog)
    edges = pl.read_parquet(layers.pairs / "edges.parquet")
    pairs = pl.read_parquet(layers.pairs / "pairs.parquet")
    unmatched = pl.read_parquet(layers.pairs / "unmatched.parquet")
    calibration = calibration_set(layers, documents, edges, load_overrides())
    metrics = evaluate_calibration(calibration)
    witnesses = evaluate_witnesses(load_witnesses(), catalog, pairs, unmatched)
    save_json(output / "metrics.json", {"calibration": metrics, "witnesses": witnesses})
    calibration.write_parquet(output / "calibration.parquet")
    thresholds = metrics["thresholds"]
    lines = [
        "# Pairing evaluation",
        "",
        f"Root: `{root}`. Calibration edges by kind: {metrics['counts']}.",
        "",
        *markdown_table(
            ["threshold", "value", "predicted", "false accepts", "precision", "recall"],
            [
                [name, t["value"], t["predicted"], t["false_accepts"], t["precision"], t["recall"]]
                for name, t in thresholds.items()
            ],
        ),
        "",
        "## Witnesses",
        "",
        *markdown_table(
            ["case", "expected", "present", "ok", "detail"],
            [[w["case"], w["expect"], w["is_present"], w["is_ok"], w["detail"]] for w in witnesses],
        ),
    ]
    write_text(output / "report.md", "\n".join(lines) + "\n")
    logger.info("pairing evaluation: %s", output / "report.md")
