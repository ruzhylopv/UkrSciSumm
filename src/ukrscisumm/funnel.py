import datetime
import logging
from pathlib import Path
from typing import Any

import polars as pl

from ukrscisumm.fetch import doc_id_of
from ukrscisumm.models import Receipt
from ukrscisumm.pipeline import Layers, item_roles, load_stage, quarantined_at
from ukrscisumm.storage import load_json, load_json_if_exists, markdown_table, save_json, write_text

logger = logging.getLogger(__name__)

LAYERS = ("input", "bronze", "roles", "text", "structure", "gate")


def map_doc_ids(layers: Layers, urls: list[str]) -> dict[str, str]:
    """Find the document id of every URL. A fetched item is found by the URL its receipt was given
    (a hdl.handle.net link only says which repository it is in once resolved); one not fetched
    yet gets the id its URL would have.

    Args:
        layers: Data layers.
        urls: Item URLs.

    Returns:
        Document id per URL.
    """
    fetched = {}
    for path in sorted(layers.bronze.glob("*/receipt.json")):
        receipt = Receipt.model_validate(load_json(path))
        fetched[receipt.given_url] = fetched[receipt.handle_url] = path.parent.name
    return {url: fetched.get(url) or doc_id_of(url) for url in urls}


def stage_reasons(layers: Layers, stage: str) -> pl.DataFrame:
    """Read why documents were lost at a step from the outcomes run_step recorded.

    Args:
        layers: Data layers.
        stage: Step name.

    Returns:
        Columns doc_id and {stage} (the reason, null for documents that went on).
    """
    outcomes = load_stage(layers, stage)
    reasons = [None if outcome["status"] == "ok" else outcome["reason"] for outcome in outcomes]
    return pl.DataFrame(
        {"doc_id": [outcome["doc_id"] for outcome in outcomes], stage: reasons},
        schema={"doc_id": pl.String, stage: pl.String},
    ).with_columns(pl.lit(True).alias(f"{stage}_ran"))


def text_reasons(layers: Layers) -> pl.DataFrame:
    """Read why paired items lost a document at the text step, which runs per document: an item
    is lost when its dissertation or autoreferat is quarantined, and the step has run for it once
    both documents have a text.json or a quarantine record.

    Args:
        layers: Data layers.

    Returns:
        Columns doc_id (the item), text (the reasons per role, null for items that went on) and
        text_ran.
    """
    rows = []
    for item, roles in item_roles(layers).items():
        documents = roles.documents
        stages = {role: quarantined_at(layers, doc_id) for role, doc_id in documents.items()}
        reasons = [
            f"{role}: {load_json(layers.quarantine / f'{documents[role]}.json')['reason']}"
            for role, stage in stages.items()
            if stage == "text"
        ]
        has_run = all(
            stage == "text" or (layers.documents / documents[role] / "text.json").exists()
            for role, stage in stages.items()
        )
        rows.append(
            {
                "doc_id": item,
                "text": "; ".join(reasons) or None,
                "text_ran": True if has_run else None,
            }
        )
    schema = {"doc_id": pl.String, "text": pl.String, "text_ran": pl.Boolean}
    return pl.DataFrame(rows, schema=schema)


def gate_reasons(layers: Layers) -> pl.DataFrame:
    """Read why documents failed the gate from silver/_gate.json.

    Args:
        layers: Data layers.

    Returns:
        Columns doc_id, gate (the failed checks, null for a pass) and gate_ran.
    """
    documents = (load_json_if_exists(layers.silver / "_gate.json") or {}).get("documents", {})
    return pl.DataFrame(
        {
            "doc_id": list(documents),
            "gate": [None if r["passed"] else ", ".join(r["failed"]) for r in documents.values()],
        },
        schema={"doc_id": pl.String, "gate": pl.String},
    ).with_columns(pl.lit(True).alias("gate_ran"))


def build_funnel(root: Path, urls: list[str]) -> dict[str, Any]:
    """Count how many documents of a handle list survive each layer, from what is on disk.

    Every document is lost at the first layer that rejected it: bronze when not fetched, a step
    that quarantined it or failed on it, or the gate. A step that has not run since step 1 also
    loses the document, with that as the reason. The text step runs per document; an item is
    lost there when one of its two documents is.

    Args:
        root: Data root.
        urls: Unique item URLs of the handle list.

    Returns:
        counts per layer, lost documents per layer with their reasons, and those that passed.
    """
    layers = Layers(root)
    ids = map_doc_ids(layers, urls)
    documents = pl.DataFrame({"url": list(ids), "doc_id": list(ids.values())}).unique(
        "doc_id", keep="first", maintain_order=True
    )
    documents = documents.with_columns(
        pl.Series(
            "bronze",
            [
                None if (layers.bronze / d / "receipt.json").exists() else "not fetched"
                for d in documents["doc_id"]
            ],
            dtype=pl.String,
        )
    )
    for stage, reasons in [
        ("roles", stage_reasons(layers, "roles")),
        ("text", text_reasons(layers)),
        ("structure", stage_reasons(layers, "structure")),
        ("gate", gate_reasons(layers)),
    ]:
        documents = documents.join(reasons, on="doc_id", how="left").with_columns(
            pl.when(pl.col(f"{stage}_ran").is_null())
            .then(pl.lit(f"step {stage} not run"))
            .otherwise(pl.col(stage))
            .alias(stage)
        )
    lost_layers = LAYERS[1:]
    documents = documents.with_columns(
        lost_at=pl.coalesce(
            pl.when(pl.col(layer).is_not_null()).then(pl.lit(layer)) for layer in lost_layers
        ),
        reason=pl.coalesce(pl.col(layer) for layer in lost_layers),
    )
    lost_counts = dict(documents.group_by("lost_at").len().iter_rows())
    counts, alive = {"input": documents.height}, documents.height
    for layer in lost_layers:
        alive -= lost_counts.get(layer, 0)
        counts[layer] = alive
    lost = {
        layer: documents.filter(pl.col("lost_at") == layer)
        .select("doc_id", "url", "reason")
        .to_dicts()
        for layer in lost_layers
        if lost_counts.get(layer)
    }
    passed = sorted(documents.filter(pl.col("lost_at").is_null())["doc_id"].to_list())
    return {"counts": counts, "lost": lost, "passed": passed}


def funnel_markdown(report: dict[str, Any]) -> str:
    """Render the funnel report as Markdown.

    Args:
        report: Report from build_funnel with the handles file and time.

    Returns:
        The Markdown report.
    """
    counts = report["counts"]
    rows = [
        [layer, counts[layer], "" if i == 0 else counts[LAYERS[i - 1]] - counts[layer]]
        for i, layer in enumerate(LAYERS)
    ]
    lines = [
        f"# Funnel: {report['handles']}",
        "",
        report["at"],
        "",
        *markdown_table(["layer", "docs", "lost"], rows),
    ]
    for layer, lost in report["lost"].items():
        lines += ["", f"## lost at {layer}", *[f"- {x['doc_id']}: {x['reason']}" for x in lost]]
    lines += ["", "## passed the gate", *[f"- {doc_id}" for doc_id in report["passed"]]]
    return "\n".join(lines) + "\n"


def write_funnel(root: Path, handles: Path, urls: list[str]) -> None:
    """Write silver/_funnel.json and silver/_funnel.md for a handle list and log the funnel.

    Args:
        root: Data root.
        handles: The handle list file.
        urls: Unique item URLs of the handle list.
    """
    layers = Layers(root)
    report: dict[str, Any] = {
        "handles": str(handles),
        "at": datetime.datetime.now().isoformat(timespec="seconds"),
        **build_funnel(root, urls),
    }
    save_json(layers.silver / "_funnel.json", report)
    write_text(layers.silver / "_funnel.md", funnel_markdown(report))
    counts, width = report["counts"], max(map(len, LAYERS))
    logger.info("funnel for %s", report["handles"])
    for i, layer in enumerate(LAYERS):
        drop = counts[LAYERS[i - 1]] - counts[layer] if i else 0
        logger.info(
            "  %s  %4d%s", layer.ljust(width), counts[layer], f"   (-{drop})" if drop else ""
        )
    for layer, lost in report["lost"].items():
        for x in lost:
            logger.info("  lost at %s  %s: %s", layer.ljust(width), x["doc_id"], x["reason"])
    logger.info("report: %s", layers.silver / "_funnel.md")
