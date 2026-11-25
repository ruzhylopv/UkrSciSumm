import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl

from ukrscisumm.classify import read_bronze_items
from ukrscisumm.fetch import is_pdf
from ukrscisumm.models import (
    DocumentCheck,
    DocumentMeta,
    DocumentRecord,
    DocumentText,
)
from ukrscisumm.pipeline import TEXT_ROLES, Layers, document_id, load_diagnostics
from ukrscisumm.storage import load_json, load_json_if_exists

logger = logging.getLogger(__name__)

READ_THREADS = 16
FILE_COLUMNS = {
    "item": pl.String,
    "repository": pl.String,
    "api_base": pl.String,
    "item_uuid": pl.String,
    "role_guess": pl.String,
    "file": pl.String,
    "format": pl.String,
    "bytes": pl.Int64,
    "sha256": pl.String,
}
DOCUMENT_COLUMNS = {
    "doc_id": pl.String,
    "owner": pl.String,
    "is_owner": pl.Boolean,
    "also_in": pl.List(pl.String),
    "role": pl.String,
    "decided_by": pl.String,
    "conflict": pl.Boolean,
    "pages": pl.Int64,
    "status": pl.String,
    "quarantine_stage": pl.String,
    "quarantine_reason": pl.String,
    "language": pl.String,
    "ukrainian_share": pl.Float64,
    "dc_language": pl.String,
    "is_identity_ok": pl.Boolean,
    "flagged": pl.List(pl.String),
    "author_key": pl.String,
    "author_key_repository": pl.String,
    "author_key_pdf": pl.String,
    "title_key": pl.String,
    "title_key_repository": pl.String,
    "title_key_pdf": pl.String,
    "supervisor_key": pl.String,
    "udc_key": pl.String,
    "title_pdf": pl.String,
    "author_full": pl.String,
    "supervisor": pl.String,
    "udc": pl.String,
    "defense_year": pl.Int64,
    "defense_date": pl.String,
    "degree_level": pl.String,
    "specialty_code": pl.String,
    "council": pl.String,
    "field": pl.String,
    "collection_path": pl.String,
    "chapters": pl.Int64,
    "toc_chapters": pl.Int64,
    "summaries": pl.Int64,
    "stated_chapters": pl.Int64,
}
META_VALUES = (
    "title_pdf",
    "author_full",
    "supervisor",
    "udc",
    "defense_date",
    "degree_level",
    "specialty_code",
    "council",
    "field",
    "collection_path",
)


def meta_value(meta: DocumentMeta, name: str) -> Any:
    """Read the value of a metadata field of a document.

    Args:
        meta: The document's metadata.
        name: Field name.

    Returns:
        The value, None when the document does not state the field.
    """
    field = getattr(meta, name)
    return field.value if field else None


def describe_document(layers: Layers, doc_id: str) -> dict[str, Any]:
    """Collect what the silver steps recorded about one document into catalog columns. A step
    that has not run for the document leaves its columns empty.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Catalog columns of the document.
    """
    folder = layers.documents / doc_id
    record = DocumentRecord.model_validate(load_json(folder / "document.json"))
    row: dict[str, Any] = {
        "doc_id": doc_id,
        "owner": record.owner,
        "role": record.role,
        "decided_by": record.decided_by,
        "conflict": record.conflict,
        "pages": record.pages,
        "holders": [record.owner, *record.also_in],
    }
    if record.role not in TEXT_ROLES:
        return row | {"status": "skipped"}
    quarantine = load_json_if_exists(layers.quarantine / f"{doc_id}.json")
    if quarantine:
        row |= {"quarantine_stage": quarantine["stage"], "quarantine_reason": quarantine["reason"]}
    text = load_json_if_exists(folder / "text.json")
    if text:
        parsed_text = DocumentText.model_validate(text)
        row |= {
            "language": parsed_text.language,
            "ukrainian_share": parsed_text.language_shares.get("uk", 0.0),
        }
    meta = load_json_if_exists(folder / "meta.json")
    if meta:
        parsed = DocumentMeta.model_validate(meta)
        row |= parsed.keys.model_dump(exclude={"udc"})
        row |= {name: meta_value(parsed, name) for name in META_VALUES}
        row |= {"udc": parsed.keys.udc, "dc_language": meta_value(parsed, "language")}
        row |= {"defense_year": meta_value(parsed, "defense_year")}
    check = load_json_if_exists(folder / "check.json")
    if check:
        parsed_check = DocumentCheck.model_validate(check)
        row |= {"is_identity_ok": parsed_check.is_identity_ok, "flagged": parsed_check.flagged}
    row["status"] = "quarantined" if quarantine else "ok" if check else "incomplete"
    structure = load_diagnostics(layers, doc_id).get("structure", {})
    row |= {
        "chapters": structure.get("chapters"),
        "toc_chapters": structure.get("toc_chapters"),
        "stated_chapters": structure.get("stated_chapters"),
        "summaries": len(structure.get("chapter_summaries", [])) if structure else None,
    }
    return row


def write_catalog(layers: Layers) -> pl.DataFrame:
    """Write silver/_catalog.parquet, one row per bronze file, so every file is accounted for: a
    PDF with its document and, for a dissertation or an autoreferat, its outcome and match keys;
    a .doc or a video with its format only; an item without files as one row of format none. The
    document columns repeat on every holder of a shared PDF, which is_owner tells apart.

    Args:
        layers: Data layers.

    Returns:
        The catalog.
    """
    items = read_bronze_items(layers)
    doc_ids = sorted(
        {
            document_id(file.sha256)
            for item in items
            for file in item.receipt.files
            if is_pdf(file.name)
        }
    )
    with ThreadPoolExecutor(READ_THREADS) as executor:
        documents = dict(
            zip(doc_ids, executor.map(partial(describe_document, layers), doc_ids), strict=True)
        )
    rows = []
    for item in items:
        receipt = item.receipt
        base: dict[str, Any] = {
            "item": item.item,
            "repository": urlparse(receipt.api_base).netloc,
            "api_base": receipt.api_base,
            "item_uuid": receipt.item_uuid,
            "role_guess": item.role_guess,
        }
        if not receipt.files:
            rows.append({**base, "format": "none"})
        for file in receipt.files:
            row = {
                **base,
                "file": file.name,
                "format": Path(file.name).suffix.lower().lstrip(".") or "unknown",
                "bytes": file.bytes,
                "sha256": file.sha256,
            }
            if is_pdf(file.name):
                document = documents[document_id(file.sha256)]
                row |= document | {
                    "is_owner": document["owner"] == item.item,
                    "also_in": [holder for holder in document["holders"] if holder != item.item],
                }
            rows.append(row)
    schema = FILE_COLUMNS | DOCUMENT_COLUMNS
    catalog = pl.DataFrame([{key: row.get(key) for key in schema} for row in rows], schema=schema)
    layers.silver.mkdir(parents=True, exist_ok=True)
    catalog.write_parquet(layers.silver / "_catalog.parquet")
    return catalog


def run_catalog(root: Path) -> None:
    """Step 6: write silver/_catalog.parquet from everything the earlier steps recorded.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    catalog = write_catalog(layers)
    documents = catalog.filter(pl.col("doc_id").is_not_null()).unique("doc_id")
    logger.info(
        "catalog: %d files of %d items, %d documents: %s",
        catalog.height,
        catalog["item"].n_unique(),
        documents.height,
        dict(documents.group_by("status").len().sort("status").iter_rows()),
    )
