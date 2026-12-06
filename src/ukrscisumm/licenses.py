import datetime
import hashlib
import logging
import re
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl
from pydantic import BaseModel

from ukrscisumm.fetch import PoliteSession, download_bitstream, hal_list
from ukrscisumm.meta import dublin_core
from ukrscisumm.models import FileReceipt, LicenseReceipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import REPOSITORY_ROOT, FetchSettings, load_settings
from ukrscisumm.storage import load_json, load_json_if_exists, save_json

logger = logging.getLogger(__name__)

LICENSES_PATH = REPOSITORY_ROOT / "config" / "licenses.toml"
DOWNLOADED_BUNDLES = ("LICENSE", "CC-LICENSE")
ALL_RIGHTS_RESERVED = "all-rights-reserved"
UNKNOWN = "unknown"
CREATIVE_COMMONS = re.compile(
    r"creativecommons\.org/(?:licenses/(?P<kind>[a-z-]+)/(?P<version>\d\.\d)|"
    r"publicdomain/zero/(?P<zero>\d\.\d))",
    re.I,
)
RESTRICTIONS = {"NC": "commercial", "ND": "derivatives"}
FLAGS = (
    "allows_redistribution",
    "allows_derivatives",
    "allows_commercial",
    "requires_attribution",
    "requires_share_alike",
)
SOURCES = ("bitstream_metadata", "cc_bundle", "item_metadata", "rights_statement")


class DepositLicense(BaseModel):
    """A reviewed deposit agreement.

    Attributes:
        sha256: SHA-256 of its license.txt.
        license_id: What the agreement grants to the public.
        note: Why.
    """

    sha256: str
    license_id: str
    note: str


class RightsStatement(BaseModel):
    """A reviewed pattern of a dc.rights text.

    Attributes:
        pattern: Regular expression searched in the text.
        license_id: The license the text states.
        note: Why.
    """

    pattern: str
    license_id: str
    note: str


class LicenseRules(BaseModel):
    """Human-reviewed license inputs, config/licenses.toml.

    Attributes:
        deposit_license: Deposit agreements by hash.
        rights_statement: Patterns of rights texts.
    """

    deposit_license: list[DepositLicense] = []
    rights_statement: list[RightsStatement] = []


def load_license_rules(path: Path = LICENSES_PATH) -> LicenseRules:
    """Read the reviewed license inputs.

    Args:
        path: TOML file of [[deposit_license]] and [[rights_statement]] tables.

    Returns:
        The rules, empty without a file.
    """
    if not path.exists():
        return LicenseRules()
    with path.open("rb") as file:
        return LicenseRules.model_validate(tomllib.load(file))


def items_behind_pairs(layers: Layers) -> pl.DataFrame:
    """List the items that hold a document of an aligned pair: the owner and every other holder
    of both documents, since each may state a license for the same PDF.

    Args:
        layers: Data layers.

    Returns:
        Column item, sorted.
    """
    pairs = pl.read_parquet(layers.alignments / "pairs.parquet")
    items = pl.concat(
        [pairs["dissertation_items"].explode(), pairs["autoreferat_items"].explode()]
    ).drop_nulls()
    return pl.DataFrame({"item": items.unique().sort()})


def fetch_license(session: PoliteSession, layers: Layers, item: str) -> LicenseReceipt:
    """Fetch the license of one item into bronze/_licenses/{item}/: every bundle with its
    bitstreams in bundles.json, the bitstreams of LICENSE and CC-LICENSE as files, and, last,
    receipt.json. ORIGINAL, THUMBNAIL and TEXT bitstreams are listed, not downloaded.

    Args:
        session: HTTP session.
        layers: Data layers.
        item: Bronze item id.

    Returns:
        The receipt.
    """
    bronze = layers.bronze / item
    record = load_json(bronze / "item.json")
    receipt = load_json(bronze / "receipt.json")
    api_base = receipt["api_base"]
    folder = layers.licenses / item
    folder.mkdir(parents=True, exist_ok=True)
    current = session.get(f"{api_base}/core/items/{receipt['item_uuid']}").json()
    bundles = []
    files: list[FileReceipt] = []
    for bundle in hal_list(session, record["_links"]["bundles"]["href"], "bundles"):
        bitstreams = list(hal_list(session, bundle["_links"]["bitstreams"]["href"], "bitstreams"))
        bundles.append(
            {
                "name": bundle["name"],
                "uuid": bundle["uuid"],
                "bitstreams": [
                    {
                        key: stream.get(key)
                        for key in ("name", "uuid", "sizeBytes", "checkSum", "metadata")
                    }
                    for stream in bitstreams
                ],
            }
        )
        if bundle["name"] in DOWNLOADED_BUNDLES:
            target = folder / "files" / bundle["name"]
            target.mkdir(parents=True, exist_ok=True)
            for stream in bitstreams:
                downloaded = download_bitstream(session, stream, target)
                files.append(
                    downloaded.model_copy(update={"name": f"{bundle['name']}/{downloaded.name}"})
                )
    save_json(folder / "bundles.json", bundles)
    result = LicenseReceipt(
        api_base=api_base,
        item_uuid=receipt["item_uuid"],
        last_modified=current.get("lastModified"),
        fetched_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        files=files,
    )
    save_json(folder / "receipt.json", result)
    return result


def fetch_licenses(root: Path, settings: FetchSettings, should_refresh: bool = False) -> list[str]:
    """Fetch the license of every item behind an aligned pair that has no license receipt, one
    polite session per repository, repositories in parallel; items with a receipt are skipped
    unless should_refresh is set. A failed item is logged and retried by the next run.

    Args:
        root: Data root.
        settings: Fetcher options, workers sets how many repositories run at once.
        should_refresh: Whether to fetch items that already have a license receipt again.

    Returns:
        The items that failed.
    """
    layers = Layers(root)
    items = items_behind_pairs(layers)["item"].to_list()
    pending = [
        item
        for item in items
        if should_refresh or not (layers.licenses / item / "receipt.json").exists()
    ]
    by_repository: dict[str, list[str]] = {}
    for item in pending:
        netloc = urlparse(load_json(layers.bronze / item / "receipt.json")["api_base"]).netloc
        by_repository.setdefault(netloc, []).append(item)
    logger.info(
        "licenses: %d items behind pairs, %d to fetch in %d repositories",
        len(items),
        len(pending),
        len(by_repository),
    )

    def fetch_repository(repository_items: list[str]) -> list[str]:
        session = PoliteSession(settings)
        failed = []
        for item in repository_items:
            try:
                fetch_license(session, layers, item)
            except Exception as error:
                logger.warning("%s: license fetch failed: %r", item, error)
                failed.append(item)
        return failed

    with ThreadPoolExecutor(settings.workers) as executor:
        failed = [
            item for part in executor.map(fetch_repository, by_repository.values()) for item in part
        ]
    if failed:
        logger.warning("%d license fetches failed (rerun to retry them)", len(failed))
    return failed


def license_from_uri(uri: str | None) -> str | None:
    """Turn a Creative Commons URL into an SPDX identifier: «…/licenses/by-nc-nd/4.0/» ->
    «CC-BY-NC-ND-4.0», «…/publicdomain/zero/1.0/» -> «CC0-1.0».

    Args:
        uri: A license URL or text containing one.

    Returns:
        The identifier, None when the text holds no Creative Commons URL.
    """
    match = CREATIVE_COMMONS.search(uri or "")
    if not match:
        return None
    if match["zero"]:
        return f"CC0-{match['zero']}"
    return f"CC-{match['kind'].upper()}-{match['version']}"


def license_flags(license_id: str) -> dict[str, bool]:
    """Derive what a license allows from its identifier; an explicit prohibition and an unknown
    license allow nothing.

    Args:
        license_id: SPDX identifier, all-rights-reserved or unknown.

    Returns:
        The five booleans of FLAGS.
    """
    flags = dict.fromkeys(FLAGS, False)
    if license_id == "CC0-1.0":
        return flags | {
            "allows_redistribution": True,
            "allows_derivatives": True,
            "allows_commercial": True,
        }
    match = re.fullmatch(r"CC-BY((?:-NC|-ND|-SA)*)-\d\.\d", license_id)
    if not match:
        return flags
    parts = {part for part in match.group(1).split("-") if part}
    return {
        "allows_redistribution": True,
        "allows_derivatives": "ND" not in parts,
        "allows_commercial": "NC" not in parts,
        "requires_attribution": True,
        "requires_share_alike": "SA" in parts,
    }


def permissiveness(license_id: str) -> int:
    """Count the uses a license allows, so the more restrictive of two licenses is the smaller.

    Args:
        license_id: SPDX identifier, all-rights-reserved or unknown.

    Returns:
        The number of allowed uses.
    """
    flags = license_flags(license_id)
    return sum(flags[name] for name in FLAGS if name.startswith("allows"))


def read_item_license(layers: Layers, item: str, file: str, rules: LicenseRules) -> dict[str, Any]:
    """Collect every license statement of one item for one PDF, most specific source first: the
    metadata of the PDF's own bitstream, the CC-LICENSE bundle, dc.rights.uri of the item, a
    dc.rights text matching a reviewed pattern or a Creative Commons URL, then the deposit
    agreement.

    Args:
        layers: Data layers.
        item: Bronze item id.
        file: File name of the PDF in the item.
        rules: Reviewed deposit agreements and rights patterns.

    Returns:
        statements (license id per source), rights_statement (the raw dc.rights text),
        deposit_sha256 (hash of license.txt, None without one), license_uri (the URL of the
        chosen statement) and is_changed (the item changed after its bronze fetch).
    """
    folder = layers.licenses / item
    bundles = load_json_if_exists(folder / "bundles.json") or []
    receipt = load_json_if_exists(folder / "receipt.json")
    bronze_item = load_json(layers.bronze / item / "item.json")
    statements: dict[str, str] = {}
    uris: dict[str, str] = {}

    def note(source: str, license_id: str | None, uri: str | None = None) -> None:
        if license_id and source not in statements:
            statements[source] = license_id
            if uri:
                uris[source] = uri

    stream = next(
        (
            stream
            for bundle in bundles
            if bundle["name"] == "ORIGINAL"
            for stream in bundle["bitstreams"]
            if stream["name"] == file
        ),
        None,
    )
    for text in ((stream or {}).get("metadata") or {}).get("dc.rights.uri", []):
        note("bitstream_metadata", license_from_uri(text.get("value")), text.get("value"))
    for text in ((stream or {}).get("metadata") or {}).get("dc.rights", []):
        note("bitstream_metadata", license_from_uri(text.get("value")), text.get("value"))
    for path in sorted((folder / "files" / "CC-LICENSE").glob("*")):
        text = path.read_text(encoding="utf-8", errors="replace")
        uri = CREATIVE_COMMONS.search(text)
        note("cc_bundle", license_from_uri(text), uri.group(0) if uri else None)
    for text in dublin_core(bronze_item, "dc.rights.uri"):
        note("item_metadata", license_from_uri(text), text)
    rights = " ".join(dublin_core(bronze_item, "dc.rights"))
    for rule in rules.rights_statement:
        if re.search(rule.pattern, rights):
            note("rights_statement", rule.license_id)
    note("rights_statement", license_from_uri(rights))
    deposit = next(iter(sorted((folder / "files" / "LICENSE").glob("*"))), None)
    return {
        "statements": statements,
        "uris": uris,
        "rights_statement": rights,
        "deposit_sha256": hashlib.sha256(deposit.read_bytes()).hexdigest() if deposit else None,
        "is_changed": bool(
            receipt
            and receipt["last_modified"]
            and receipt["last_modified"] != bronze_item.get("lastModified")
        ),
    }


def resolve_license(held: list[dict[str, Any]], rules: LicenseRules) -> dict[str, Any]:
    """Settle the license of a document from the statements of every item holding it. The most
    specific source of the owner wins; when two sources or two items state different licenses
    the more restrictive one is kept and the conflict is flagged. Without a stated license a
    deposit agreement grants the public nothing, so it is all-rights-reserved unless a reviewed
    agreement says otherwise; with nothing at all the license is unknown.

    Args:
        held: Statements of the owner item first, then of the other items, from
            read_item_license.
        rules: Reviewed deposit agreements and rights patterns.

    Returns:
        The normalized license record without the document id.
    """
    stated = [
        (source, license_id, item_statements["uris"].get(source, ""))
        for item_statements in held
        for source in SOURCES
        if (license_id := item_statements["statements"].get(source))
    ]
    owner = held[0]
    deposit_hash = next((h["deposit_sha256"] for h in held if h["deposit_sha256"]), None)
    reviewed = {rule.sha256: rule.license_id for rule in rules.deposit_license}
    if stated:
        distinct = {license_id for _, license_id, _ in stated}
        restrictive = min(distinct, key=lambda license_id: (permissiveness(license_id), license_id))
        source, license_id, uri = next(entry for entry in stated if entry[1] == restrictive)
        conflict = len(distinct) > 1
    elif deposit_hash:
        source, license_id, uri = (
            "deposit_license",
            reviewed.get(deposit_hash, ALL_RIGHTS_RESERVED),
            "",
        )
        conflict = False
    else:
        source, license_id, uri, conflict = "none", UNKNOWN, "", False
    return {
        "license_id": license_id,
        "license_uri": uri,
        "license_source": source,
        "rights_statement": owner["rights_statement"],
        "deposit_license_sha256": deposit_hash,
        **license_flags(license_id),
        "license_conflict": conflict,
        "item_changed": any(h["is_changed"] for h in held),
    }


LICENSE_SCHEMA = {
    "doc_id": pl.String,
    "license_id": pl.String,
    "license_uri": pl.String,
    "license_source": pl.String,
    "rights_statement": pl.String,
    "deposit_license_sha256": pl.String,
    **dict.fromkeys(FLAGS, pl.Boolean),
    "license_conflict": pl.Boolean,
    "item_changed": pl.Boolean,
}


def normalize_licenses(root: Path) -> pl.DataFrame:
    """Write silver/licenses.parquet, one row per document of an aligned pair, and
    bronze/_licenses/_report.json with the counts per repository and the distinct deposit
    agreements for review.

    Args:
        root: Data root.

    Returns:
        The license records.
    """
    layers = Layers(root)
    rules = load_license_rules()
    pairs = pl.read_parquet(layers.alignments / "pairs.parquet")
    catalog = pl.read_parquet(layers.silver / "_catalog.parquet")
    files = dict(
        catalog.filter(pl.col("is_owner") & pl.col("doc_id").is_not_null())
        .select("doc_id", "file")
        .iter_rows()
    )
    holders: dict[str, list[str]] = {}
    for row in pairs.iter_rows(named=True):
        holders[row["dissertation"]] = row["dissertation_items"]
        if row["autoreferat"]:
            holders[row["autoreferat"]] = row["autoreferat_items"]
    records = []
    for doc_id, items in sorted(holders.items()):
        held = [read_item_license(layers, item, files[doc_id], rules) for item in items]
        records.append({"doc_id": doc_id, **resolve_license(held, rules)})
    licenses = pl.DataFrame(records, schema=LICENSE_SCHEMA)
    layers.silver.mkdir(parents=True, exist_ok=True)
    licenses.write_parquet(layers.silver / "licenses.parquet")
    write_license_report(layers, licenses, catalog)
    logger.info(
        "licenses: %d documents, %s",
        licenses.height,
        dict(licenses.group_by("license_id").len().sort("len", descending=True).iter_rows()),
    )
    return licenses


def write_license_report(layers: Layers, licenses: pl.DataFrame, catalog: pl.DataFrame) -> None:
    """Write bronze/_licenses/_report.json: items fetched and without a license bundle, license
    ids and sources per repository, and every distinct deposit agreement with an example text.

    Args:
        layers: Data layers.
        licenses: Records from normalize_licenses.
        catalog: The silver catalog, which maps documents to repositories.
    """
    fetched = sorted(path.parent.name for path in layers.licenses.glob("*/receipt.json"))
    without_bundle = [
        item
        for item in fetched
        if not any(
            bundle["name"] in DOWNLOADED_BUNDLES
            for bundle in load_json(layers.licenses / item / "bundles.json")
        )
    ]
    repositories = (
        catalog.filter(pl.col("is_owner") & pl.col("doc_id").is_not_null())
        .unique("doc_id")
        .select("doc_id", "repository")
    )
    per_repository = (
        licenses.join(repositories, on="doc_id", how="left")
        .group_by("repository", "license_id", "license_source")
        .len()
        .sort("repository", "license_id")
    )
    deposits = {}
    for row in licenses.drop_nulls("deposit_license_sha256").iter_rows(named=True):
        deposits.setdefault(row["deposit_license_sha256"], row["doc_id"])
    examples = {}
    for sha256 in deposits:
        for path in layers.licenses.glob("*/files/LICENSE/*"):
            if hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
                examples[sha256] = path.read_text(encoding="utf-8", errors="replace")[:600]
                break
    save_json(
        layers.licenses / "_report.json",
        {
            "items_fetched": len(fetched),
            "items_without_license_bundle": without_bundle,
            "per_repository": per_repository.to_dicts(),
            "deposit_licenses": examples,
            "counts": dict(Counter(licenses["license_id"])),
        },
    )


def run_licenses(root: Path, should_fetch: bool = True, should_refresh: bool = False) -> None:
    """Gold step 1: fetch the licenses of the items behind aligned pairs into bronze/_licenses, then
    normalize them into silver/licenses.parquet.

    Args:
        root: Data root.
        should_fetch: Whether to use the network; without it only the receipts already on disk
            are read.
        should_refresh: Whether to fetch items that already have a license receipt again.
    """
    if should_fetch:
        fetch_licenses(root, load_settings().fetch, should_refresh)
    normalize_licenses(root)
