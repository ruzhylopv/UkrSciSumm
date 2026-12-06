import datetime
import logging
import subprocess
from collections import Counter, defaultdict
from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ukrscisumm.catalog import describe_document
from ukrscisumm.check import run_check
from ukrscisumm.classify import BronzeItem, read_bronze_items, run_classify
from ukrscisumm.fetch import is_pdf, read_handle_list, stored_name
from ukrscisumm.meta import run_meta
from ukrscisumm.pipeline import TEXT_ROLES, Layers, document_id
from ukrscisumm.settings import REMOTE, REMOTE_ITEMS, load_settings
from ukrscisumm.storage import save_json, write_text
from ukrscisumm.structure import run_structure
from ukrscisumm.texts import run_texts

logger = logging.getLogger(__name__)

GIGABYTE = 10**9
STATS = ("--stats", "1m", "--stats-one-line", "--stats-log-level", "NOTICE")


def rclone(*arguments: str, lines: list[str] | None = None) -> None:
    """Run the rclone binary with the parallelism and Google Drive pacing of [batches], raising
    when it fails.

    Args:
        arguments: Command and arguments, such as copy, a source and a destination.
        lines: Lines sent to its standard input, for an argument «-» of --filter-from or
            --files-from-raw.
    """
    logger.info("rclone %s", " ".join(arguments))
    stdin = "".join(f"{line}\n" for line in lines) if lines is not None else None
    settings = load_settings().batches
    tuning = (
        f"--transfers={settings.transfers}",
        f"--checkers={settings.checkers}",
        f"--drive-pacer-min-sleep={settings.drive_pacer_min_sleep}",
        f"--drive-pacer-burst={settings.drive_pacer_burst}",
    )
    subprocess.run(["rclone", *arguments, *tuning, *STATS], input=stdin, text=True, check=True)


def item_order(item: str) -> tuple[str, int, str]:
    """Order bronze item ids by repository, then numerically by handle suffix.

    Args:
        item: Bronze item id, {repository}-{handle suffix}.

    Returns:
        A sort key.
    """
    repository, _, suffix = item.rpartition("-")
    return repository, len(suffix), suffix


def pdf_bytes(item: BronzeItem) -> int:
    """Sum the sizes of the PDFs of an item, the only files a batch downloads.

    Args:
        item: Fetched bronze item.

    Returns:
        Total size in bytes.
    """
    return sum(file.bytes for file in item.receipt.files if is_pdf(file.name))


def group_shared_items(items: list[BronzeItem]) -> list[list[BronzeItem]]:
    """Group the items that share a PDF, directly or through other items, so every holder of a
    shared document is classified in the same batch and its owner is chosen among all of them.

    Args:
        items: Fetched bronze items.

    Returns:
        Groups of items in item order, ordered by their first item; most hold one item.
    """
    parent = {item.item: item.item for item in items}

    def root_of(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    holder_of: dict[str, str] = {}
    for item in items:
        for file in item.receipt.files:
            if is_pdf(file.name):
                parent[root_of(item.item)] = root_of(holder_of.setdefault(file.sha256, item.item))
    groups: dict[str, list[BronzeItem]] = defaultdict(list)
    for item in sorted(items, key=lambda item: item_order(item.item)):
        groups[root_of(item.item)].append(item)
    return sorted(groups.values(), key=lambda group: item_order(group[0].item))


def cut_batches(items: list[BronzeItem], max_bytes: int) -> dict[str, list[str]]:
    """Cut the fetched items into batches of one repository each, at most max_bytes of PDFs,
    keeping the items that share a PDF together.

    Groups of items sharing a PDF are taken in item order and belong to the repository of their
    first item. A batch closes when the next group would take it over max_bytes, so a group
    larger than the limit forms a batch of its own.

    Args:
        items: Fetched bronze items.
        max_bytes: Largest total size of the PDFs of a batch.

    Returns:
        Item ids per batch name {repository}-{n:03d}, in order.
    """
    by_repository: dict[str, list[list[BronzeItem]]] = defaultdict(list)
    for group in group_shared_items(items):
        by_repository[item_order(group[0].item)[0]].append(group)
    batches = {}
    for repository, groups in by_repository.items():
        chunks: list[list[str]] = [[]]
        size = 0
        for group in groups:
            group_bytes = sum(map(pdf_bytes, group))
            if chunks[-1] and size + group_bytes > max_bytes:
                chunks.append([])
                size = 0
            chunks[-1] += [item.item for item in group]
            size += group_bytes
        batches |= {f"{repository}-{n:03d}": chunk for n, chunk in enumerate(chunks, 1)}
    return batches


def write_batches(root: Path, folder: Path, max_gigabytes: float) -> None:
    """Pull the receipt of every raw item from UKRSCISUMM_REMOTE_ITEMS into the local bronze, cut
    the items into batches and write one list per batch, {folder}/{name}.txt, removing lists of
    batches that no longer exist. Unfinished items have no receipt and join no batch.

    Args:
        root: Data root.
        folder: Folder of the batch lists, e.g. manifests/batches.
        max_gigabytes: Largest total size of the PDFs of a batch, in 10^9 bytes.
    """
    layers = Layers(root)
    receipts = ["- /_*/**", "+ /*/receipt.json", "- **"]
    rclone(
        "copy",
        REMOTE_ITEMS,
        str(layers.bronze),
        "--fast-list",
        "--filter-from",
        "-",
        lines=receipts,
    )
    items = read_bronze_items(layers)
    sizes = {item.item: pdf_bytes(item) for item in items}
    batches = cut_batches(items, round(max_gigabytes * GIGABYTE))
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.glob("*.txt"):
        if path.stem not in batches:
            path.unlink()
    for name, names in batches.items():
        gigabytes = sum(sizes[item] for item in names) / GIGABYTE
        header = (
            f"# Batch {name}: {len(names)} items, {gigabytes:.2f} GB of PDFs, "
            "written by `ukrscisumm batches`"
        )
        write_text(folder / f"{name}.txt", "\n".join([header, *names]) + "\n")
    logger.info(
        "batches: %d items in %d batches of at most %s GB in %s",
        len(items),
        len(batches),
        max_gigabytes,
        folder,
    )


def summarize_batch(
    layers: Layers, name: str, items: list[BronzeItem], doc_ids: Collection[str]
) -> dict[str, Any]:
    """Count what the per-document steps made of one batch, with the statuses of the silver
    catalog: ok, quarantined, or incomplete for a document whose steps did not all finish.

    Args:
        layers: Data layers.
        name: Batch name.
        items: The batch's bronze items.
        doc_ids: Its documents.

    Returns:
        Batch name, items, PDF files, documents, documents without a document.json
        (unclassified), documents per role, dissertations and autoreferats per status, and
        quarantined documents per «step: reason».
    """
    rows = [
        describe_document(layers, doc_id)
        for doc_id in sorted(doc_ids)
        if (layers.documents / doc_id / "document.json").exists()
    ]
    texts = [row for row in rows if row["role"] in TEXT_ROLES]
    reasons = Counter(
        f"{row['quarantine_stage']}: {row['quarantine_reason']}"
        for row in texts
        if row["status"] == "quarantined"
    )
    return {
        "batch": name,
        "items": len(items),
        "pdfs": sum(is_pdf(file.name) for item in items for file in item.receipt.files),
        "documents": len(doc_ids),
        "unclassified": len(doc_ids) - len(rows),
        "roles": dict(sorted(Counter(row["role"] for row in rows).items())),
        "statuses": dict(sorted(Counter(row["status"] for row in texts).items())),
        "quarantined": dict(sorted(reasons.items())),
    }


def push_batch(layers: Layers, name: str, doc_ids: Collection[str]) -> None:
    """Mirror one batch to UKRSCISUMM_REMOTE: the silver folder and the quarantine file of each
    of its documents, and its summary, end up there exactly as they are locally, deletions
    included, so a document that moved between silver and quarantine leaves no stale copy.
    Nothing else on the drive is touched.

    Args:
        layers: Data layers.
        name: Batch name.
        doc_ids: The batch's documents.
    """
    documents = layers.documents.relative_to(layers.root).as_posix()
    quarantine = layers.quarantine.relative_to(layers.root).as_posix()
    summary = (layers.batches / f"{name}.json").relative_to(layers.root).as_posix()
    rules = [
        *(f"+ /{documents}/{doc_id}/**" for doc_id in sorted(doc_ids)),
        *(f"+ /{quarantine}/{doc_id}.json" for doc_id in sorted(doc_ids)),
        f"+ /{summary}",
        "- **",
    ]
    rclone("sync", str(layers.root), REMOTE, "--filter-from", "-", lines=rules)


def pdf_documents(items: list[BronzeItem]) -> dict[str, str]:
    """Map every PDF of the items to its document.

    Args:
        items: Fetched bronze items.

    Returns:
        Document id per local PDF path relative to bronze, {item}/{stored name}.
    """
    return {
        f"{item.item}/{stored_name(file.name)}": document_id(file.sha256)
        for item in items
        for file in item.receipt.files
        if is_pdf(file.name)
    }


def pull_batch(layers: Layers, names: list[str]) -> list[BronzeItem]:
    """Pull what the per-document steps of one batch read: the harvested metadata and the
    prefilter catalog from UKRSCISUMM_REMOTE, and the JSON files and PDFs of the batch's items
    from UKRSCISUMM_REMOTE_ITEMS, including PDFs that Google Drive flags as malware or spam. A
    PDF whose name is too long for the local disk is stored under its stored_name.

    Args:
        layers: Data layers.
        names: Bronze item ids of the batch.

    Returns:
        The batch's fetched items.
    """
    for shared in (layers.metadata, layers.prefilter):
        relative = shared.relative_to(layers.root).as_posix()
        rclone("copy", f"{REMOTE}/{relative}", str(shared))
    item_files = [*(f"+ /{item}/*.json" for item in names), "- **"]
    rclone("copy", REMOTE_ITEMS, str(layers.bronze), "--filter-from", "-", lines=item_files)
    items = read_bronze_items(layers, names)
    pdfs = [
        (item.item, file.name, stored_name(file.name))
        for item in items
        for file in item.receipt.files
        if is_pdf(file.name)
    ]
    rclone(
        "copy",
        REMOTE_ITEMS,
        str(layers.bronze),
        "--files-from-raw",
        "-",
        "--drive-acknowledge-abuse",
        lines=[f"{item}/{name}" for item, name, stored in pdfs if stored == name],
    )
    for item, name, stored in pdfs:
        if stored != name:
            target = str(layers.bronze / item / stored)
            rclone("copyto", f"{REMOTE_ITEMS}/{item}/{name}", target, "--drive-acknowledge-abuse")
    return items


def process_batch(
    root: Path, name: str, names: list[str], items: list[BronzeItem], should_refresh: bool
) -> dict[str, Any]:
    """Run the steps classify, texts, meta, structure and check on the pulled items of one batch
    and its documents only, and write its summary to silver/_batches/{name}.json.

    Args:
        root: Data root.
        name: Batch name.
        names: Bronze item ids of the batch.
        items: The batch's fetched items.
        should_refresh: Whether the steps process documents whose output exists.

    Returns:
        The batch summary of summarize_batch.
    """
    layers = Layers(root)
    doc_ids = set(pdf_documents(items).values())
    run_classify(root, should_refresh, names)
    for run_documents in (run_texts, run_meta, run_structure, run_check):
        run_documents(root, should_refresh, doc_ids)
    summary = summarize_batch(layers, name, items, doc_ids)
    save_json(layers.batches / f"{name}.json", summary)
    return summary


def finish_batch(layers: Layers, items: list[BronzeItem], summary: dict[str, Any]) -> None:
    """Mirror a processed batch to UKRSCISUMM_REMOTE, delete its PDFs locally and record in
    silver/_batches/_pushed/{name}.json that it finished.

    Args:
        layers: Data layers.
        items: The batch's fetched items.
        summary: The batch summary of process_batch.
    """
    name = summary["batch"]
    documents = pdf_documents(items)
    push_batch(layers, name, set(documents.values()))
    for path in documents:
        (layers.bronze / path).unlink(missing_ok=True)
    save_json(
        layers.pushed / f"{name}.json",
        {"batch": name, "pushed_at": datetime.datetime.now().isoformat(timespec="seconds")},
    )
    logger.info(
        "batch %s: %d items, %d documents, %s",
        name,
        summary["items"],
        summary["documents"],
        summary["statuses"],
    )


def run_batch(root: Path, manifest: Path, should_refresh: bool = False) -> None:
    """Run the per-document silver steps over one batch and sync it with the drive.

    The harvested metadata and the prefilter catalog are pulled from UKRSCISUMM_REMOTE and kept
    locally between batches; the JSON files and PDFs of the batch's items are pulled from
    UKRSCISUMM_REMOTE_ITEMS. The steps classify, texts, meta, structure and check run on the
    batch's items and documents only, the summary goes to silver/_batches/{name}.json, the
    batch is mirrored to UKRSCISUMM_REMOTE, and the PDFs are deleted locally. The JSON files of
    the items stay, for the global steps. Last, silver/_batches/_pushed/{name}.json records
    that the batch finished. A failure leaves the PDFs for the next run.

    Args:
        root: Data root.
        manifest: Batch list, {name}.txt with one bronze item id per line.
        should_refresh: Whether the steps process documents whose output exists.
    """
    layers = Layers(root)
    names = read_handle_list(manifest)
    items = pull_batch(layers, names)
    summary = process_batch(root, manifest.stem, names, items, should_refresh)
    finish_batch(layers, items, summary)


def run_batches(root: Path, folder: Path, should_refresh: bool = False) -> None:
    """Run every batch list of a folder in name order like run_batch, skipping the batches this
    data root already pushed, so a stopped run resumes where it left off. The first failing batch
    stops the run and keeps its PDFs. With should_refresh every batch runs again.

    The transfers overlap the steps: while a batch is processed, the next batch is pulled and
    the previous one is pushed, each in a background thread. A batch is pushed only after the
    push of the previous one finished, so a failed push stops the run before the next push;
    the batch processed meanwhile keeps its PDFs and outputs, and a rerun pushes it.

    Args:
        root: Data root.
        folder: Folder of the batch lists, {name}.txt.
        should_refresh: Whether every batch runs again with the steps processing documents whose
            output exists.
    """
    layers = Layers(root)
    manifests = sorted(folder.glob("*.txt"))
    pending = [
        manifest
        for manifest in manifests
        if should_refresh or not (layers.pushed / f"{manifest.stem}.json").exists()
    ]
    logger.info("batches: %d of %d to run", len(pending), len(manifests))
    with ThreadPoolExecutor(1) as puller, ThreadPoolExecutor(1) as pusher:
        pulls = [puller.submit(pull_batch, layers, read_handle_list(pending[0]))] if pending else []
        pushes: list[Future[None]] = []
        for index, manifest in enumerate(pending, 1):
            logger.info("batches: %d of %d, %s", index, len(pending), manifest.stem)
            items = pulls.pop().result()
            pulls += [
                puller.submit(pull_batch, layers, read_handle_list(upcoming))
                for upcoming in pending[index : index + 1]
            ]
            names = read_handle_list(manifest)
            summary = process_batch(root, manifest.stem, names, items, should_refresh)
            for push in pushes:
                push.result()
            pushes = [pusher.submit(finish_batch, layers, items, summary)]
        for push in pushes:
            push.result()
    logger.info("batches: all %d done", len(manifests))
