import hashlib
import logging
from pathlib import Path
from urllib.parse import urlparse

import polars as pl

from ukrscisumm.fetch import doc_id_of, read_handle_list
from ukrscisumm.pipeline import Layers
from ukrscisumm.prefilter import VALUE_SEPARATOR
from ukrscisumm.storage import write_text

logger = logging.getLogger(__name__)

SEED = 2026
WITNESS_ITEMS = (
    "ekhnuir-16515",
    "ekhnuir-16690",
    "ekhnuir-13159",
    "ekhnuir-13161",
    "onua-24723",
    "onua-27833",
    "ekhnuir-14152",
    "onua-12897",
    "onua-10682",
    "onua-10683",
    "onua-27843",
    "onua-14635",
    "onua-14639",
    "ekhnuir-23750",
    "ekhnuir-25350",
    "ekhnuir-12205",
    "ekhnuir-15852",
    "ela-14344",
)
COUNCIL_COLLECTIONS = (("dspace.onua.edu.ua", "Спеціалізована вчена рада Д 41.086.01"),)


def seeded_rank(*parts: str) -> str:
    """Rank a key deterministically by the SHA-256 of the seed and the key parts.

    Args:
        parts: Parts of the key, e.g. repository and surname.

    Returns:
        The hex digest, sorting keys into a fixed pseudo-random order.
    """
    return hashlib.sha256(":".join((str(SEED), *parts)).encode()).hexdigest()


def fetched_candidates(layers: Layers) -> pl.DataFrame:
    """List the prefilter catalog items that have a bronze folder, with a crude surname key.

    Args:
        layers: Data layers holding the prefilter catalog and bronze.

    Returns:
        Columns repository, handle, role_guess, collection_path, is_candidate, item (bronze
        folder name) and surname (first author's surname in lowercase, empty without an author).
    """
    folders = {path.name for path in layers.bronze.iterdir() if not path.name.startswith("_")}
    catalog = pl.read_parquet(layers.prefilter / "catalog.parquet")
    items = [
        doc_id_of(f"https://{repository}/handle/{handle}")
        for repository, handle in catalog.select("repository", "handle").iter_rows()
    ]
    return (
        catalog.with_columns(item=pl.Series(items, dtype=pl.String))
        .filter(pl.col("item").is_in(folders))
        .with_columns(
            surname=pl.col("authors")
            .str.split(VALUE_SEPARATOR)
            .list.first()
            .str.split(",")
            .list.first()
            .str.strip_chars()
            .str.split(" ")
            .list.first()
            .str.to_lowercase()
            .fill_null("")
        )
        .select(
            "repository",
            "handle",
            "role_guess",
            "collection_path",
            "is_candidate",
            "item",
            "surname",
        )
    )


def snapshot_items(fetched: pl.DataFrame, urls: list[str]) -> list[str]:
    """Find the bronze folders of handle URLs. A hdl.handle.net link does not name its
    repository, so it is matched on its handle among the fetched items when that is unique.

    Args:
        fetched: Fetched items from fetched_candidates.
        urls: Repository handle URLs or hdl.handle.net links.

    Returns:
        Bronze folder names, the unresolved links left out.
    """
    by_handle = fetched.group_by("handle").agg("item").filter(pl.col("item").list.len() == 1)
    folders = {handle: items[0] for handle, items in by_handle.iter_rows()}
    resolved = [
        folders.get(urlparse(url).path.strip("/")) if "hdl.handle.net" in url else doc_id_of(url)
        for url in urls
    ]
    return [item for item in resolved if item]


def sample_author_blocks(candidates: pl.DataFrame, budget: int) -> list[str]:
    """Sample whole author blocks stratified by repository and role_guess.

    Every stratum gets a share of the budget proportional to its size, at least one surname.
    Its surnames are taken in seeded hash order until the stratum's share is met, and each
    sampled surname brings every candidate of that surname in that repository, whatever its role,
    so cross-item pairs survive.

    Args:
        candidates: Fetched candidates from fetched_candidates.
        budget: Number of items the blocks should add up to.

    Returns:
        Bronze folder names of the sampled blocks.
    """
    named = candidates.filter(pl.col("surname") != "")
    blocks = named.group_by("repository", "surname").agg(pl.col("item").unique().sort())
    block_items = {
        (repository, surname): items for repository, surname, items in blocks.iter_rows()
    }
    chosen: set[tuple[str, str]] = set()
    for (repository, _), stratum in named.group_by("repository", "role_guess", maintain_order=True):
        share = max(1, round(budget * stratum.height / named.height))
        surnames = sorted(
            set(stratum["surname"]), key=lambda surname: seeded_rank(repository, surname)
        )
        taken = 0
        for surname in surnames:
            if taken >= share:
                break
            chosen.add((repository, surname))
            taken += stratum.filter(surname=surname).height
    return sorted({item for key in chosen for item in block_items[key]})


def draw_subset(root: Path, target_items: int) -> list[str]:
    """Draw the development subset from the fetched prefilter candidates of a data root: every
    witness item, every item of the first snapshot (data/handles1.txt), whole council collections,
    and seeded author blocks filling the rest of the target.

    Args:
        root: Full data root with the harvested metadata, the prefilter catalog and bronze.
        target_items: Approximate number of items wanted.

    Returns:
        Sorted bronze folder names that have a receipt.
    """
    layers = Layers(root)
    fetched = fetched_candidates(layers)
    candidates = fetched.filter("is_candidate")
    snapshot = Path(__file__).resolve().parents[2] / "data" / "handles1.txt"
    council = candidates.filter(
        pl.any_horizontal(
            (pl.col("repository") == repository) & pl.col("collection_path").str.contains(name)
            for repository, name in COUNCIL_COLLECTIONS
        )
    )
    fixed = {
        *WITNESS_ITEMS,
        *snapshot_items(fetched, read_handle_list(snapshot)),
        *council["item"],
    }
    blocks = sample_author_blocks(
        candidates.filter(~pl.col("item").is_in(fixed)), max(0, target_items - len(fixed))
    )
    names = sorted(fixed | set(blocks))
    missing = [name for name in names if not (layers.bronze / name / "receipt.json").exists()]
    if missing:
        logger.warning("%d items without a bronze receipt left out: %s", len(missing), missing)
    logger.info(
        "subset: %d fixed (witnesses, snapshot, councils), %d from author blocks",
        len(fixed),
        len(set(blocks) - fixed),
    )
    return [name for name in names if name not in missing]


def write_subset_manifest(path: Path, names: list[str], target_items: int) -> None:
    """Write the subset list, one bronze folder name per line under a comment header.

    Args:
        path: Manifest file.
        names: Bronze folder names.
        target_items: Target the list was drawn with, recorded in the header.
    """
    header = [
        "# Development subset of bronze folders, drawn once by `ukrscisumm subset --draw`",
        f"# seed {SEED}, target {target_items} items: witnesses, data/handles1.txt, council",
        "# collections and author blocks. Grows only by explicitly added witnesses.",
    ]
    write_text(path, "\n".join([*header, *names]) + "\n")


def link(path: Path, source: Path) -> None:
    """Point a symlink at a source with a relative path, replacing a different link.

    Args:
        path: Symlink to create.
        source: What it points to.
    """
    relative = source.absolute().relative_to(path.parent.absolute(), walk_up=True)
    if path.is_symlink() and path.readlink() == relative:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.symlink_to(relative, target_is_directory=True)


def materialize_subset(source_root: Path, target_root: Path, names: list[str]) -> None:
    """Build a data root of relative symlinks: the metadata and prefilter folders whole, and one
    bronze folder per listed name. Links to items no longer listed are removed; nothing is copied
    and the source root is never changed.

    Args:
        source_root: Full data root.
        target_root: Subset data root, e.g. .data-dev.
        names: Bronze folder names to link.
    """
    source, target = Layers(source_root), Layers(target_root)
    link(target.metadata, source.metadata)
    link(target.prefilter, source.prefilter)
    listed = set(names)
    target.bronze.mkdir(parents=True, exist_ok=True)
    for path in target.bronze.iterdir():
        if path.is_symlink() and not path.name.startswith("_") and path.name not in listed:
            path.unlink()
    for name in names:
        link(target.bronze / name, source.bronze / name)
    logger.info("%s: %d bronze items linked to %s", target.bronze, len(names), source.bronze)
