from pathlib import Path
from typing import Annotated

import typer

from ukrscisumm.calibration import run_pairing_eval
from ukrscisumm.catalog import run_catalog
from ukrscisumm.check import run_check
from ukrscisumm.classify import run_classify
from ukrscisumm.export import run_export
from ukrscisumm.fetch import (
    ListingMethod,
    PoliteSession,
    fetch_candidates,
    fetch_items,
    list_collections,
    read_handle_list,
)
from ukrscisumm.funnel import write_funnel
from ukrscisumm.licenses import run_licenses
from ukrscisumm.matching import run_gold
from ukrscisumm.meta import run_meta
from ukrscisumm.pipeline import Layers, configure_logging
from ukrscisumm.platinum import run_align
from ukrscisumm.prefilter import run_prefilter
from ukrscisumm.repositories import filter_repositories
from ukrscisumm.settings import DATA_ROOT, REPOSITORY_ROOT, load_settings
from ukrscisumm.stone import harvest_repositories
from ukrscisumm.structure import run_structure
from ukrscisumm.subset import draw_subset, materialize_subset, write_subset_manifest
from ukrscisumm.texts import run_texts

app = typer.Typer(
    help="UkrSciSumm data pipeline: DSpace -> stone -> bronze -> silver.", no_args_is_help=True
)

RootOption = Annotated[
    Path, typer.Option(help="Data root holding stone/, bronze/, silver/, quarantine/.")
]
MANIFESTS = REPOSITORY_ROOT / "manifests"


@app.callback()
def main() -> None:
    """Log to stdout with a timestamp, level and logger name."""
    configure_logging()


@app.command()
def stone(
    source: Annotated[
        Path, typer.Option(help="DSpace REST API roots, one per line, «#» starts a comment.")
    ] = MANIFESTS
    / "dspace-repositories.txt",
    refresh: Annotated[bool, typer.Option(help="Harvest finished repositories again.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Harvest the metadata of every item of every repository into stone, no files."""
    harvest_repositories(read_handle_list(source), Layers(root), load_settings().fetch, refresh)


@app.command()
def prefilter(root: RootOption = DATA_ROOT) -> None:
    """Bronze step 1: flag dissertation and autoreferat candidates among the stone items."""
    run_prefilter(root)


@app.command()
def fetch(
    urls: Annotated[list[str] | None, typer.Argument(help="Item handle URLs.")] = None,
    from_file: Annotated[
        Path | None, typer.Option(help="File with item handle URLs, «#» starts a comment.")
    ] = None,
    collection: Annotated[
        list[str] | None,
        typer.Option(
            help="Collection or community: handle, handle URL, page URL or uuid. Repeatable."
        ),
    ] = None,
    via: Annotated[
        ListingMethod,
        typer.Option(help="How to list a collection; REST falls back to OAI on error."),
    ] = ListingMethod.REST,
    list_only: Annotated[
        bool, typer.Option(help="Save the collection item list, fetch nothing.")
    ] = False,
    host: Annotated[str | None, typer.Option(help="Repository of bare handles and uuids.")] = None,
    root: RootOption = DATA_ROOT,
) -> None:
    """Bronze step 2: fetch the prefilter candidates into bronze, as is; or the given items or
    whole collections."""
    settings = load_settings().fetch
    if not (urls or from_file or collection):
        fetch_candidates(root, settings)
        return
    session = PoliteSession(settings)
    item_urls = list(urls or []) + (read_handle_list(from_file) if from_file else [])
    if collection:
        item_urls += list_collections(session, collection, host or settings.host, via, root)
        if list_only:
            return
    if not item_urls:
        raise typer.BadParameter("no items found in the given lists or collections")
    fetch_items(list(dict.fromkeys(item_urls)), root, session)


@app.command()
def probe_repositories(
    source: Annotated[
        Path, typer.Option(help="Repository URLs, one per line, «#» starts a comment.")
    ] = MANIFESTS
    / "repositories.txt",
    target: Annotated[
        Path, typer.Option(help="Output: DSpace REST API roots without Cloudflare.")
    ] = MANIFESTS
    / "dspace-repositories.txt",
    report: Annotated[
        Path,
        typer.Option(help="Output: probe outcome of every repository, Cloudflare marks included."),
    ] = MANIFESTS
    / "repository-probes.json",
) -> None:
    """Keep the repositories serving a DSpace 7+ REST API, write their API roots and a report."""
    settings = load_settings()
    filter_repositories(source, target, report, settings.fetch, settings.probe)


@app.command()
def subset(
    draw: Annotated[
        bool, typer.Option(help="Draw the list again from the full root and overwrite it.")
    ] = False,
    target_items: Annotated[int, typer.Option(help="Approximate items when drawing.")] = 500,
    manifest: Annotated[
        Path, typer.Option(help="Bronze folder names, one per line, «#» starts a comment.")
    ] = MANIFESTS
    / "dev-subset.txt",
    source: Annotated[Path, typer.Option(help="Full data root to link to.")] = DATA_ROOT,
    root: Annotated[Path, typer.Option(help="Subset data root to build.")] = REPOSITORY_ROOT
    / ".data-dev",
) -> None:
    """Build the development data root of symlinks to the bronze items of the subset list."""
    if draw:
        write_subset_manifest(manifest, draw_subset(source, target_items), target_items)
    materialize_subset(source, root, read_handle_list(manifest))


@app.command()
def bronze(root: RootOption = DATA_ROOT) -> None:
    """Run bronze steps 1 and 2: stone -> prefilter -> fetch."""
    run_prefilter(root)
    fetch_candidates(root, load_settings().fetch)


@app.command()
def classify(
    refresh: Annotated[
        bool, typer.Option(help="Classify documents that already have a document.json.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Step 1: classify every bronze PDF as a document; incremental, see --refresh."""
    run_classify(root, refresh)


@app.command()
def texts(
    refresh: Annotated[
        bool, typer.Option(help="Extract documents that already have a text.json or failed.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Step 2: extract page-level text per document, detect its language and run quality
    checks; incremental, see --refresh."""
    run_texts(root, refresh)


RefreshOption = Annotated[
    bool, typer.Option(help="Process documents whose output exists again, after a code change.")
]


@app.command()
def meta(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Step 3: collect metadata and match keys into meta.json per document."""
    run_meta(root, refresh)


@app.command()
def structure(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Step 4: recover the structure of every dissertation and autoreferat on its own."""
    run_structure(root, refresh)


@app.command()
def check(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Step 5: identity checks that quarantine, quality checks that only flag."""
    run_check(root, refresh)


@app.command()
def catalog(root: RootOption = DATA_ROOT) -> None:
    """Step 6: write silver/_catalog.parquet, one row per bronze file with its match keys."""
    run_catalog(root)


@app.command()
def silver(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Run the silver steps 1 to 6: classify, texts, meta, structure, check, catalog."""
    run_classify(root, refresh)
    run_texts(root, refresh)
    run_meta(root, refresh)
    run_structure(root, refresh)
    run_check(root, refresh)
    run_catalog(root)


@app.command()
def gold(root: RootOption = DATA_ROOT) -> None:
    """Gold: candidate edges with features and scores, one-to-one matching, unmatched documents
    with reasons, author-grouped splits."""
    run_gold(root)


@app.command()
def pairing_eval(
    output: Annotated[Path, typer.Option(help="Folder of the report.")] = REPOSITORY_ROOT
    / ".artifacts"
    / "pairing"
    / "eval",
    root: RootOption = DATA_ROOT,
) -> None:
    """Score the calibration set and the witness cases against the gold outputs of a root."""
    run_pairing_eval(root, output)


@app.command()
def licenses(
    refresh: Annotated[bool, typer.Option(help="Fetch items that have a license receipt.")] = False,
    skip_fetch: Annotated[bool, typer.Option(help="Do not use the network.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Fetch the licenses of the items behind aligned pairs, then normalize them into
    platinum/licenses.parquet."""
    run_licenses(root, not skip_fetch, refresh)


@app.command()
def platinum(
    skip_licenses_fetch: Annotated[
        bool, typer.Option(help="Do not fetch licenses, use the receipts on disk.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Platinum: align the accepted pairs into examples, fetch and normalize their licenses, then
    export the benchmark and the analytics without source text."""
    run_align(root)
    run_licenses(root, not skip_licenses_fetch)
    run_export(root)


@app.command()
def e2e(
    skip_fetch: Annotated[bool, typer.Option(help="Do not fetch, use what bronze has.")] = False,
    report_only: Annotated[bool, typer.Option(help="Run nothing, only count from disk.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Run bronze (prefilter, fetch), silver, gold, platinum and the funnel over the bronze of the
    data root."""
    if not report_only:
        if not skip_fetch:
            bronze(root)
        silver(False, root)
        run_gold(root)
        platinum(skip_fetch, root)
    write_funnel(root)
