import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from ukrscisumm.fetch import (
    ListingMethod,
    PoliteSession,
    fetch_items,
    list_collections,
    read_handle_list,
)
from ukrscisumm.funnel import write_funnel
from ukrscisumm.gate import run_gate
from ukrscisumm.meta import run_meta
from ukrscisumm.roles import run_roles
from ukrscisumm.settings import DATA_ROOT, load_settings
from ukrscisumm.structure import run_structure
from ukrscisumm.texts import run_texts

app = typer.Typer(
    help="UkrSciSumm data pipeline: DSpace -> bronze -> silver.", no_args_is_help=True
)

RootOption = Annotated[Path, typer.Option(help="Data root holding bronze/, silver/, quarantine/.")]
SILVER_STEPS = (run_roles, run_texts, run_meta, run_structure, run_gate)


@app.callback()
def configure_logging() -> None:
    """Log to stdout with a timestamp, level and logger name."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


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
    """Fetch DSpace items or whole collections into bronze, as is."""
    settings = load_settings().fetch
    session = PoliteSession(settings)
    item_urls = list(urls or []) + (read_handle_list(from_file) if from_file else [])
    if collection:
        item_urls += list_collections(session, collection, host or settings.host, via, root)
        if list_only:
            return
    if not item_urls:
        raise typer.BadParameter("give handle URLs, --from-file or --collection")
    fetch_items(list(dict.fromkeys(item_urls)), root, session)


@app.command()
def roles(root: RootOption = DATA_ROOT) -> None:
    """Step 1: assign roles to bronze files; rebuilds silver/ and quarantine/."""
    run_roles(root)


@app.command()
def texts(root: RootOption = DATA_ROOT) -> None:
    """Step 2: extract page-level text and run quality checks."""
    run_texts(root)


@app.command()
def meta(root: RootOption = DATA_ROOT) -> None:
    """Step 3: collect metadata into meta.json."""
    run_meta(root)


@app.command()
def structure(root: RootOption = DATA_ROOT) -> None:
    """Step 4: recover the structure of the dissertation and the autoreferat."""
    run_structure(root)


@app.command()
def gate(root: RootOption = DATA_ROOT) -> None:
    """Step 5: final checks before gold, report on failures."""
    run_gate(root)


@app.command()
def silver(root: RootOption = DATA_ROOT) -> None:
    """Run steps 1 to 5: bronze -> silver."""
    for step in SILVER_STEPS:
        step(root)


@app.command()
def e2e(
    handles: Annotated[Path, typer.Argument(help="File with item handle URLs.")],
    skip_fetch: Annotated[bool, typer.Option(help="Do not fetch, use what bronze has.")] = False,
    report_only: Annotated[bool, typer.Option(help="Run nothing, only count from disk.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Fetch a handle list into bronze, run bronze -> silver and report the funnel."""
    urls = read_handle_list(handles)
    if not report_only:
        if not skip_fetch:
            fetch_items(urls, root, PoliteSession(load_settings().fetch))
        silver(root)
    write_funnel(root, handles, urls)
