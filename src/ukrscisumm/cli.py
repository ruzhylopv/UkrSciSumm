import json
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from ukrscisumm.align import run_align
from ukrscisumm.batches import run_batch, run_batches, write_batches
from ukrscisumm.calibration import run_pairing_eval
from ukrscisumm.catalog import run_catalog
from ukrscisumm.check import run_check
from ukrscisumm.classify import run_classify
from ukrscisumm.evaluation.config import EVALUATION_CONFIG_PATH, load_evaluation_config
from ukrscisumm.export import TASKS, run_export
from ukrscisumm.fetch import (
    ListingMethod,
    PoliteSession,
    fetch_candidates,
    fetch_items,
    list_collections,
    read_handle_list,
)
from ukrscisumm.funnel import write_funnel
from ukrscisumm.harvest import harvest_repositories
from ukrscisumm.inference import (
    InferenceJob,
    SummaryStrategy,
    check_inference_inputs,
    configure_model,
    merge_inference_shards,
    run_inference_shard,
)
from ukrscisumm.licenses import run_licenses
from ukrscisumm.matching import run_pairing
from ukrscisumm.meta import run_meta
from ukrscisumm.pipeline import Layers, configure_logging
from ukrscisumm.prefilter import run_prefilter
from ukrscisumm.release import (
    build_dataset_release,
    load_token_counters,
    write_examples_within_length,
    write_longest_examples,
)
from ukrscisumm.repositories import filter_repositories
from ukrscisumm.settings import DATA_ROOT, REPOSITORY_ROOT, load_settings
from ukrscisumm.structure import run_structure
from ukrscisumm.subset import draw_subset, materialize_subset, write_subset_manifest
from ukrscisumm.summarization import load_summarization_config
from ukrscisumm.summarization.prompts import section_summary_template
from ukrscisumm.texts import run_texts
from ukrscisumm.training.artifacts import describe_training_run, summarize_training_runs
from ukrscisumm.training.config import load_training_config

app = typer.Typer(
    help="UkrSciSumm data pipeline: DSpace -> bronze -> silver -> gold.", no_args_is_help=True
)

RootOption = Annotated[
    Path, typer.Option(help="Data root holding bronze/, silver/, gold/, quarantine/.")
]
RequestsOption = Annotated[
    Path,
    typer.Option(
        "--input",
        help="Section requests, one JSON object per line: id and text, or id, pages_path, "
        "start, end and optional heading_starts of a silver span.",
    ),
]
RunDirectoryOption = Annotated[
    Path, typer.Option(help="Run directory for shard records, manifests and summaries.jsonl.")
]
MANIFESTS = REPOSITORY_ROOT / "manifests"
CONFIG = REPOSITORY_ROOT / "config"
BATCHES = MANIFESTS / "batches"


@app.callback()
def main() -> None:
    """Log to stdout with a timestamp, level and logger name."""
    configure_logging()


@app.command()
def harvest(
    source: Annotated[
        Path, typer.Option(help="DSpace REST API roots, one per line, «#» starts a comment.")
    ] = MANIFESTS
    / "dspace-repositories.txt",
    refresh: Annotated[bool, typer.Option(help="Harvest finished repositories again.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Bronze: harvest the metadata of every repository item into bronze/_metadata, no files."""
    harvest_repositories(read_handle_list(source), Layers(root), load_settings().fetch, refresh)


@app.command()
def prefilter(root: RootOption = DATA_ROOT) -> None:
    """Bronze: flag dissertation and autoreferat candidates among the harvested items."""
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
    """Bronze: fetch the prefilter candidates into bronze, as is; or the given items or whole
    collections."""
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
def batches(
    output: Annotated[Path, typer.Option(help="Folder of the batch lists.")] = BATCHES,
    root: RootOption = DATA_ROOT,
) -> None:
    """Pull the receipts of the raw items from UKRSCISUMM_REMOTE_ITEMS and cut the items into
    batch lists of one repository each, at most [batches] max_gigabytes of PDFs."""
    write_batches(root, output, load_settings().batches.max_gigabytes)


@app.command()
def bronze(root: RootOption = DATA_ROOT) -> None:
    """Run the bronze steps prefilter and fetch over the harvested metadata; harvest is slow and
    runs on its own."""
    run_prefilter(root)
    fetch_candidates(root, load_settings().fetch)


@app.command()
def classify(
    refresh: Annotated[
        bool, typer.Option(help="Classify documents that already have a document.json.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Silver step 1: classify every bronze PDF as a document; incremental, see --refresh."""
    run_classify(root, refresh)


@app.command()
def texts(
    refresh: Annotated[
        bool, typer.Option(help="Extract documents that already have a text.json or failed.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Silver step 2: extract page-level text per document, detect its language and run quality
    checks; incremental, see --refresh."""
    run_texts(root, refresh)


RefreshOption = Annotated[
    bool, typer.Option(help="Process documents whose output exists again, after a code change.")
]


@app.command()
def meta(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Silver step 3: collect metadata and match keys into meta.json per document."""
    run_meta(root, refresh)


@app.command()
def structure(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Silver step 4: recover the structure of every dissertation and autoreferat on its own."""
    run_structure(root, refresh)


@app.command()
def check(refresh: RefreshOption = False, root: RootOption = DATA_ROOT) -> None:
    """Silver step 5: identity checks that quarantine, quality checks that only flag."""
    run_check(root, refresh)


@app.command()
def catalog(root: RootOption = DATA_ROOT) -> None:
    """Silver step 6: write silver/_catalog.parquet, one row per bronze file and its keys."""
    run_catalog(root)


@app.command()
def pair(root: RootOption = DATA_ROOT) -> None:
    """Silver step 7: candidate edges with features and scores, one-to-one matching, unmatched
    documents with reasons, author-grouped splits in silver/pairs."""
    run_pairing(root)


@app.command()
def align(root: RootOption = DATA_ROOT) -> None:
    """Silver step 8: align the accepted pairs into examples in silver/alignments."""
    run_align(root)


@app.command("run-batches")
def run_all_batches(
    refresh: Annotated[
        bool, typer.Option(help="Run every batch again, reprocessing documents with output.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Run every batch of manifests/batches in order like silver --batch, skipping the batches
    this data root already pushed; rerun it after a stop to resume. The first failure stops it."""
    run_batches(root, BATCHES, refresh)


@app.command()
def silver(
    refresh: RefreshOption = False,
    root: RootOption = DATA_ROOT,
    batch: Annotated[
        str | None,
        typer.Option(
            help="Run only steps 1 to 5 on this batch of manifests/batches, pulling its items "
            "from the drive and mirroring its documents back."
        ),
    ] = None,
    global_only: Annotated[
        bool,
        typer.Option(
            help="Run only steps 6 to 8 over the silver outputs, after every batch has run, "
            "since the batches delete the PDFs steps 1 to 5 read."
        ),
    ] = False,
) -> None:
    """Run the silver steps 1 to 8: classify, texts, meta, structure, check, catalog, pair, align.
    --refresh applies to the per-document steps 1 to 5."""
    if batch and global_only:
        raise typer.BadParameter("--batch and --global-only exclude each other")
    if batch:
        run_batch(root, BATCHES / f"{batch}.txt", refresh)
        return
    if not global_only:
        run_classify(root, refresh)
        run_texts(root, refresh)
        run_meta(root, refresh)
        run_structure(root, refresh)
        run_check(root, refresh)
    run_catalog(root)
    run_pairing(root)
    run_align(root)


@app.command()
def pairing_eval(
    output: Annotated[Path, typer.Option(help="Folder of the report.")] = REPOSITORY_ROOT
    / ".artifacts"
    / "pairing"
    / "eval",
    root: RootOption = DATA_ROOT,
) -> None:
    """Score the calibration set and the witness cases against the pairs of a root."""
    run_pairing_eval(root, output)


@app.command()
def licenses(
    refresh: Annotated[bool, typer.Option(help="Fetch items that have a license receipt.")] = False,
    skip_fetch: Annotated[bool, typer.Option(help="Do not use the network.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Gold step 1: fetch the licenses of the items behind aligned pairs into bronze/_licenses,
    then normalize them into silver/licenses.parquet."""
    run_licenses(root, not skip_fetch, refresh)


@app.command()
def export(root: RootOption = DATA_ROOT) -> None:
    """Gold step 2: export the benchmark and the analytics without source text into gold/."""
    run_export(root)


@app.command()
def gold(
    skip_licenses_fetch: Annotated[
        bool, typer.Option(help="Do not fetch licenses, use the receipts on disk.")
    ] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Run the gold steps: fetch and normalize the licenses of the aligned pairs, then export the
    benchmark and the analytics without source text."""
    run_licenses(root, not skip_licenses_fetch)
    run_export(root)


@app.command()
def e2e(
    skip_fetch: Annotated[bool, typer.Option(help="Do not fetch, use what bronze has.")] = False,
    report_only: Annotated[bool, typer.Option(help="Run nothing, only count from disk.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Run bronze (prefilter, fetch), silver, gold and the funnel over the bronze of the data
    root."""
    if not report_only:
        if not skip_fetch:
            bronze(root)
        silver(False, root)
        gold(skip_fetch, root)
    write_funnel(root)


@app.command()
def summarize(
    input_path: RequestsOption,
    output_dir: RunDirectoryOption,
    model_config: Annotated[Path, typer.Option(help="Model TOML.")] = CONFIG / "lapa.toml",
    summarization_config: Annotated[
        Path, typer.Option(help="Summarization TOML of scientific summarization.")
    ] = CONFIG
    / "summarization.toml",
    strategy: Annotated[
        SummaryStrategy | None, typer.Option(help="Override the configured strategy.")
    ] = None,
    prompt_version: Annotated[
        str | None,
        typer.Option(
            help="Write plain-text summaries with this section summary prompt, the one used "
            "for fine-tuning, instead of scientific summarization."
        ),
    ] = None,
    model_id: Annotated[
        str | None, typer.Option(help="Override the checkpoint, such as a Full SFT model/ dir.")
    ] = None,
    revision: Annotated[str | None, typer.Option(help="Override the checkpoint revision.")] = None,
    adapter_path: Annotated[
        str | None, typer.Option(help="Attach a trained LoRA adapter/ dir without merging.")
    ] = None,
    local_files_only: Annotated[
        bool, typer.Option(help="Load only local or cached model artifacts.")
    ] = False,
    max_new_tokens: Annotated[
        str | None, typer.Option(help="Output token limit or auto, for --prompt-version.")
    ] = None,
    shard_index: Annotated[int, typer.Option(help="Zero-based worker index.")] = 0,
    shard_count: Annotated[int, typer.Option(help="Workers sharing the requests.")] = 1,
    resume: Annotated[
        bool, typer.Option(help="Append to this worker's records, skipping completed requests.")
    ] = False,
    check_only: Annotated[
        bool,
        typer.Option(
            help="Validate requests, sources, output state and the cached tokenizer without "
            "loading weights, then exit."
        ),
    ] = False,
) -> None:
    """Summarize prepared sections with the configured model, one worker per GPU; each worker
    takes the requests whose position modulo --shard-count equals --shard-index."""
    if not 0 <= shard_index < shard_count:
        raise typer.BadParameter("--shard-index must be at least 0 and below --shard-count")
    if prompt_version is not None:
        try:
            section_summary_template(prompt_version)
        except FileNotFoundError as error:
            raise typer.BadParameter(f"Unknown --prompt-version {prompt_version!r}") from error
    summarization = load_summarization_config(summarization_config)
    if strategy is not None:
        summarization = replace(summarization, strategy=strategy.value)
    job = InferenceJob(
        requests_path=input_path,
        output_dir=output_dir,
        model=configure_model(
            model_config, model_id, revision, adapter_path, local_files_only, max_new_tokens
        ),
        summarization=summarization,
        prompt_version=prompt_version,
        config_paths=(model_config, summarization_config),
        shard_index=shard_index,
        shard_count=shard_count,
        should_resume=resume,
    )
    if check_only:
        report = check_inference_inputs(job)
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
        if report["invalid_requests"]:
            raise typer.Exit(1)
        return
    run_inference_shard(job)


@app.command()
def merge_summaries(
    input_path: RequestsOption,
    output_dir: RunDirectoryOption,
    shard_count: Annotated[int, typer.Option(help="Workers used for the run.")],
    overwrite: Annotated[bool, typer.Option(help="Replace an existing summaries.jsonl.")] = False,
) -> None:
    """Merge the shard records of a run into summaries.jsonl in request order; exit with 1 when
    a request failed or has no record."""
    report = merge_inference_shards(input_path, output_dir, shard_count, overwrite)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if report["missing"] or report["failed"]:
        raise typer.Exit(1)


@app.command()
def checkpoints(
    output_dir: Annotated[Path, typer.Argument(help="Training run directory.")],
) -> None:
    """Report the status, final artifacts and checkpoint completeness of a training run, with
    the newest complete checkpoint to resume from."""
    typer.echo(json.dumps(describe_training_run(output_dir), ensure_ascii=False, indent=2))


@app.command("training-runs")
def training_runs(
    runs_dir: Annotated[Path, typer.Argument(help="Directory holding training run directories.")],
) -> None:
    """Tabulate training runs: status, steps, examples seen, losses, peak GPU memory, hours."""
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        fmt_str_lengths=60,
        tbl_hide_column_data_types=True,
    ):
        typer.echo(summarize_training_runs(runs_dir))


@app.command("limit-examples")
def limit_examples(
    release_dir: Annotated[Path, typer.Argument(help="Dataset release directory.")],
    output_dir: Annotated[Path, typer.Option(help="Destination of the two split files.")],
    training_config: Annotated[
        Path, typer.Option(help="Training TOML whose max_seq_length and prompt_version apply.")
    ] = CONFIG
    / "full_sft.toml",
    model_config: Annotated[
        Path, typer.Option(help="Model TOML whose tokenizer counts tokens.")
    ] = CONFIG
    / "lapa.toml",
    local_files_only: Annotated[bool, typer.Option(help="Load only the cached tokenizer.")] = False,
) -> None:
    """Copy the train and validation examples of a release that fit a shorter max_seq_length."""
    training = load_training_config(training_config).training
    report = write_examples_within_length(
        release_dir,
        output_dir,
        training.prompt_version,
        load_token_counters(model_config, local_files_only)[1],
        training.max_seq_length,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("longest-examples")
def longest_examples(
    release_dir: Annotated[Path, typer.Argument(help="Dataset release directory.")],
    output_dir: Annotated[Path, typer.Option(help="Destination of the two split files.")],
    train_count: Annotated[int, typer.Option(min=1, help="Number of train examples.")] = 8,
    validation_count: Annotated[
        int, typer.Option(min=1, help="Number of validation examples.")
    ] = 4,
    model_config: Annotated[
        Path, typer.Option(help="Model TOML whose tokenizer counts tokens.")
    ] = CONFIG
    / "lapa.toml",
    training_config: Annotated[
        Path, typer.Option(help="Training TOML whose prompt_version formats examples.")
    ] = CONFIG
    / "full_sft.toml",
    local_files_only: Annotated[bool, typer.Option(help="Load only the cached tokenizer.")] = False,
) -> None:
    """Copy the longest train and validation examples of a release for a training smoke test."""
    count_sequence_tokens = load_token_counters(model_config, local_files_only)[1]
    selected = write_longest_examples(
        release_dir,
        output_dir,
        load_training_config(training_config).training.prompt_version,
        count_sequence_tokens,
        train_count,
        validation_count,
    )
    typer.echo(json.dumps(selected, indent=2))


@app.command("dataset-release")
def dataset_release(
    version: Annotated[
        str, typer.Option(help="Release version, passed to training as --dataset-version.")
    ],
    max_source_tokens: Annotated[
        int, typer.Option(min=1, help="Largest source length in model tokens, in every split.")
    ],
    output_dir: Annotated[Path, typer.Option(help="New release directory.")],
    task: Annotated[
        list[str] | None,
        typer.Option(help=f"Benchmark task to release, repeatable; default all of {TASKS}."),
    ] = None,
    model_config: Annotated[
        Path, typer.Option(help="Model TOML whose tokenizer counts tokens.")
    ] = CONFIG
    / "lapa.toml",
    training_config: Annotated[
        Path,
        typer.Option(
            help="Training TOML whose max_seq_length and prompt_version bound train and "
            "validation examples."
        ),
    ] = CONFIG
    / "lora.toml",
    local_files_only: Annotated[bool, typer.Option(help="Load only the cached tokenizer.")] = False,
    root: RootOption = DATA_ROOT,
) -> None:
    """Freeze train, validation and test files of the gold benchmark from the split assignment
    in silver/pairs/splits.parquet, with leakage checks and a manifest."""
    training = load_training_config(training_config).training
    count_tokens, count_sequence_tokens, tokenizer_identity = load_token_counters(
        model_config, local_files_only
    )
    manifest = build_dataset_release(
        root,
        version,
        task or list(TASKS),
        max_source_tokens,
        training.max_seq_length,
        training.prompt_version,
        output_dir,
        count_tokens,
        count_sequence_tokens,
        tokenizer_identity,
    )
    shown = ("version", "split_settings", "counts", "train_reference_tokens", "test_hash")
    typer.echo(json.dumps({key: manifest[key] for key in shown}, ensure_ascii=False, indent=2))


@app.command()
def evaluate(
    dataset: Annotated[
        Path, typer.Option(help="Dataset release directory; only its test split is scored.")
    ],
    predictions: Annotated[
        Path, typer.Option(help="Inference run directory holding summaries.jsonl.")
    ],
    output_dir: Annotated[
        Path | None, typer.Option(help="Destination, PREDICTIONS/evaluation by default.")
    ] = None,
    metrics: Annotated[
        str, typer.Option(help="Comma-separated subset of rouge, chrf and bertscore.")
    ] = "rouge,chrf,bertscore",
    config_path: Annotated[
        Path, typer.Option("--config", help="Evaluation TOML.")
    ] = EVALUATION_CONFIG_PATH,
    local_files_only: Annotated[bool, typer.Option(help="Load only the cached encoder.")] = False,
    check_only: Annotated[
        bool,
        typer.Option(
            help="Check the release, predictions and trained model, and that the encoder is "
            "cached, without loading weights, then exit."
        ),
    ] = False,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing output directory.")] = False,
    training_release: Annotated[
        str | None,
        typer.Option(
            help="Release a trained model was trained on, declared when its run directory "
            "has no run.json, such as for a Hub adapter; recorded as declared."
        ),
    ] = None,
) -> None:
    """Score one model's predictions on the test split of a dataset release with lemmatized
    ROUGE, chrF++ and BERTScore, with clustered bootstrap intervals and no text in the
    outputs."""
    from ukrscisumm.evaluation.scoring import run_evaluation

    result = run_evaluation(
        dataset,
        predictions,
        load_evaluation_config(config_path),
        [name.strip() for name in metrics.split(",") if name.strip()],
        output_dir,
        local_files_only,
        check_only,
        overwrite,
        config_path,
        training_release,
    )
    if check_only:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("compare-evaluations")
def compare_evaluations_command(
    baseline: Annotated[
        Path, typer.Option(help="Evaluation directory of the baseline, the base model.")
    ],
    candidate: Annotated[
        list[Path], typer.Option(help="Evaluation directory of a trained model, repeatable.")
    ],
    output_dir: Annotated[Path, typer.Option(help="New directory for the comparison.")],
) -> None:
    """Compare trained models with the baseline on the same test split by paired clustered
    bootstrap differences; write comparison.json and comparison.md."""
    from ukrscisumm.evaluation.scoring import compare_evaluations

    compare_evaluations(baseline, candidate, output_dir)


@app.command("evaluate-faithfulness")
def evaluate_faithfulness(
    dataset: Annotated[
        Path, typer.Option(help="Dataset release directory; only its test split is checked.")
    ],
    predictions: Annotated[
        Path, typer.Option(help="Inference run directory holding summaries.jsonl.")
    ],
    output_dir: Annotated[
        Path | None, typer.Option(help="Destination, PREDICTIONS/faithfulness by default.")
    ] = None,
    metrics: Annotated[
        str, typer.Option(help="Comma-separated subset of numbers and entailment.")
    ] = "numbers,entailment",
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Faithfulness TOML, config/faithfulness.toml by default."),
    ] = None,
    local_files_only: Annotated[bool, typer.Option(help="Load only the cached NLI model.")] = False,
    check_only: Annotated[
        bool,
        typer.Option(
            help="Check the release, predictions and trained model, and that the NLI model is "
            "cached, without loading weights, then exit."
        ),
    ] = False,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing output directory.")] = False,
) -> None:
    """Check one model's predictions on the test split against their sources: numbers absent
    from the source and NLI entailment of every summary sentence, with clustered bootstrap
    intervals and no text in the outputs."""
    from ukrscisumm.evaluation.faithfulness import (
        FAITHFULNESS_CONFIG_PATH,
        load_faithfulness_config,
        run_faithfulness,
    )

    path = config_path or FAITHFULNESS_CONFIG_PATH
    result = run_faithfulness(
        dataset,
        predictions,
        load_faithfulness_config(path),
        [name.strip() for name in metrics.split(",") if name.strip()],
        output_dir,
        local_files_only,
        check_only,
        overwrite,
        path,
    )
    if check_only:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("compare-faithfulness")
def compare_faithfulness_command(
    baseline: Annotated[
        Path, typer.Option(help="Faithfulness directory of the baseline, the base model.")
    ],
    candidate: Annotated[
        list[Path], typer.Option(help="Faithfulness directory of a trained model, repeatable.")
    ],
    output_dir: Annotated[Path, typer.Option(help="New directory for the comparison.")],
) -> None:
    """Compare trained models with the baseline on faithfulness by paired clustered bootstrap
    differences; write comparison.json and comparison.md."""
    from ukrscisumm.evaluation.faithfulness import compare_faithfulness

    compare_faithfulness(baseline, candidate, output_dir)
