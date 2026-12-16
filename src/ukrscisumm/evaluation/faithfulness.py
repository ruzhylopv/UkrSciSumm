import hashlib
import json
import logging
import time
import tomllib
from hashlib import sha256
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict

from ukrscisumm.evaluation.bootstrap import bootstrap_difference, bootstrap_mean
from ukrscisumm.evaluation.config import BootstrapSettings
from ukrscisumm.evaluation.entailment import (
    EntailmentSettings,
    check_classifier_cached,
    load_classifier,
    score_entailment,
)
from ukrscisumm.evaluation.numbers import check_numbers
from ukrscisumm.evaluation.scoring import (
    ALL_EXAMPLES,
    EVALUATION_FILE,
    check_predictions,
    check_training_release,
    library_versions,
    read_predictions,
    transpose,
    write_directory,
)
from ukrscisumm.inference import MERGED_FILE
from ukrscisumm.release import load_test_split
from ukrscisumm.settings import REPOSITORY_ROOT
from ukrscisumm.storage import load_json, markdown_table
from ukrscisumm.training.artifacts import (
    collect_code_revision,
    collect_scheduler_environment,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

FAITHFULNESS_CONFIG_PATH = REPOSITORY_ROOT / "config" / "faithfulness.toml"
FAITHFULNESS_METRICS = ("numbers", "entailment")
RUNTIME_FIELDS = {"entailment": {"device", "batch_size"}}
SCORES_FILE = "scores.jsonl"
METRICS_FILE = "metrics.json"
FAITHFULNESS_FILE = "faithfulness.json"
COMPARISON_FILE = "comparison.json"
COMPARISON_REPORT = "comparison.md"
REPORTED_COLUMNS = {
    "numbers": ["numbers_precision", "has_numbers", "numbers_unsupported"],
    "entailment": [
        "entailment_score",
        "entailment_supported_share",
        "entailment_contradicted_share",
        "prediction_sentences",
    ],
}
COMPARED_FIELDS = (
    ("release", "test_hash"),
    ("configuration", "hash"),
    ("model", "task"),
    ("model", "prompt_version"),
    ("model", "max_new_tokens"),
)


class FaithfulnessConfig(BaseModel):
    """Settings of the faithfulness checks, one table each in config/faithfulness.toml.

    Attributes:
        entailment: NLI model, chunking and verdict settings.
        bootstrap: Interval settings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entailment: EntailmentSettings = EntailmentSettings()
    bootstrap: BootstrapSettings = BootstrapSettings()


def load_faithfulness_config(path: Path = FAITHFULNESS_CONFIG_PATH) -> FaithfulnessConfig:
    """Read and validate the faithfulness configuration.

    Args:
        path: TOML file with the entailment and bootstrap tables.

    Returns:
        The validated settings, with documented defaults for omitted options.
    """
    with path.open("rb") as file:
        return FaithfulnessConfig.model_validate(tomllib.load(file))


def faithfulness_configuration_hash(config: FaithfulnessConfig) -> str:
    """Hash the settings that define the scores; device and batch size are excluded.

    Args:
        config: Faithfulness settings.

    Returns:
        SHA-256 of the canonical JSON of the score-defining settings.
    """
    values = config.model_dump()
    for table, names in RUNTIME_FIELDS.items():
        for name in names:
            del values[table][name]
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def resolve_training(
    runtime: dict[str, Any], version: str, test_hash: str, predictions_dir: Path
) -> dict[str, Any] | None:
    """Confirm that a trained model was not trained on the scored test split.

    Prediction runs copied from the cluster lack the training run directory, so the check
    of the relevance evaluation in predictions_dir/evaluation is reused when it scored these
    exact predictions on this test split. Otherwise the run.json check of the relevance scorer
    runs, which needs the artifact directory; a trained artifact without either is refused.

    Args:
        runtime: Model id, revision and adapter path from the prediction records.
        version: Release version.
        test_hash: Test hash of the release.
        predictions_dir: Inference run directory.

    Returns:
        The training run directory, status and dataset version, or None for the base model.
    """
    relevance_file = predictions_dir / "evaluation" / EVALUATION_FILE
    digest = sha256((predictions_dir / MERGED_FILE).read_bytes()).hexdigest()
    if relevance_file.exists():
        relevance = load_json(relevance_file)
        if (
            relevance["predictions"]["sha256"] == digest
            and relevance["release"]["test_hash"] == test_hash
        ):
            return relevance["model"]["training"]
    artifact = runtime["adapter_path"] or runtime["model_id"]
    is_trained = bool(runtime["adapter_path"]) or Path(artifact).is_absolute()
    if is_trained and not Path(artifact).exists():
        raise ValueError(
            f"{artifact} is a trained artifact that is not available here; copy the relevance "
            f"evaluation directory of these predictions to {relevance_file.parent}"
        )
    return check_training_release(runtime, version)


def score_faithfulness(
    sources: list[str],
    predictions: list[str],
    metrics: list[str],
    config: FaithfulnessConfig,
    local_files_only: bool,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Compute the selected faithfulness checks of every prediction against its source.

    Args:
        sources: Source texts.
        predictions: Model summaries, aligned with sources.
        metrics: Checks to run, a subset of FAITHFULNESS_METRICS.
        config: Faithfulness settings.
        local_files_only: Whether the NLI model loads only cached files.

    Returns:
        Score columns in example order, and the NLI model details when entailment ran.
    """
    columns: dict[str, list[Any]] = {}
    details: dict[str, Any] = {}
    if "numbers" in metrics:
        rows = [
            check_numbers(source, prediction)
            for source, prediction in zip(sources, predictions, strict=True)
        ]
        columns |= transpose(rows)
        columns["has_numbers"] = [float(bool(row["numbers_total"])) for row in rows]
    if "entailment" in metrics:
        classifier = load_classifier(config.entailment, local_files_only)
        columns |= transpose(score_entailment(classifier, sources, predictions, config.entailment))
        details["classifier"] = {
            "model_id": config.entailment.model_id,
            "revision": classifier.revision,
            "device": str(classifier.model.device),
            "dtype": str(classifier.model.dtype),
        }
    return columns, details


def aggregate_faithfulness(
    scores: pl.DataFrame, columns: list[str], bootstrap: BootstrapSettings
) -> dict[str, Any]:
    """Average each reported column per task and over all examples, skipping examples where
    the column is undefined, with clustered bootstrap intervals.

    Args:
        scores: Per example scores.
        columns: Reported score columns.
        bootstrap: Interval settings.

    Returns:
        Each task and `all` mapped to `n`, `groups`, per column `n`, `mean`, `ci_low` and
        `ci_high`, and `numbers_precision_pooled` (supported share of all prediction numbers,
        None without numbers) when numbers were checked.
    """
    selections = {task: pl.col("task") == task for task in sorted(set(scores["task"]))}
    summary: dict[str, Any] = {}
    for name, condition in {**selections, ALL_EXAMPLES: pl.lit(True)}.items():
        selected = scores.filter(condition)
        entry: dict[str, Any] = {"n": selected.height, "groups": selected["group_id"].n_unique()}
        for column in columns:
            defined = selected.filter(pl.col(column).is_not_null())
            result = bootstrap_mean(
                defined[column].to_list(), defined["group_id"].to_list(), bootstrap
            )
            entry[column] = {key: result[key] for key in ("n", "mean", "ci_low", "ci_high")}
        if "numbers_total" in selected.columns:
            total = sum(selected["numbers_total"].to_list())
            unsupported = sum(selected["numbers_unsupported"].to_list())
            entry["numbers_precision_pooled"] = 1 - unsupported / total if total else None
        summary[name] = entry
    return summary


def run_faithfulness(
    release_dir: Path,
    predictions_dir: Path,
    config: FaithfulnessConfig,
    metrics: list[str],
    output_dir: Path | None = None,
    local_files_only: bool = False,
    should_check_only: bool = False,
    should_overwrite: bool = False,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Check how faithful one model's predictions on the test split are to their sources.

    Applies the prediction checks of the relevance scorer, confirms that a trained model was
    trained on this release, counts prediction numbers absent from the source and checks
    every summary sentence with the NLI model. Writes scores.jsonl, metrics.json and
    faithfulness.json, none of which holds text. With should_check_only it stops after the
    checks and confirms that the NLI model is cached, without loading weights.

    Args:
        release_dir: Dataset release directory.
        predictions_dir: Inference run directory holding summaries.jsonl.
        config: Faithfulness settings.
        metrics: Checks to run, a nonempty subset of FAITHFULNESS_METRICS.
        output_dir: Destination, predictions_dir/faithfulness by default.
        local_files_only: Whether the NLI model loads only cached files.
        should_check_only: Whether to stop after the checks.
        should_overwrite: Whether to replace an existing output directory.
        config_path: Configuration file recorded in faithfulness.json.

    Returns:
        The faithfulness record, or the check report with should_check_only.
    """
    unknown = sorted(set(metrics) - set(FAITHFULNESS_METRICS))
    if unknown or not metrics:
        raise ValueError(
            f"Metrics must be a nonempty subset of {FAITHFULNESS_METRICS}, got unknown {unknown}"
        )
    metrics = [metric for metric in FAITHFULNESS_METRICS if metric in metrics]
    output_dir = output_dir or predictions_dir / "faithfulness"
    if output_dir.exists() and not should_overwrite:
        raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace it")
    started = time.perf_counter()
    split = load_test_split(release_dir)
    records = read_predictions(predictions_dir)
    model = check_predictions(split, records)
    training = resolve_training(model["runtime"], split.version, split.test_hash, predictions_dir)
    if should_check_only:
        return {
            "release": split.version,
            "test_hash": split.test_hash,
            "examples": len(split.references),
            "model": model,
            "training": training,
            "metrics": metrics,
            "classifier_revision": (
                check_classifier_cached(config.entailment) if "entailment" in metrics else None
            ),
        }
    predicted = {record["id"]: record["result"]["text"] for record in records}
    references = split.references
    columns, details = score_faithfulness(
        [split.requests[reference.id] for reference in references],
        [predicted[reference.id] for reference in references],
        metrics,
        config,
        local_files_only,
    )
    scores = pl.DataFrame(
        {
            "id": [reference.id for reference in references],
            "task": [reference.task for reference in references],
            "group_id": [reference.group_id for reference in references],
            **columns,
            "prediction_words": [len(predicted[reference.id].split()) for reference in references],
        }
    )
    reported = [column for metric in metrics for column in REPORTED_COLUMNS[metric]]
    summary = aggregate_faithfulness(scores, reported, config.bootstrap)
    record = {
        "status": "completed",
        "created_at": utc_timestamp(),
        "release": {
            "path": str(release_dir.resolve()),
            "version": split.version,
            "test_hash": split.test_hash,
        },
        "predictions": {
            "path": str(predictions_dir.resolve()),
            "sha256": sha256((predictions_dir / MERGED_FILE).read_bytes()).hexdigest(),
        },
        "model": {
            "task": model["task"],
            "prompt_version": model["prompt_version"],
            "max_new_tokens": model["max_new_tokens"],
            **model["runtime"],
            "training": training,
        },
        "metrics": metrics,
        "reported": reported,
        "configuration": {
            "path": str(config_path) if config_path else None,
            "values": config.model_dump(),
            "hash": faithfulness_configuration_hash(config),
        },
        **details,
        "libraries": library_versions(),
        "code": collect_code_revision(),
        "scheduler": collect_scheduler_environment(),
        "examples": scores.height,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_directory(
        output_dir,
        {SCORES_FILE: scores, METRICS_FILE: {"tasks": summary}, FAITHFULNESS_FILE: record},
        should_overwrite,
    )
    logger.info("Checked faithfulness of %d test examples into %s", scores.height, output_dir)
    return record


def compare_faithfulness(
    baseline_dir: Path, candidate_dirs: list[Path], output_dir: Path
) -> dict[str, Any]:
    """Compare trained models with the baseline on faithfulness by paired clustered bootstrap
    differences over the examples where both models define a score, and write
    comparison.json and comparison.md.

    Refuses candidates that differ from the baseline in test hash, configuration hash, task,
    prompt version, max_new_tokens or checks, and an existing output directory. Models are
    labelled by their prediction run directory.

    Args:
        baseline_dir: Faithfulness directory of the baseline, the base model.
        candidate_dirs: Faithfulness directories of the trained models.
        output_dir: New directory for the comparison.

    Returns:
        The comparison record.
    """
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose a new output directory")
    directories = [baseline_dir, *candidate_dirs]
    labels = [directory.resolve().parent.name for directory in directories]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Prediction run names must differ to label models: {labels}")
    records = [load_json(directory / FAITHFULNESS_FILE) for directory in directories]
    baseline = records[0]
    for directory, record in zip(candidate_dirs, records[1:], strict=True):
        for section, field in COMPARED_FIELDS:
            if record[section][field] != baseline[section][field]:
                raise ValueError(
                    f"{directory} differs from the baseline in {section}.{field}: "
                    f"{record[section][field]!r} != {baseline[section][field]!r}"
                )
        if record["metrics"] != baseline["metrics"]:
            raise ValueError(f"{directory} computed {record['metrics']}, not {baseline['metrics']}")
    bootstrap = BootstrapSettings.model_validate(baseline["configuration"]["values"]["bootstrap"])
    columns = baseline["reported"]
    baseline_scores = pl.read_ndjson(baseline_dir / SCORES_FILE)
    differences: dict[str, Any] = {}
    for label, directory in zip(labels[1:], candidate_dirs, strict=True):
        joined = baseline_scores.join(
            pl.read_ndjson(directory / SCORES_FILE).select("id", *columns),
            on="id",
            suffix="_candidate",
        )
        if joined.height != baseline_scores.height:
            raise ValueError(f"{directory} scored other examples than the baseline")
        selections = {task: pl.col("task") == task for task in sorted(set(joined["task"]))}
        differences[label] = {}
        for name, condition in {**selections, ALL_EXAMPLES: pl.lit(True)}.items():
            selected = joined.filter(condition)
            differences[label][name] = {}
            for column in columns:
                paired = selected.filter(
                    pl.col(column).is_not_null() & pl.col(f"{column}_candidate").is_not_null()
                )
                differences[label][name][column] = bootstrap_difference(
                    paired[column].to_list(),
                    paired[f"{column}_candidate"].to_list(),
                    paired["group_id"].to_list(),
                    bootstrap,
                )
    comparison = {
        "created_at": utc_timestamp(),
        "baseline": {"label": labels[0], "path": str(baseline_dir.resolve())},
        "candidates": [
            {"label": label, "path": str(directory.resolve())}
            for label, directory in zip(labels[1:], candidate_dirs, strict=True)
        ],
        "models": {label: record["model"] for label, record in zip(labels, records, strict=True)},
        "protocol": {
            "release": baseline["release"],
            "configuration_hash": baseline["configuration"]["hash"],
            "configuration": baseline["configuration"]["values"],
            "metrics": baseline["metrics"],
            "classifier": baseline.get("classifier"),
            "code": {label: record["code"] for label, record in zip(labels, records, strict=True)},
        },
        "means": {
            label: load_json(directory / METRICS_FILE)["tasks"]
            for label, directory in zip(labels, directories, strict=True)
        },
        "differences": differences,
    }
    write_directory(
        output_dir,
        {
            COMPARISON_FILE: comparison,
            COMPARISON_REPORT: render_faithfulness_comparison(comparison, labels, columns),
        },
        should_overwrite=False,
    )
    return comparison


def render_faithfulness_comparison(
    comparison: dict[str, Any], labels: list[str], columns: list[str]
) -> list[str]:
    """Render the faithfulness comparison as Markdown: protocol, means and paired differences.

    Args:
        comparison: Comparison record.
        labels: Model labels, the baseline first.
        columns: Reported score columns.

    Returns:
        Markdown lines without any text of the examples.
    """
    protocol = comparison["protocol"]
    baseline_model = comparison["models"][labels[0]]
    lines = [
        f"# Faithfulness on the test split of release {protocol['release']['version']}",
        "",
        f"- Test hash: `{protocol['release']['test_hash']}`",
        f"- Baseline: `{labels[0]}`; candidates: {', '.join(f'`{label}`' for label in labels[1:])}",
        f"- Prompt version `{baseline_model['prompt_version']}`, "
        f"max_new_tokens {baseline_model['max_new_tokens']}",
        f"- Configuration hash: `{protocol['configuration_hash']}`",
        f"- NLI model: `{json.dumps(protocol['classifier'])}`",
        "- Means skip examples where a score is undefined (no numbers, no checked sentences); "
        "differences pair the examples where both models define it",
    ]
    for task in comparison["means"][labels[0]]:
        means = [
            [label, summary[task]["n"]]
            + [
                f"{summary[task][column]['mean']:.3f} "
                f"[{summary[task][column]['ci_low']:.3f}, {summary[task][column]['ci_high']:.3f}] "
                f"(n={summary[task][column]['n']})"
                for column in columns
            ]
            for label, summary in comparison["means"].items()
        ]
        differences = [
            [label]
            + [
                f"{entry[column]['difference']:.3f} "
                f"[{entry[column]['ci_low']:.3f}, {entry[column]['ci_high']:.3f}]"
                for column in columns
            ]
            for label, entry in (
                (label, comparison["differences"][label][task]) for label in labels[1:]
            )
        ]
        lines += ["", f"## {task}", "", *markdown_table(["Model", "n", *columns], means)]
        lines += ["", "Candidate minus baseline:", ""]
        lines += markdown_table(["Candidate", *columns], differences)
    return lines
