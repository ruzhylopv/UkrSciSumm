import importlib.metadata
import json
import logging
import shutil
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import polars as pl

from ukrscisumm.evaluation.bootstrap import bootstrap_difference, bootstrap_mean
from ukrscisumm.evaluation.config import EvaluationConfig, configuration_hash
from ukrscisumm.evaluation.lexical import normalize_text, score_chrf, score_rouge
from ukrscisumm.evaluation.semantic import check_encoder_cached, load_encoder, score_bertscore
from ukrscisumm.inference import MERGED_FILE, read_records
from ukrscisumm.release import EvaluationSplit, load_test_split
from ukrscisumm.storage import load_json, markdown_table, save_json
from ukrscisumm.training.artifacts import (
    collect_code_revision,
    collect_scheduler_environment,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

METRICS = ("rouge", "chrf", "bertscore")
ALL_EXAMPLES = "all"
SCORES_FILE = "scores.jsonl"
METRICS_FILE = "metrics.json"
EVALUATION_FILE = "evaluation.json"
COMPARISON_FILE = "comparison.json"
COMPARISON_REPORT = "comparison.md"
MAX_REPORTED_IDS = 20
LIBRARIES = (
    "rouge-score",
    "sacrebleu",
    "pymorphy3",
    "pymorphy3-dicts-uk",
    "numpy",
    "torch",
    "transformers",
)
COMPARED_FIELDS = (
    ("release", "test_hash"),
    ("configuration", "hash"),
    ("model", "task"),
    ("model", "prompt_version"),
    ("model", "max_new_tokens"),
)


def refuse(ids: list[str], message: str) -> None:
    """Raise with the first identifiers when a check found violations.

    Args:
        ids: Violating example ids.
        message: What the ids violate.
    """
    if ids:
        raise ValueError(f"{message}: {len(ids)} ids, for example {sorted(ids)[:MAX_REPORTED_IDS]}")


def read_predictions(predictions_dir: Path) -> list[dict[str, Any]]:
    """Read the merged records of an inference run.

    Args:
        predictions_dir: Inference run directory holding summaries.jsonl.

    Returns:
        Records in request order.
    """
    path = predictions_dir / MERGED_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run ukrscisumm merge-summaries first")
    records, has_partial_record = read_records(path)
    if has_partial_record:
        raise ValueError(f"{path} ends with an incomplete record")
    return records


def check_predictions(split: EvaluationSplit, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify that the records are complete predictions of exactly this test split from one
    model and one generation setting.

    Refuses repeated ids, ids missing on either side, records that are not completed, a
    document SHA-256 that differs from the request text, and records that disagree on task,
    prompt version, max_new_tokens, model, revision or adapter.

    Args:
        split: Test split of the release.
        records: Merged inference records.

    Returns:
        `task`, `prompt_version`, `max_new_tokens` and the `runtime` model id, revision and
        adapter path shared by all records.
    """
    counts = Counter(record["id"] for record in records)
    refuse([identifier for identifier, count in counts.items() if count > 1], "Repeated ids")
    refuse(sorted(set(split.requests) - set(counts)), "Test examples without a prediction")
    refuse(sorted(set(counts) - set(split.requests)), "Predictions of ids outside the test split")
    refuse(
        [record["id"] for record in records if record["status"] != "completed"],
        "Predictions that are not completed; resume the inference run",
    )
    refuse(
        [
            record["id"]
            for record in records
            if record["result"]["document_sha256"]
            != sha256(split.requests[record["id"]].encode()).hexdigest()
        ],
        "Predictions made for other source texts",
    )
    settings = {
        json.dumps(
            {
                "task": record["task"],
                "prompt_version": record["result"].get("prompt_version"),
                "max_new_tokens": record["result"].get("max_new_tokens"),
                "runtime": {
                    key: record["runtime"].get(key)
                    for key in ("model_id", "revision", "adapter_path")
                },
            },
            sort_keys=True,
        )
        for record in records
    }
    if len(settings) > 1:
        raise ValueError(f"Records disagree on model or generation settings: {sorted(settings)}")
    return json.loads(settings.pop())


def check_training_release(
    runtime: dict[str, Any], version: str, training_release: str | None = None
) -> dict[str, Any] | None:
    """Verify that a trained model was trained on the release whose test split is scored.

    A model with an adapter path, or a model id that is a local directory, is a trained
    artifact: its run directory must hold run.json with data.dataset_version equal to the
    release version. A Hub model id is the base model and needs no run.json. When run.json
    is unavailable, such as for an adapter downloaded from the Hub, training_release declares
    the training release instead; it must equal the release version and is recorded as
    declared.

    Args:
        runtime: Model id, revision and adapter path from the prediction records.
        version: Release version.
        training_release: Declared release of the training data, used only without run.json.

    Returns:
        The training run directory, status, dataset version and whether the version was
        declared rather than read from run.json, or None for the base model.
    """
    artifact = runtime["adapter_path"] or runtime["model_id"]
    if not runtime["adapter_path"] and not Path(artifact).is_dir():
        return None
    run_file = Path(artifact).parent / "run.json"
    is_declared = not run_file.exists()
    if is_declared and training_release is None:
        raise ValueError(
            f"{artifact} is a trained artifact without {run_file}; supply run.json or declare "
            "the training release"
        )
    run = {} if is_declared else load_json(run_file)
    dataset_version = (
        training_release if is_declared else run.get("data", {}).get("dataset_version")
    )
    if dataset_version != version:
        origin = "The declared training release" if is_declared else str(run_file)
        raise ValueError(
            f"{origin} records dataset_version {dataset_version!r}, release is {version!r}; "
            "the model may have been trained on this test split"
        )
    return {
        "run_dir": None if is_declared else str(run_file.parent),
        "status": run.get("status"),
        "dataset_version": dataset_version,
        "is_declared": is_declared,
    }


def reported_columns(metrics: list[str], config: EvaluationConfig) -> list[str]:
    """List the per example score columns that are averaged and reported.

    Args:
        metrics: Computed metric families.
        config: Evaluation settings with the ROUGE variants.

    Returns:
        F1 of each ROUGE variant, chrF++, BERTScore F1 and the two word counts.
    """
    columns = []
    if "rouge" in metrics:
        columns += [f"{variant}_f1" for variant in config.rouge.rouge_types]
    if "chrf" in metrics:
        columns.append("chrf_pp")
    if "bertscore" in metrics:
        columns.append("bertscore_f1")
    return [*columns, "prediction_words", "reference_words"]


def score_examples(
    split: EvaluationSplit,
    records: list[dict[str, Any]],
    metrics: list[str],
    config: EvaluationConfig,
    local_files_only: bool,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute the selected metrics for every test example on normalized texts.

    Args:
        split: Test split of the release.
        records: Checked inference records.
        metrics: Metric families to compute.
        config: Evaluation settings.
        local_files_only: Whether the encoder loads only cached files.

    Returns:
        One row per example with id, task, group id, scores and word counts; and details:
        the chrF++ signature and corpus scores per task and for all examples, and the
        encoder revision, device and dtype.
    """
    predicted = {record["id"]: record["result"]["text"] for record in records}
    references = [normalize_text(reference.summary) for reference in split.references]
    predictions = [normalize_text(predicted[reference.id]) for reference in split.references]
    tasks = [reference.task for reference in split.references]
    columns: dict[str, list[Any]] = {
        "id": [reference.id for reference in split.references],
        "task": tasks,
        "group_id": [reference.group_id for reference in split.references],
    }
    details: dict[str, Any] = {}
    if "rouge" in metrics:
        for name, values in transpose(score_rouge(references, predictions, config.rouge)).items():
            columns[name] = values
    if "chrf" in metrics:
        columns["chrf_pp"], corpus, details["chrf_signature"] = score_chrf(
            references, predictions, config.chrf
        )
        details["chrf_pp_corpus"] = {ALL_EXAMPLES: corpus} | {
            task: score_chrf(
                [text for text, owner in zip(references, tasks, strict=True) if owner == task],
                [text for text, owner in zip(predictions, tasks, strict=True) if owner == task],
                config.chrf,
            )[1]
            for task in sorted(set(tasks))
        }
    if "bertscore" in metrics:
        encoder = load_encoder(config.bertscore, local_files_only)
        for name, values in transpose(score_bertscore(encoder, references, predictions)).items():
            columns[name] = values
        details["encoder"] = {
            "model_id": config.bertscore.model_id,
            "revision": encoder.revision,
            "num_layers": encoder.num_layers,
            "device": str(encoder.model.device),
            "dtype": str(encoder.model.dtype),
        }
    columns["prediction_words"] = [len(text.split()) for text in predictions]
    columns["reference_words"] = [len(text.split()) for text in references]
    return pl.DataFrame(columns), details


def transpose(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Turn per example score mappings into columns.

    Args:
        rows: One mapping per example with the same keys.

    Returns:
        Column name mapped to the values in example order; empty without rows.
    """
    return {name: [row[name] for row in rows] for name in (rows[0] if rows else {})}


def aggregate_scores(
    scores: pl.DataFrame, columns: list[str], config: EvaluationConfig
) -> dict[str, Any]:
    """Average the reported columns per task and over all examples with bootstrap intervals.

    Args:
        scores: Per example scores.
        columns: Reported score columns.
        config: Evaluation settings with the bootstrap options.

    Returns:
        Each task and `all` mapped to `n`, `groups` and, per column, `mean`, `ci_low` and
        `ci_high`.
    """
    selections = {task: pl.col("task") == task for task in sorted(set(scores["task"]))}
    summary: dict[str, Any] = {}
    for name, condition in {**selections, ALL_EXAMPLES: pl.lit(True)}.items():
        selected = scores.filter(condition)
        groups = selected["group_id"].to_list()
        entry: dict[str, Any] = {"n": selected.height, "groups": len(set(groups))}
        for column in columns:
            result = bootstrap_mean(selected[column].to_list(), groups, config.bootstrap)
            entry[column] = {key: result[key] for key in ("mean", "ci_low", "ci_high")}
        summary[name] = entry
    return summary


def library_versions() -> dict[str, str | None]:
    """Collect the versions of the metric and encoder libraries without importing them.

    Returns:
        Distribution names mapped to versions, or None when not installed.
    """
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_directory(output_dir: Path, files: dict[str, Any], should_overwrite: bool) -> None:
    """Write files into a temporary sibling directory and move it into place.

    Args:
        output_dir: Destination directory.
        files: File name mapped to a polars frame (written as JSONL), a list of Markdown lines,
            or JSON data.
        should_overwrite: Whether an existing destination is replaced.
    """
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, content in files.items():
        if isinstance(content, pl.DataFrame):
            content.write_ndjson(staging / name)
        elif name.endswith(".md"):
            (staging / name).write_text("\n".join(content) + "\n", encoding="utf-8")
        else:
            save_json(staging / name, content)
    if output_dir.exists() and should_overwrite:
        shutil.rmtree(output_dir)
    staging.rename(output_dir)


def run_evaluation(
    release_dir: Path,
    predictions_dir: Path,
    config: EvaluationConfig,
    metrics: list[str],
    output_dir: Path | None = None,
    local_files_only: bool = False,
    should_check_only: bool = False,
    should_overwrite: bool = False,
    config_path: Path | None = None,
    training_release: str | None = None,
) -> dict[str, Any]:
    """Score the predictions of one model on the test split of a release.

    Checks the predictions against the test files and a trained model against the release
    version, computes the metrics per example on normalized texts, aggregates them per task
    with clustered bootstrap intervals, and writes scores.jsonl, metrics.json and
    evaluation.json, none of which holds text. With should_check_only it stops after the
    checks and confirms that the encoder is cached, without loading weights.

    Args:
        release_dir: Dataset release directory.
        predictions_dir: Inference run directory holding summaries.jsonl.
        config: Evaluation settings.
        metrics: Metric families to compute, a nonempty subset of METRICS.
        output_dir: Destination, predictions_dir/evaluation by default.
        local_files_only: Whether the encoder loads only cached files.
        should_check_only: Whether to stop after the checks.
        should_overwrite: Whether to replace an existing output directory.
        config_path: Configuration file recorded in evaluation.json.
        training_release: Declared training release of a trained model without run.json.

    Returns:
        The evaluation record, or the check report with should_check_only.
    """
    unknown = sorted(set(metrics) - set(METRICS))
    if unknown or not metrics:
        raise ValueError(f"Metrics must be a nonempty subset of {METRICS}, got unknown {unknown}")
    metrics = [metric for metric in METRICS if metric in metrics]
    output_dir = output_dir or predictions_dir / "evaluation"
    if output_dir.exists() and not should_overwrite:
        raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace it")
    started = time.perf_counter()
    split = load_test_split(release_dir)
    records = read_predictions(predictions_dir)
    model = check_predictions(split, records)
    training = check_training_release(model["runtime"], split.version, training_release)
    if should_check_only:
        return {
            "release": split.version,
            "test_hash": split.test_hash,
            "examples": len(split.references),
            "model": model,
            "training": training,
            "metrics": metrics,
            "encoder_revision": (
                check_encoder_cached(config.bertscore) if "bertscore" in metrics else None
            ),
        }
    scores, details = score_examples(split, records, metrics, config, local_files_only)
    columns = reported_columns(metrics, config)
    summary = aggregate_scores(scores, columns, config)
    for name, value in details.pop("chrf_pp_corpus", {}).items():
        summary[name]["chrf_pp_corpus"] = value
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
        "reported": columns,
        "configuration": {
            "path": str(config_path) if config_path else None,
            "values": config.model_dump(),
            "hash": configuration_hash(config),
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
        {SCORES_FILE: scores, METRICS_FILE: {"tasks": summary}, EVALUATION_FILE: record},
        should_overwrite,
    )
    logger.info("Scored %d test examples into %s", scores.height, output_dir)
    return record


def format_value(column: str, value: float) -> str:
    """Format a score with the precision of its scale.

    Args:
        column: Score column.
        value: Score.

    Returns:
        Two decimals for chrF++ and word counts (0 to 100 and larger scales), three otherwise.
    """
    return (
        f"{value:.2f}" if column.startswith("chrf") or column.endswith("words") else f"{value:.3f}"
    )


def compare_evaluations(
    baseline_dir: Path, candidate_dirs: list[Path], output_dir: Path
) -> dict[str, Any]:
    """Compare trained models with the baseline on the same test split by paired clustered
    bootstrap differences, and write comparison.json and comparison.md.

    Refuses candidates whose evaluation differs from the baseline in test hash, metric
    configuration hash, task, prompt version, max_new_tokens or metrics, and an existing
    output directory. Models are labelled by their prediction run directory.

    Args:
        baseline_dir: Evaluation directory of the baseline, the base model.
        candidate_dirs: Evaluation directories of the trained models.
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
    records = [load_json(directory / EVALUATION_FILE) for directory in directories]
    summaries = [load_json(directory / METRICS_FILE)["tasks"] for directory in directories]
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
    config = EvaluationConfig.model_validate(baseline["configuration"]["values"])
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
            differences[label][name] = {
                column: bootstrap_difference(
                    selected[column].to_list(),
                    selected[f"{column}_candidate"].to_list(),
                    selected["group_id"].to_list(),
                    config.bootstrap,
                )
                for column in columns
            }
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
            "bootstrap": config.bootstrap.model_dump(),
            "metrics": baseline["metrics"],
            "chrf_signature": baseline.get("chrf_signature"),
            "encoder": baseline.get("encoder"),
            "code": {label: record["code"] for label, record in zip(labels, records, strict=True)},
        },
        "means": dict(zip(labels, summaries, strict=True)),
        "differences": differences,
    }
    write_directory(
        output_dir,
        {
            COMPARISON_FILE: comparison,
            COMPARISON_REPORT: render_comparison(comparison, labels, columns),
        },
        should_overwrite=False,
    )
    return comparison


def render_comparison(
    comparison: dict[str, Any], labels: list[str], columns: list[str]
) -> list[str]:
    """Render the comparison as Markdown: protocol, means per task and paired differences.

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
        f"# Comparison on the test split of release {protocol['release']['version']}",
        "",
        f"- Test hash: `{protocol['release']['test_hash']}`",
        f"- Baseline: `{labels[0]}`; candidates: {', '.join(f'`{label}`' for label in labels[1:])}",
        f"- Task: `{baseline_model['task']}`, prompt version `{baseline_model['prompt_version']}`, "
        f"max_new_tokens {baseline_model['max_new_tokens']}",
        f"- Metric configuration hash: `{protocol['configuration_hash']}`",
        f"- chrF++ signature: `{protocol['chrf_signature']}`",
        f"- Encoder: `{json.dumps(protocol['encoder'])}`",
        f"- Bootstrap: `{json.dumps(protocol['bootstrap'])}`, groups are pair ids",
        f"- {len(columns) - 2} metrics over several tasks are compared; a single interval that "
        "excludes 0 is not evidence on its own",
    ]
    for task in comparison["means"][labels[0]]:
        means = [
            [label, summary[task]["n"]]
            + [
                f"{format_value(column, summary[task][column]['mean'])} "
                f"[{format_value(column, summary[task][column]['ci_low'])}, "
                f"{format_value(column, summary[task][column]['ci_high'])}]"
                for column in columns
            ]
            for label, summary in comparison["means"].items()
        ]
        differences = [
            [label]
            + [
                f"{format_value(column, entry[column]['difference'])} "
                f"[{format_value(column, entry[column]['ci_low'])}, "
                f"{format_value(column, entry[column]['ci_high'])}]"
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
