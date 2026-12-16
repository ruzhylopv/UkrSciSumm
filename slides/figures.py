import json
import logging
import sys
from pathlib import Path
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from decouple import config

from ukrscisumm.export import extractive_fragments
from ukrscisumm.funnel import build_funnel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
for noisy_logger in ("kaleido", "choreographer"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger("slides.figures")

DATA_ROOT = Path(config("UKRSCISUMM_SLIDES_DATA_ROOT", default=".artifacts/slides-data/v2"))
RELEASE_RESULTS = Path(
    config(
        "UKRSCISUMM_SLIDES_RELEASE_RESULTS",
        default=".artifacts/final-results/chapter-summary-v1",
    )
)
TRAINER_STATE = Path(
    config(
        "UKRSCISUMM_SLIDES_TRAINER_STATE",
        default=".artifacts/slides-data/lora/checkpoint-448/trainer_state.json",
    )
)
OUTPUT_DIR = Path(__file__).parent / "figures"
STEPS_PER_EPOCH = 4089 / 8
WIDTH = 1500
HEIGHT = 720
PALETTE = px.colors.qualitative.Plotly
MODEL_COLORS = {"Baseline Lapa": PALETTE[0], "Lapa + LoRA": PALETTE[1], "Reference": PALETTE[2]}
MODELS = {"baseline": "Baseline Lapa", "lora": "Lapa + LoRA"}
TASK_LABELS = {
    "annotation": "Annotation ← dissertation",
    "chapter_summary": "Chapter summary ← chapter",
    "conclusions": "Conclusions ← conclusions",
}
SPLITS = ["train", "validation", "test"]
OUTPUT_TOKEN_LIMIT = 8192
LENGTH_BINS = [150, 400, 800, 1500, 3000]
LENGTH_LABELS = ["≤150", "151–400", "401–800", "801–1500", "1501–3000", ">3000"]
MIN_COPIED_WORDS = 8
SUMMARY_ORDER = ["Reference", *MODELS.values()]


def save_figure(figure: go.Figure, name: str) -> None:
    """Apply the shared slide layout and write the figure as SVG and PNG for the slides and as
    Plotly JSON for the interactive demo.

    Args:
        figure: Figure to write.
        name: File name without extension.
    """
    figure.update_layout(template="plotly_white", font_size=18, title_font_size=24)
    figure.write_image(OUTPUT_DIR / f"{name}.svg", width=WIDTH, height=HEIGHT)
    figure.write_image(OUTPUT_DIR / f"{name}.png", width=WIDTH, height=HEIGHT, scale=2)
    figure.write_json(OUTPUT_DIR / f"{name}.json")
    logger.info("wrote %s", OUTPUT_DIR / name)


def read_jsonl(path: Path) -> pl.DataFrame:
    """Read a JSON Lines file into a table.

    Args:
        path: File to read.

    Returns:
        One row per line.
    """
    return pl.read_ndjson(path, infer_schema_length=None)


def draw_funnel(funnel: dict[str, Any], numbers: dict[str, Any]) -> None:
    """Draw the data preparation funnel from harvested items to release examples.

    Args:
        funnel: Report from build_funnel.
        numbers: Collected slide numbers, updated in place with the stage counts.
    """
    totals = funnel["totals"]
    aligned = pl.read_parquet(DATA_ROOT / "silver" / "alignments" / "pairs.parquet")
    benchmark = json.loads((DATA_ROOT / "gold" / "benchmark" / "manifest.json").read_text())
    release = json.loads((RELEASE_RESULTS / "manifest.json").read_text())
    release_examples = sum(split["chapter_summary"]["kept"] for split in release["counts"].values())
    stages = [
        ("Bronze: repository items harvested", totals["harvested_items"], "items"),
        ("Bronze: prefilter candidates", totals["candidates"], "items"),
        ("Bronze: items fetched", totals["bronze_items"], "items"),
        (
            "Silver: dissertations and autoreferats",
            totals["dissertation"] + totals["autoreferat"],
            "PDFs",
        ),
        ("Silver: passed text and identity checks", totals["ok"], "PDFs"),
        ("Silver: accepted pairs", funnel["pairs"]["pairs"]["accepted"], "pairs"),
        ("Silver: aligned pairs", aligned["autoreferat"].is_not_null().sum(), "pairs"),
        ("Gold: benchmark examples", benchmark["examples"], "examples"),
        ("Release: chapter summary examples", release_examples, "examples"),
    ]
    stage_counts = pl.DataFrame(
        stages, schema=["stage", "count", "unit"], orient="row"
    ).with_columns(label=pl.col("count").map_elements(lambda count: f"{count:,}", pl.String))
    numbers["funnel"] = {stage: count for stage, count, _ in stages}
    figure = px.bar(
        stage_counts,
        x="count",
        y="stage",
        color="unit",
        orientation="h",
        log_x=True,
        text="label",
        title="Data preparation funnel: from repository items to training examples",
        labels={"count": "Count (log scale)", "stage": "Pipeline stage", "unit": "Unit"},
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_xaxes(range=[3, 6.3], dtick=1)
    figure.update_yaxes(
        categoryorder="array", categoryarray=[stage for stage, _, _ in stages][::-1]
    )
    save_figure(figure, "funnel")


def draw_quarantine(numbers: dict[str, Any]) -> None:
    """Draw why dissertations and autoreferats were quarantined in silver, split by role.

    Args:
        numbers: Collected slide numbers, updated in place with the quarantine counts.
    """
    reason_labels = {
        "not_an_autoreferat": "Not really an autoreferat",
        "needs_ocr": "Scanned PDF (needs OCR)",
        "low_cyrillic": "Too little Cyrillic text",
        "not_ukrainian": "Not in Ukrainian",
        "not_a_dissertation": "Not really a dissertation",
        "unreadable_pdf": "Unreadable PDF",
    }
    catalog = pl.read_parquet(DATA_ROOT / "silver" / "_catalog.parquet")
    quarantined = (
        catalog.filter(pl.col("doc_id").is_not_null() & pl.col("is_owner"))
        .unique("doc_id")
        .filter(pl.col("status") == "quarantined")
        .group_by("quarantine_reason", "role")
        .len("documents")
        .with_columns(reason=pl.col("quarantine_reason").replace_strict(reason_labels))
    )
    total = quarantined["documents"].sum()
    numbers["quarantined"] = total
    order = (
        quarantined.group_by("reason").agg(pl.col("documents").sum()).sort("documents")["reason"]
    )
    figure = px.bar(
        quarantined,
        x="documents",
        y="reason",
        color="role",
        orientation="h",
        text="documents",
        title=f"Why documents were quarantined in silver ({total:,} documents)",
        labels={"documents": "Documents", "reason": "Reason", "role": "Document role"},
        category_orders={"reason": order.to_list()[::-1], "role": ["dissertation", "autoreferat"]},
    )
    save_figure(figure, "quarantine")


def draw_benchmark(numbers: dict[str, Any]) -> None:
    """Draw the benchmark examples per task and split, and the compression ratio per task.

    Args:
        numbers: Collected slide numbers, updated in place with the task counts and ratios.
    """
    examples = pl.read_parquet(DATA_ROOT / "gold" / "analytics" / "examples.parquet").with_columns(
        task_label=pl.col("task").replace_strict(TASK_LABELS),
        compression=pl.col("source_words") / pl.col("target_words"),
    )
    counts = examples.group_by("task_label", "split").len("examples")
    numbers["benchmark_examples"] = {
        f"{task} {split}": count for task, split, count in counts.sort("task_label").iter_rows()
    }
    figure = px.bar(
        counts,
        x="examples",
        y="task_label",
        color="split",
        orientation="h",
        title=f"Benchmark examples per task and split ({examples.height:,} examples)",
        labels={"examples": "Examples", "task_label": "Task (target ← source)", "split": "Split"},
        category_orders={"split": SPLITS, "task_label": list(TASK_LABELS.values())},
    )
    save_figure(figure, "benchmark_tasks")
    numbers["median_compression"] = dict(
        examples.group_by("task").agg(pl.col("compression").median()).sort("task").iter_rows()
    )
    figure = px.box(
        examples,
        x="task_label",
        y="compression",
        color="task_label",
        log_y=True,
        points=False,
        title="Compression ratio by task (source words / target words)",
        labels={"task_label": "Task (target ← source)", "compression": "Compression ratio"},
        category_orders={"task_label": list(TASK_LABELS.values())},
    )
    figure.add_hline(
        y=1,
        line_dash="dot",
        annotation_text="Target as long as source",
        annotation_position="bottom left",
    )
    figure.update_layout(showlegend=False)
    save_figure(figure, "compression")


def read_metric_table(kind: str, metrics: dict[str, str]) -> pl.DataFrame:
    """Read the aggregated metrics with their bootstrap intervals for both models.

    Args:
        kind: Result folder, evaluation or faithfulness.
        metrics: Metric keys mapped to their display labels.

    Returns:
        One row per model and metric with mean, ci_low and ci_high.
    """
    rows = []
    for model, label in MODELS.items():
        report = json.loads((RELEASE_RESULTS / model / kind / "metrics.json").read_text())
        task = report["tasks"]["chapter_summary"]
        rows += [
            {"model": label, "metric": name}
            | {stat: task[key][stat] for stat in ("mean", "ci_low", "ci_high")}
            for key, name in metrics.items()
        ]
    return pl.DataFrame(rows).with_columns(
        error_plus=pl.col("ci_high") - pl.col("mean"),
        error_minus=pl.col("mean") - pl.col("ci_low"),
    )


def draw_metric_bars(table: pl.DataFrame, title: str, name: str) -> None:
    """Draw one panel per metric with both models and their 95% bootstrap intervals.

    Args:
        table: Rows from read_metric_table.
        title: Figure title.
        name: File name without extension.
    """
    table = table.with_columns(
        label=pl.col("mean").map_elements(
            lambda mean: f"{mean:.3f}" if mean < 1 else f"{mean:.1f}", pl.String
        )
    )
    figure = px.bar(
        table,
        x="model",
        y="mean",
        color="model",
        facet_col="metric",
        facet_col_spacing=0.05,
        error_y="error_plus",
        error_y_minus="error_minus",
        text="label",
        title=title,
        labels={"model": "", "mean": "Mean over test examples", "metric": ""},
        color_discrete_map=MODEL_COLORS,
        category_orders={"model": list(MODELS.values())},
    )
    figure.update_yaxes(matches=None, showticklabels=True, rangemode="tozero")
    figure.update_xaxes(showticklabels=False)
    figure.update_traces(textposition="inside", insidetextanchor="middle")
    figure.for_each_annotation(
        lambda annotation: annotation.update(text=annotation.text.split("=")[-1])
    )
    figure.update_layout(legend_title_text="Model")
    save_figure(figure, name)


def draw_results(numbers: dict[str, Any]) -> None:
    """Draw the relevance and faithfulness results of the baseline and LoRA on the test split.

    Args:
        numbers: Collected slide numbers, updated in place with the metric means and intervals.
    """
    relevance = read_metric_table(
        "evaluation",
        {
            "rouge1_f1": "ROUGE-1 F1",
            "rouge2_f1": "ROUGE-2 F1",
            "rougeL_f1": "ROUGE-L F1",
            "chrf_pp": "chrF++",
            "bertscore_f1": "BERTScore F1",
        },
    )
    faithfulness = read_metric_table(
        "faithfulness",
        {
            "entailment_supported_share": "Supported sentences (higher is better)",
            "entailment_contradicted_share": "Contradicted sentences (lower is better)",
            "numbers_precision": "Numbers found in source (higher is better)",
        },
    )
    for kind, table in (("relevance", relevance), ("faithfulness", faithfulness)):
        numbers[kind] = {
            f"{model} {metric}": [mean, low, high]
            for model, metric, mean, low, high in table.select(
                "model", "metric", "mean", "ci_low", "ci_high"
            ).iter_rows()
        }
    draw_metric_bars(
        relevance,
        "Overlap with the reference summary (507 test chapters, 95% bootstrap CI)",
        "results_relevance",
    )
    draw_metric_bars(
        faithfulness,
        "Faithfulness to the source chapter (507 test chapters, 95% bootstrap CI)",
        "results_faithfulness",
    )


def read_example_scores() -> pl.DataFrame:
    """Join the per-example evaluation, faithfulness and output token counts of both models.

    Returns:
        One row per model and test example with words, ROUGE-1, faithfulness shares and whether
        the output reached the token limit.
    """
    tables = []
    for model, label in MODELS.items():
        directory = RELEASE_RESULTS / model
        evaluation = read_jsonl(directory / "evaluation" / "scores.jsonl").select(
            "id", "rouge1_f1", "prediction_words", "reference_words"
        )
        faithfulness = read_jsonl(directory / "faithfulness" / "scores.jsonl").select(
            "id", "entailment_supported_share", "entailment_contradicted_share"
        )
        summaries = read_jsonl(directory / "summaries.jsonl").select(
            "id",
            is_capped=pl.col("result").struct.field("output_tokens") >= OUTPUT_TOKEN_LIMIT,
        )
        tables.append(
            evaluation.join(faithfulness, on="id")
            .join(summaries, on="id")
            .with_columns(model=pl.lit(label))
        )
    return pl.concat(tables)


def draw_median_bars(
    values: pl.DataFrame,
    column: str,
    label: str,
    title: str,
    axis_title: str,
    name: str,
    value_range: list[float] | None = None,
) -> pl.DataFrame:
    """Draw one horizontal bar per summary source at the median of a column, labelled with the
    rounded median.

    Args:
        values: One row per summary with `model` and the measured column.
        column: Column to summarize.
        label: Polars format string for the bar label, with one placeholder for the median.
        title: Figure title.
        axis_title: Value axis title.
        name: File name without extension.
        value_range: Fixed value axis range, automatic when omitted.

    Returns:
        One row per summary source with the median and both quartiles.
    """
    summary = (
        values.group_by("model")
        .agg(
            median=pl.col(column).median(),
            q1=pl.col(column).quantile(0.25),
            q3=pl.col(column).quantile(0.75),
        )
        .with_columns(label=pl.format(label, pl.col("median").round(0).cast(pl.Int64)))
    )
    figure = px.bar(
        summary,
        x="median",
        y="model",
        color="model",
        orientation="h",
        text="label",
        title=title,
        labels={"median": axis_title, "model": ""},
        color_discrete_map=MODEL_COLORS,
        category_orders={"model": SUMMARY_ORDER},
    )
    figure.update_traces(textposition="outside", textfont_size=26, cliponaxis=False)
    figure.update_layout(showlegend=False)
    figure.update_xaxes(range=value_range)
    save_figure(figure, name)
    return summary


def draw_lengths(scores: pl.DataFrame, numbers: dict[str, Any]) -> None:
    """Draw the summary length distributions of the reference and both models, and the share of
    supported sentences by summary length.

    Args:
        scores: Rows from read_example_scores.
        numbers: Collected slide numbers, updated in place with lengths and length bins.
    """
    references = scores.filter(pl.col("model") == MODELS["baseline"]).select(
        model=pl.lit("Reference"), words=pl.col("reference_words")
    )
    lengths = pl.concat([references, scores.select("model", words=pl.col("prediction_words"))])
    numbers["median_words"] = dict(
        lengths.group_by("model").agg(pl.col("words").median()).sort("model").iter_rows()
    )
    numbers["capped_outputs"] = dict(
        scores.group_by("model").agg(pl.col("is_capped").sum()).sort("model").iter_rows()
    )
    draw_median_bars(
        lengths.with_columns(pl.col("words").cast(pl.Float64)),
        "words",
        "{}",
        "Median summary length in words (507 test chapters)",
        "Words",
        "lengths",
    )
    binned = (
        scores.with_columns(
            length=pl.col("prediction_words").bin_intervals(
                LENGTH_BINS, labels=LENGTH_LABELS, right_closed=True
            )
        )
        .group_by("model", "length")
        .agg(
            examples=pl.len(),
            supported=pl.col("entailment_supported_share").mean(),
            contradicted=pl.col("entailment_contradicted_share").mean(),
            rouge1=pl.col("rouge1_f1").mean(),
        )
        .sort("model", "length")
        .with_columns(label=pl.format("n={}", pl.col("examples")))
    )
    numbers["by_length"] = binned.with_columns(pl.col("length").cast(pl.String)).to_dicts()
    figure = px.bar(
        binned,
        x="length",
        y="supported",
        color="model",
        barmode="group",
        text="label",
        title="Supported sentence share by summary length",
        labels={
            "length": "Summary length (words)",
            "supported": "Supported sentence share",
            "model": "Model",
        },
        color_discrete_map=MODEL_COLORS,
        category_orders={"model": list(MODELS.values()), "length": LENGTH_LABELS},
    )
    figure.update_traces(textposition="outside")
    figure.update_yaxes(range=[0, 1])
    save_figure(figure, "length_faithfulness")


def copied_share(source: str, summary: str) -> float:
    """Measure the share of summary tokens inside passages of at least MIN_COPIED_WORDS tokens
    copied verbatim from the source.

    Args:
        source: Source chapter.
        summary: Summary text.

    Returns:
        Share between 0 and 1, 0 for an empty summary.
    """
    fragments, summary_length = extractive_fragments(source, summary)
    copied = sum(length for length in fragments if length >= MIN_COPIED_WORDS)
    return copied / summary_length if summary_length else 0.0


def draw_copying(scores: pl.DataFrame, numbers: dict[str, Any]) -> None:
    """Draw how much of each summary is copied from its source chapter, and the faithfulness of
    the LoRA summaries by how much they copy.

    Args:
        scores: Rows from read_example_scores.
        numbers: Collected slide numbers, updated in place with copied shares and quartiles.
    """
    sources = dict(
        read_jsonl(RELEASE_RESULTS / "test" / "requests.jsonl").select("id", "text").iter_rows()
    )
    texts = {
        "Reference": read_jsonl(RELEASE_RESULTS / "test" / "references.jsonl").select(
            "id", text="summary"
        )
    }
    for model, label in MODELS.items():
        texts[label] = read_jsonl(RELEASE_RESULTS / model / "summaries.jsonl").select(
            "id", text=pl.col("result").struct.field("text")
        )
    copying = pl.DataFrame(
        [
            {"model": label, "id": example_id, "copied": copied_share(sources[example_id], text)}
            for label, table in texts.items()
            for example_id, text in table.iter_rows()
        ]
    )
    summary = draw_median_bars(
        copying.with_columns(pl.col("copied") * 100),
        "copied",
        "{}%",
        f"Words copied verbatim from the chapter in passages of {MIN_COPIED_WORDS}+ words",
        "Median share of summary words copied, %",
        "copying",
        [0, 100],
    )
    numbers["median_copied_share"] = {
        model: round(median / 100, 3)
        for model, median in summary.select("model", "median").iter_rows()
    }
    quartiles = (
        copying.filter(pl.col("model") == MODELS["lora"])
        .join(scores.filter(pl.col("model") == MODELS["lora"]), on=["id", "model"])
        .with_columns(quartile=(pl.col("copied").rank("ordinal") - 1) * 4 // pl.len() + 1)
        .group_by("quartile")
        .agg(
            examples=pl.len(),
            median_copied=pl.col("copied").median(),
            supported=pl.col("entailment_supported_share").mean(),
            contradicted=pl.col("entailment_contradicted_share").mean(),
        )
        .sort("quartile")
    )
    numbers["lora_by_copy_quartile"] = quartiles.to_dicts()
    shares = quartiles.unpivot(
        ["supported", "contradicted"], index=["quartile", "median_copied"], variable_name="label"
    ).with_columns(
        quartile_label=pl.format(
            "Q{} ({}% copied)",
            pl.col("quartile"),
            (pl.col("median_copied") * 100).round(0).cast(pl.Int64),
        ),
        label=pl.col("label").replace_strict(
            {"supported": "Supported sentences", "contradicted": "Contradicted sentences"}
        ),
        text=pl.col("value").round(2).cast(pl.String),
    )
    figure = px.bar(
        shares,
        x="quartile_label",
        y="value",
        color="label",
        barmode="group",
        text="text",
        title="LoRA summaries copied almost verbatim still get many contradicted labels",
        labels={
            "quartile_label": "Quartile of LoRA summaries by copied share (Q4 copies the most)",
            "value": "Share of summary sentences",
            "label": "Entailment label",
        },
        color_discrete_sequence=[PALETTE[2], PALETTE[1]],
    )
    figure.update_traces(textposition="outside")
    figure.update_yaxes(range=[0, 1])
    save_figure(figure, "copying_faithfulness")


def draw_training_loss(numbers: dict[str, Any]) -> None:
    """Draw the training and validation loss of the LoRA run from the Trainer state of its last
    saved checkpoint.

    Args:
        numbers: Collected slide numbers, updated in place with the first and last losses.
    """
    history = json.loads(TRAINER_STATE.read_text())["log_history"]
    losses = pl.DataFrame(
        [
            {"step": entry["step"], "split": split, "loss": entry[key]}
            for entry in history
            for key, split in (("loss", "Training"), ("eval_loss", "Validation"))
            if key in entry
        ]
    )
    numbers["training_loss"] = {
        split: {"first": rows["loss"][0], "last": rows["loss"][-1], "last_step": rows["step"][-1]}
        for (split,), rows in losses.sort("step").group_by("split", maintain_order=True)
    }
    figure = px.line(
        losses,
        x="step",
        y="loss",
        color="split",
        markers=True,
        title="LoRA training on chapter-summary-v1 (effective batch 8, 4 × GH200)",
        labels={"step": "Optimizer step", "loss": "Loss on summary tokens", "split": "Split"},
        color_discrete_sequence=[PALETTE[1], PALETTE[0]],
    )
    figure.update_traces(selector={"name": "Training"}, marker_size=3)
    figure.add_vline(x=STEPS_PER_EPOCH, line_dash="dot", annotation_text="End of epoch 1")
    save_figure(figure, "training_loss")


def main() -> None:
    """Write every slide figure and the numbers quoted on the slides to slides/figures/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    numbers: dict[str, Any] = {}
    draw_funnel(build_funnel(DATA_ROOT), numbers)
    draw_quarantine(numbers)
    draw_benchmark(numbers)
    draw_results(numbers)
    scores = read_example_scores()
    draw_lengths(scores, numbers)
    draw_copying(scores, numbers)
    if TRAINER_STATE.exists():
        draw_training_loss(numbers)
    else:
        logger.info("skipped the training loss: no %s", TRAINER_STATE)
    (OUTPUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False))
    logger.info("wrote %s", OUTPUT_DIR / "numbers.json")


if __name__ == "__main__":
    main()
