import json
import logging
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import plotly
import polars as pl
from decouple import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("slides.demo")

SLIDES_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = SLIDES_DIR / "demo"
RELEASE_RESULTS = Path(
    config(
        "UKRSCISUMM_SLIDES_RELEASE_RESULTS",
        default=".artifacts/final-results/chapter-summary-v1",
    )
)
ANALYTICS = Path(config("UKRSCISUMM_SLIDES_DATA_ROOT", default=".artifacts/slides-data/v2")) / (
    "gold/analytics/examples.parquet"
)
SITE_DIR = Path(config("UKRSCISUMM_DEMO_SITE", default=".artifacts/demo-site"))
STATIC_FILES = ("index.html", "app.js", "style.css")
TOKEN = re.compile(r"\w+")
MIN_COPIED_WORDS = 8
OUTPUT_TOKEN_LIMIT = 8192
FEATURED_COUNT = 20
MAX_FEATURED_PER_FIELD = 4
MODELS = ("baseline", "lora")
METRICS = {
    "evaluation": ("rouge1_f1", "rouge2_f1", "rougeL_f1", "chrf_pp", "bertscore_f1"),
    "faithfulness": (
        "entailment_supported_share",
        "entailment_contradicted_share",
        "numbers_precision",
    ),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read every record of a JSON Lines file.

    Args:
        path: File to read.

    Returns:
        The records in file order.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def copied_spans(source: str, summary: str) -> list[list[int]]:
    """Find the passages of a summary copied verbatim from its source with the greedy extractive
    fragments of Grusky et al., keeping fragments of at least MIN_COPIED_WORDS words.

    Args:
        source: Source chapter.
        summary: Summary of the chapter.

    Returns:
        One [summary start, summary end, source start, source end] character range per fragment.
    """
    source_tokens = list(TOKEN.finditer(source))
    summary_tokens = list(TOKEN.finditer(summary))
    source_words = [token.group().lower() for token in source_tokens]
    summary_words = [token.group().lower() for token in summary_tokens]
    positions: dict[str, list[int]] = defaultdict(list)
    for index, word in enumerate(source_words):
        positions[word].append(index)
    spans = []
    i = 0
    while i < len(summary_words):
        longest, origin = 0, 0
        for j in positions.get(summary_words[i], []):
            length = 0
            while (
                i + length < len(summary_words)
                and j + length < len(source_words)
                and summary_words[i + length] == source_words[j + length]
            ):
                length += 1
            if length > longest:
                longest, origin = length, j
        if longest >= MIN_COPIED_WORDS:
            spans.append(
                [
                    summary_tokens[i].start(),
                    summary_tokens[i + longest - 1].end(),
                    source_tokens[origin].start(),
                    source_tokens[origin + longest - 1].end(),
                ]
            )
        i += max(longest, 1)
    return spans


def read_example_metrics() -> pl.DataFrame:
    """Join the metadata and the per-example scores of both models for every test chapter.

    Returns:
        One row per test example with field, defense year, chapter, group, reference words and,
        per model, words, whether the output reached the token limit and every metric, suffixed
        with the model name.
    """
    examples = pl.read_ndjson(RELEASE_RESULTS / "test" / "references.jsonl").select(
        "id", "group_id"
    )
    metadata = pl.read_parquet(ANALYTICS).select(
        id="example_id", field="field", year="defense_year", chapter="chapter"
    )
    examples = examples.join(metadata, on="id", how="left")
    for model in MODELS:
        directory = RELEASE_RESULTS / model
        runs = [
            pl.read_ndjson(directory / kind / "scores.jsonl").select("id", *columns)
            for kind, columns in METRICS.items()
        ]
        words = pl.read_ndjson(directory / "evaluation" / "scores.jsonl").select(
            "id", "prediction_words", "reference_words"
        )
        capped = pl.read_ndjson(directory / "summaries.jsonl").select(
            "id",
            is_capped=pl.col("result").struct.field("output_tokens") >= OUTPUT_TOKEN_LIMIT,
        )
        joined = words.join(runs[0], on="id").join(runs[1], on="id").join(capped, on="id")
        if model == MODELS[0]:
            examples = examples.join(joined.select("id", "reference_words"), on="id")
        examples = examples.join(
            joined.drop("reference_words").rename(
                lambda column: column if column == "id" else f"{column}_{model}"
            ),
            on="id",
        )
    return examples


def select_featured(examples: pl.DataFrame) -> list[str]:
    """Pick showcase examples that fit on a screen: an uncapped LoRA summary of 0.6 to 1.6 times
    a 150 to 700 word reference with at most 20% contradicted sentences, a clear ROUGE-1 gain over
    a non-empty baseline, ranked by LoRA quality, one per dissertation and a few per field.

    Args:
        examples: Rows from read_example_metrics.

    Returns:
        Featured example ids, best first.
    """
    ranked = (
        examples.filter(
            ~pl.col("is_capped_lora"),
            ~pl.col("is_capped_baseline"),
            pl.col("reference_words").is_between(150, 700),
            (pl.col("prediction_words_lora") / pl.col("reference_words")).is_between(0.6, 1.6),
            pl.col("entailment_contradicted_share_lora") <= 0.2,
            pl.col("rouge1_f1_lora") - pl.col("rouge1_f1_baseline") >= 0.1,
            pl.col("prediction_words_baseline") >= 15,
        )
        .with_columns(
            score=0.35 * pl.col("rouge1_f1_lora")
            + 0.15 * pl.col("chrf_pp_lora") / 100
            + 0.3 * pl.col("entailment_supported_share_lora")
            - 0.4 * pl.col("entailment_contradicted_share_lora")
            + 0.2 * (pl.col("rouge1_f1_lora") - pl.col("rouge1_f1_baseline"))
        )
        .sort("score", descending=True)
    )
    featured: list[str] = []
    groups: set[str] = set()
    fields: dict[str, int] = defaultdict(int)
    for row in ranked.iter_rows(named=True):
        field = row["field"] or "unknown"
        if row["group_id"] in groups or fields[field] >= MAX_FEATURED_PER_FIELD:
            continue
        featured.append(row["id"])
        groups.add(row["group_id"])
        fields[field] += 1
        if len(featured) == FEATURED_COUNT:
            break
    return featured


def write_texts(directory: Path) -> None:
    """Write one JSON file per test example with the source chapter, the reference, both
    summaries and the passages each of them copied from the source.

    Args:
        directory: Destination folder.
    """
    sources = {
        record["id"]: record["text"]
        for record in read_jsonl(RELEASE_RESULTS / "test" / "requests.jsonl")
    }
    texts = {
        "reference": {
            record["id"]: record["summary"]
            for record in read_jsonl(RELEASE_RESULTS / "test" / "references.jsonl")
        }
    }
    for model in MODELS:
        texts[model] = {
            record["id"]: record["result"]["text"]
            for record in read_jsonl(RELEASE_RESULTS / model / "summaries.jsonl")
        }
    directory.mkdir(parents=True, exist_ok=True)
    for count, (example_id, source) in enumerate(sources.items(), start=1):
        example = {
            "source": source,
            **{name: by_id[example_id] for name, by_id in texts.items()},
            "copied": {
                name: copied_spans(source, by_id[example_id]) for name, by_id in texts.items()
            },
        }
        (directory / f"{example_id}.json").write_text(json.dumps(example, ensure_ascii=False))
        if count % 100 == 0:
            logger.info("texts: %d of %d", count, len(sources))


def main() -> None:
    """Build the static demo site into UKRSCISUMM_DEMO_SITE from the slide figures, the release
    results and the gold analytics; slides/figures.py must have run first."""
    data_dir = SITE_DIR / "data"
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    (data_dir / "figures").mkdir(parents=True)
    for name in STATIC_FILES:
        shutil.copy(DEMO_DIR / name, SITE_DIR / name)
    shutil.copy(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", SITE_DIR)
    for figure in (SLIDES_DIR / "figures").glob("*.json"):
        if figure.name != "numbers.json":
            shutil.copy(figure, data_dir / "figures" / figure.name)
    for diagram in (SLIDES_DIR / "diagrams").glob("*.svg"):
        shutil.copy(diagram, data_dir / diagram.name)
    shutil.copy(SLIDES_DIR / "figures" / "numbers.json", data_dir / "numbers.json")
    examples = read_example_metrics()
    featured = select_featured(examples)
    rank = {example_id: index for index, example_id in enumerate(featured, start=1)}
    index = [
        row | {"featured": rank.get(row["id"])} for row in examples.sort("id").iter_rows(named=True)
    ]
    (data_dir / "examples.json").write_text(json.dumps(index, ensure_ascii=False))
    logger.info("examples: %d, featured: %d", len(index), len(featured))
    write_texts(data_dir / "texts")
    logger.info("site: %s", SITE_DIR.resolve())


if __name__ == "__main__":
    main()
