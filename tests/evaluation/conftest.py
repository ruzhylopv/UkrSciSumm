import importlib.util
import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.release import (
    MANIFEST_FILE,
    REFERENCES_FILE,
    REQUESTS_FILE,
    compute_test_hash,
    file_sha256,
)

REQUIRED_MODULES = ("numpy", "pymorphy3", "rouge_score", "sacrebleu", "tokenizers", "torch")
collect_ignore_glob = (
    [] if all(importlib.util.find_spec(name) for name in REQUIRED_MODULES) else ["test_*.py"]
)

CORPUS = (
    "Розроблено нову методику оцінювання ґрунтів .",
    "Розробили нові методики оцінювання ґрунту .",
    "Метод дає точність 94,2 відсотка !",
    "Результати підтверджено експериментами ?",
    "Кіт спить на теплій печі .",
)
EXAMPLES = (
    {
        "id": "e-1",
        "task": "chapter_summary",
        "group_id": "p-1",
        "source": "Розділ про ґрунти та методи їх оцінювання.",
        "summary": "Розроблено нову методику оцінювання ґрунтів.",
    },
    {
        "id": "e-2",
        "task": "chapter_summary",
        "group_id": "p-2",
        "source": "Розділ про точність методу на зразках.",
        "summary": "Метод дає точність 94,2 відсотка!",
    },
    {
        "id": "e-3",
        "task": "conclusions",
        "group_id": "p-2",
        "source": "Висновки про експериментальну перевірку.",
        "summary": "Результати підтверджено експериментами.",
    },
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


@pytest.fixture
def write_release() -> Callable[..., Path]:
    """Return a writer of a release test split with a manifest, as build_dataset_release
    writes it."""

    def write(directory: Path, version: str = "v-test", examples: tuple = EXAMPLES) -> Path:
        write_jsonl(
            directory / REQUESTS_FILE,
            [{"id": example["id"], "text": example["source"]} for example in examples],
        )
        write_jsonl(
            directory / REFERENCES_FILE,
            [
                {key: example[key] for key in ("id", "task", "group_id", "summary")}
                for example in examples
            ],
        )
        files = {name: file_sha256(directory / name) for name in (REQUESTS_FILE, REFERENCES_FILE)}
        manifest = {
            "version": version,
            "files": files,
            "test_hash": compute_test_hash(files[REQUESTS_FILE], files[REFERENCES_FILE]),
        }
        (directory / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
        return directory

    return write


@pytest.fixture
def write_predictions() -> Callable[..., Path]:
    """Return a writer of a merged inference run whose predictions are given per id."""

    def write(
        directory: Path,
        texts: dict[str, str],
        examples: tuple = EXAMPLES,
        runtime: dict[str, Any] | None = None,
        changes: dict[str, dict[str, Any]] | None = None,
    ) -> Path:
        rows = []
        for example in examples:
            record = {
                "id": example["id"],
                "task": "section-summary",
                "status": "completed",
                "result": {
                    "text": texts[example["id"]],
                    "prompt_version": "example-uk-section-summary-v1",
                    "max_new_tokens": 512,
                    "document_sha256": sha256(example["source"].encode()).hexdigest(),
                },
                "error": None,
                "runtime": runtime
                or {
                    "model_id": "lapa-llm/lapa-v0.1.3-instruct",
                    "device": "cpu",
                    "dtype": "float32",
                    "revision": "base-commit",
                    "adapter_path": None,
                },
            }
            for key, value in (changes or {}).get(example["id"], {}).items():
                if key in record["result"]:
                    record["result"][key] = value
                else:
                    record[key] = value
            rows.append(record)
        write_jsonl(directory / "summaries.jsonl", rows)
        return directory

    return write


def build_tokenizer(model_max_length: int = 16) -> Any:
    """Train a tiny word-level tokenizer with XLM-R style special tokens offline."""
    tokenizers = importlib.import_module("tokenizers")
    transformers = importlib.import_module("transformers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    trainer = tokenizers.trainers.WordLevelTrainer(
        special_tokens=["<s>", "<pad>", "</s>", "<unk>"], show_progress=False
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        cls_token="<s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=model_max_length,
    )


def build_model(tokenizer: Any) -> Any:
    """Build a three layer XLM-RoBERTa with seeded random weights."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.manual_seed(2026)
    config = transformers.XLMRobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=40,
        pad_token_id=tokenizer.pad_token_id,
    )
    return transformers.XLMRobertaModel(config).eval()


@pytest.fixture
def tiny_encoder() -> Any:
    """Return a loaded tiny encoder on CPU with 14 content tokens per window."""
    semantic = importlib.import_module("ukrscisumm.evaluation.semantic")
    tokenizer = build_tokenizer()
    return semantic.LoadedEncoder(tokenizer, build_model(tokenizer), 2, 4, "tiny")


@pytest.fixture
def save_tiny_encoder(tmp_path: Path) -> Path:
    """Save the tiny encoder and tokenizer to a directory for loading tests."""
    tokenizer = build_tokenizer()
    directory = tmp_path / "encoder"
    build_model(tokenizer).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


@pytest.fixture
def examples() -> tuple[dict[str, str], ...]:
    """Return the synthetic test examples of write_release."""
    return EXAMPLES


@pytest.fixture
def reference_texts() -> dict[str, str]:
    """Return the reference summary of each synthetic example, a perfect prediction."""
    return {example["id"]: example["summary"] for example in EXAMPLES}
