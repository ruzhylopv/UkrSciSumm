import hashlib
import json
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ukrscisumm.settings import REPOSITORY_ROOT

EVALUATION_CONFIG_PATH = REPOSITORY_ROOT / "config" / "evaluation.toml"
RUNTIME_FIELDS = {"bertscore": {"device", "batch_size"}}


class RougeSettings(BaseModel):
    """ROUGE variants computed on lemma sequences.

    Attributes:
        rouge_types: rouge-score names of the reported variants.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rouge_types: list[Literal["rouge1", "rouge2", "rougeL"]] = ["rouge1", "rouge2", "rougeL"]


class ChrfSettings(BaseModel):
    """chrF++ options passed to sacrebleu.

    Attributes:
        char_order: Longest character n-gram.
        word_order: Longest word n-gram; 2 makes chrF into chrF++.
        beta: Weight of recall relative to precision.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    char_order: int = Field(default=6, gt=0)
    word_order: int = Field(default=2, ge=0)
    beta: int = Field(default=2, gt=0)


class BertScoreSettings(BaseModel):
    """Encoder and layer of BERTScore, and how it runs.

    Attributes:
        model_id: Hub identifier or local path of the encoder checkpoint.
        revision: Checkpoint commit, or None for the cached default revision.
        num_layers: Hidden state index whose token embeddings are matched.
        device: Torch device of the encoder.
        batch_size: Windows encoded per forward pass.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = "FacebookAI/xlm-roberta-large"
    revision: str | None = None
    num_layers: int = Field(default=17, gt=0)
    device: str = "cuda"
    batch_size: int = Field(default=16, gt=0)


class BootstrapSettings(BaseModel):
    """Clustered percentile bootstrap options.

    Attributes:
        resamples: Number of group resamples.
        seed: Seed of the resampling generator.
        confidence: Coverage of the reported interval.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    resamples: int = Field(default=1000, gt=0)
    seed: int = 2026
    confidence: float = Field(default=0.95, gt=0, lt=1)


class EvaluationConfig(BaseModel):
    """Settings of every evaluation component, one table each in config/evaluation.toml.

    Attributes:
        rouge: Lemmatized ROUGE settings.
        chrf: chrF++ settings.
        bertscore: BERTScore encoder settings.
        bootstrap: Interval settings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rouge: RougeSettings = RougeSettings()
    chrf: ChrfSettings = ChrfSettings()
    bertscore: BertScoreSettings = BertScoreSettings()
    bootstrap: BootstrapSettings = BootstrapSettings()


def load_evaluation_config(path: Path = EVALUATION_CONFIG_PATH) -> EvaluationConfig:
    """Read and validate the evaluation configuration.

    Args:
        path: TOML file with the rouge, chrf, bertscore and bootstrap tables.

    Returns:
        The validated settings, with documented defaults for omitted options.
    """
    with path.open("rb") as file:
        return EvaluationConfig.model_validate(tomllib.load(file))


def configuration_hash(config: EvaluationConfig) -> str:
    """Hash the settings that define the scores, so evaluations are comparable only with
    equal hashes. Device and batch size are excluded because they do not change scores.

    Args:
        config: Evaluation settings.

    Returns:
        SHA-256 of the canonical JSON of the score-defining settings.
    """
    values = config.model_dump()
    for table, names in RUNTIME_FIELDS.items():
        for name in names:
            del values[table][name]
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
