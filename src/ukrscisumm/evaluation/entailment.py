import importlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ukrscisumm.evaluation.lexical import lemma_tokens, normalize_text

logger = logging.getLogger(__name__)

MARKUP = re.compile(r"^[ \t]*(?:[-*+•][ \t]+|\d{1,2}[.)][ \t]+)|[*_`]+", re.MULTILINE)
HEADING = re.compile(r"^[ \t]*#.*$", re.MULTILINE)
SENTENCE_END = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"»”)]))\s+(?=[\"«„(]?[A-ZА-ЯЄІЇҐ0-9])")
ABBREVIATION = re.compile(
    r"(?:^|\s)(?:[A-ZА-ЯЄІЇҐ]|т|зв|пр|рис|табл|розд|гл|п|пп|с|ст|див|напр|р|рр|"
    r"тис|млн|млрд|грн|проф|акад|доц|канд|д-р|ім|вул|м|обл|см|мм|км|кг)\.$"
)
LOG_EVERY = 25


class EntailmentSettings(BaseModel):
    """NLI model, source chunking and sentence verdicts of the entailment check.

    Attributes:
        model_id: Hub identifier or local path of the NLI sequence classifier.
        revision: Checkpoint commit, or None for the cached default revision.
        max_length: Token limit of one premise and hypothesis pair; the premise is truncated.
        chunk_tokens: Source tokens per chunk, packed from whole sentences.
        chunk_overlap_sentences: Sentences repeated at the start of the next chunk.
        top_chunks: Chunks per summary sentence, ranked by shared lemmas, that the model scores.
        min_sentence_words: Shorter summary sentences, such as headings, are not checked.
        max_sentence_tokens: Longer summary sentences are checked in parts of at most this size,
            so that the premise keeps its share of max_length.
        threshold: Probability at which a sentence counts as supported or contradicted.
        device: Torch device of the model.
        batch_size: Pairs per forward pass.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    revision: str | None = None
    max_length: int = Field(default=512, gt=0)
    chunk_tokens: int = Field(default=400, gt=0)
    chunk_overlap_sentences: int = Field(default=1, ge=0)
    top_chunks: int = Field(default=3, gt=0)
    min_sentence_words: int = Field(default=3, gt=0)
    max_sentence_tokens: int = Field(default=256, gt=0)
    threshold: float = Field(default=0.5, gt=0, lt=1)
    device: str = "cpu"
    batch_size: int = Field(default=16, gt=0)


@dataclass(frozen=True, slots=True)
class LoadedClassifier:
    """An NLI sequence classifier ready to score premise and hypothesis pairs.

    Attributes:
        tokenizer: Tokenizer of the classifier.
        model: Classifier in evaluation mode on its device.
        entailment_index: Logit index of the entailment label.
        contradiction_index: Logit index of the contradiction label.
        revision: Resolved checkpoint commit, or None when unknown.
    """

    tokenizer: Any
    model: Any
    entailment_index: int
    contradiction_index: int
    revision: str | None = None


def label_indices(id2label: dict[int, str]) -> tuple[int, int]:
    """Find the entailment and contradiction logits from the checkpoint's label names, since
    NLI checkpoints order their labels differently.

    Args:
        id2label: Label name of each logit index, from the model configuration.

    Returns:
        The entailment and contradiction indices.
    """
    names = {name.lower(): int(index) for index, name in id2label.items()}
    if not {"entailment", "contradiction"} <= set(names):
        raise ValueError(f"The NLI model has no entailment and contradiction labels: {id2label}")
    return names["entailment"], names["contradiction"]


def load_classifier(settings: EntailmentSettings, local_files_only: bool) -> LoadedClassifier:
    """Load the NLI classifier in float32 evaluation mode on the configured device.

    Args:
        settings: Checkpoint, revision and device.
        local_files_only: Whether to load only cached files.

    Returns:
        The tokenizer and model with the label indices and resolved revision.
    """
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    options = {"revision": settings.revision, "local_files_only": local_files_only}
    tokenizer = transformers.AutoTokenizer.from_pretrained(settings.model_id, **options)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        settings.model_id, dtype=torch.float32, **options
    )
    model.to(settings.device).eval()
    entailment_index, contradiction_index = label_indices(model.config.id2label)
    revision = getattr(model.config, "_commit_hash", None) or settings.revision
    return LoadedClassifier(tokenizer, model, entailment_index, contradiction_index, revision)


def check_classifier_cached(settings: EntailmentSettings) -> str | None:
    """Confirm the classifier configuration, labels and tokenizer are available offline
    without loading weights.

    Args:
        settings: Checkpoint and revision.

    Returns:
        The resolved revision of the cached checkpoint, or None when unknown.
    """
    transformers = importlib.import_module("transformers")
    options = {"revision": settings.revision, "local_files_only": True}
    checkpoint = transformers.AutoConfig.from_pretrained(settings.model_id, **options)
    transformers.AutoTokenizer.from_pretrained(settings.model_id, **options)
    label_indices(checkpoint.id2label)
    return getattr(checkpoint, "_commit_hash", None) or settings.revision


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at sentence-final punctuation before a capital letter, a
    digit or an opening quote, and at line breaks.

    Markdown headings, list markers and emphasis are removed first. A full stop after an
    initial or a common Ukrainian abbreviation («рис.», «т. д.», «с.») does not end a
    sentence. Source text from PDF should be passed with its line breaks joined.

    Args:
        text: Summary or source text.

    Returns:
        Normalized sentences in text order, without empty ones.
    """
    sentences = []
    for line in MARKUP.sub("", HEADING.sub("", text)).splitlines():
        pending = ""
        for part in SENTENCE_END.split(normalize_text(line)):
            pending = f"{pending} {part}" if pending else part
            if not ABBREVIATION.search(pending):
                sentences.append(pending)
                pending = ""
        if pending:
            sentences.append(pending)
    return [sentence for sentence in sentences if sentence.strip()]


def split_long_sentence(
    sentence: str, offsets: list[tuple[int, int]], max_tokens: int
) -> list[str]:
    """Cut a sentence into consecutive parts of at most max_tokens tokens, at a space when the
    part has one.

    Model output that repeats itself without punctuation forms one sentence of thousands of
    tokens, which no NLI pair can hold.

    Args:
        sentence: Summary sentence.
        offsets: Character span of each token of the sentence.
        max_tokens: Token limit of a part.

    Returns:
        Parts covering the whole sentence, the sentence itself when it is short enough.
    """
    parts = []
    start = 0
    while True:
        remaining = [end for _, end in offsets if end > start]
        if len(remaining) <= max_tokens:
            parts.append(sentence[start:].strip())
            return parts
        limit = remaining[max_tokens - 1]
        space = sentence.rfind(" ", start + 1, limit + 1)
        end = space if space > start else limit
        parts.append(sentence[start:end].strip())
        start = end


def split_prediction(
    classifier: LoadedClassifier, prediction: str, settings: EntailmentSettings
) -> list[str]:
    """Split a summary into the sentences that are checked against the source.

    Args:
        classifier: Loaded NLI classifier, whose tokenizer measures the sentences.
        prediction: Model summary.
        settings: Sentence length limits.

    Returns:
        Sentences and parts of long sentences with at least min_sentence_words words, in order.
    """
    sentences = split_sentences(prediction)
    if not sentences:
        return []
    encoded = classifier.tokenizer(
        sentences, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    return [
        part
        for sentence, offsets in zip(sentences, encoded, strict=True)
        for part in split_long_sentence(sentence, offsets, settings.max_sentence_tokens)
        if len(part.split()) >= settings.min_sentence_words
    ]


def build_chunks(
    sentences: list[str], token_counts: list[int], chunk_tokens: int, overlap: int
) -> list[str]:
    """Pack consecutive source sentences into chunks of at most chunk_tokens tokens, each
    chunk after the first starting with the last overlap sentences of the previous one when
    they fit together with the next new sentence.

    A sentence longer than chunk_tokens forms its own chunk and is truncated when scored.

    Args:
        sentences: Source sentences in order.
        token_counts: Classifier tokens of each sentence.
        chunk_tokens: Token budget of a chunk.
        overlap: Sentences shared by neighbouring chunks.

    Returns:
        Chunks covering every sentence, in order; none for an empty source.
    """
    chunks = []
    start = 0
    while start < len(sentences):
        end = start + 1
        total = token_counts[start]
        while end < len(sentences) and total + token_counts[end] <= chunk_tokens:
            total += token_counts[end]
            end += 1
        chunks.append(" ".join(sentences[start:end]))
        if end == len(sentences):
            break
        start = max(end - overlap, start + 1)
        if sum(token_counts[start : end + 1]) > chunk_tokens:
            start = end
    return chunks


def rank_chunks(sentence: str, chunk_lemmas: list[set[str]], top_chunks: int) -> list[int]:
    """Select the chunks sharing the most lemmas, numbers included, with a summary sentence.

    Args:
        sentence: Summary sentence.
        chunk_lemmas: Lemma set of each chunk.
        top_chunks: Number of chunks to keep.

    Returns:
        Chunk indices by decreasing overlap, earlier chunks first on ties.
    """
    lemmas = set(lemma_tokens(sentence))
    ranked = sorted(range(len(chunk_lemmas)), key=lambda index: -len(lemmas & chunk_lemmas[index]))
    return ranked[:top_chunks]


def classify_pairs(
    classifier: LoadedClassifier,
    pairs: list[tuple[str, str]],
    settings: EntailmentSettings,
) -> list[tuple[float, float]]:
    """Compute entailment and contradiction probabilities of premise and hypothesis pairs.

    Pairs are encoded in batches sorted by length; only the premise is truncated.

    Args:
        classifier: Loaded NLI classifier.
        pairs: Premise and hypothesis of each pair.
        settings: Token limit and batch size.

    Returns:
        Entailment and contradiction probability of each pair, in input order.
    """
    torch = importlib.import_module("torch")
    lengths = [len(premise) + len(hypothesis) for premise, hypothesis in pairs]
    order = sorted(range(len(pairs)), key=lambda index: lengths[index])
    probabilities: list[tuple[float, float]] = [(0.0, 0.0)] * len(pairs)
    with torch.inference_mode():
        for start in range(0, len(order), settings.batch_size):
            batch = order[start : start + settings.batch_size]
            inputs = classifier.tokenizer(
                [pairs[index][0] for index in batch],
                [pairs[index][1] for index in batch],
                truncation="only_first",
                max_length=settings.max_length,
                padding=True,
                return_tensors="pt",
            ).to(classifier.model.device)
            scores = classifier.model(**inputs).logits.float().softmax(dim=-1).cpu()
            for row, index in enumerate(batch):
                probabilities[index] = (
                    float(scores[row, classifier.entailment_index]),
                    float(scores[row, classifier.contradiction_index]),
                )
    return probabilities


def score_entailment(
    classifier: LoadedClassifier,
    sources: list[str],
    predictions: list[str],
    settings: EntailmentSettings,
) -> list[dict[str, float | int | None]]:
    """Check every summary sentence against the source chunks that share most lemmas with it.

    Each source is joined into one line, split into sentences and packed into overlapping
    chunks. Each summary sentence of at least min_sentence_words words is paired with its
    top_chunks chunks; its entailment is the highest entailment probability over them. A
    sentence of more than max_sentence_tokens tokens is checked and counted in parts. A
    sentence is supported when that value reaches the threshold, and contradicted when it is
    not supported and a chunk contradicts it with at least the threshold. A sentence repeated
    within a summary is classified once and counted every time it occurs.

    Args:
        classifier: Loaded NLI classifier.
        sources: Source texts.
        predictions: Model summaries, aligned with sources.
        settings: Chunking, ranking and verdict settings.

    Returns:
        Per example `entailment_score` (mean sentence entailment), `entailment_supported_share`,
        `entailment_contradicted_share`, all None without checked sentences, and the counts
        `prediction_sentences` and `source_chunks`.
    """
    rows = []
    for position, (source, prediction) in enumerate(zip(sources, predictions, strict=True)):
        source_sentences = split_sentences(" ".join(source.split()))
        encoded = classifier.tokenizer(source_sentences, add_special_tokens=False)["input_ids"]
        token_counts = [len(ids) for ids in encoded]
        chunks = build_chunks(
            source_sentences,
            token_counts,
            settings.chunk_tokens,
            settings.chunk_overlap_sentences,
        )
        chunk_lemmas = [set(lemma_tokens(chunk)) for chunk in chunks]
        sentences = split_prediction(classifier, prediction, settings)
        unique_sentences = list(dict.fromkeys(sentences))
        selections = [
            rank_chunks(sentence, chunk_lemmas, settings.top_chunks)
            for sentence in unique_sentences
        ]
        pairs = [
            (chunks[index], sentence)
            for sentence, selected in zip(unique_sentences, selections, strict=True)
            for index in selected
        ]
        probabilities = iter(classify_pairs(classifier, pairs, settings))
        verdict_by_sentence = {}
        for sentence, selected in zip(unique_sentences, selections, strict=True):
            scored = [next(probabilities) for _ in selected]
            entailment = max((value for value, _ in scored), default=0.0)
            contradiction = max((value for _, value in scored), default=0.0)
            is_supported = entailment >= settings.threshold
            verdict_by_sentence[sentence] = (
                entailment,
                is_supported,
                not is_supported and contradiction >= settings.threshold,
            )
        verdicts = [verdict_by_sentence[sentence] for sentence in sentences]
        rows.append(
            {
                "entailment_score": mean_or_none([value for value, _, _ in verdicts]),
                "entailment_supported_share": mean_or_none(
                    [float(flag) for _, flag, _ in verdicts]
                ),
                "entailment_contradicted_share": mean_or_none(
                    [float(flag) for _, _, flag in verdicts]
                ),
                "prediction_sentences": len(sentences),
                "source_chunks": len(chunks),
            }
        )
        if (position + 1) % LOG_EVERY == 0:
            logger.info("Checked entailment of %d of %d examples", position + 1, len(sources))
    return rows


def mean_or_none(values: list[float]) -> float | None:
    """Average values, or return None when there are none to average.

    Args:
        values: Per sentence values.

    Returns:
        The mean, or None for an empty list.
    """
    return sum(values) / len(values) if values else None
