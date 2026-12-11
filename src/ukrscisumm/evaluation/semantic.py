import importlib
from dataclasses import dataclass
from typing import Any

from ukrscisumm.evaluation.config import BertScoreSettings

SENTENCE_ENDS = (".", "!", "?", "…")
EXAMPLES_PER_CHUNK = 64


@dataclass(frozen=True, slots=True)
class LoadedEncoder:
    """An encoder ready for BERTScore.

    Attributes:
        tokenizer: Tokenizer with classification and separator tokens.
        model: Encoder in evaluation mode on its device.
        num_layers: Hidden state index whose token embeddings are matched.
        batch_size: Windows encoded per forward pass.
        revision: Resolved checkpoint commit, or None when unknown.
    """

    tokenizer: Any
    model: Any
    num_layers: int
    batch_size: int
    revision: str | None = None


def load_encoder(settings: BertScoreSettings, local_files_only: bool) -> LoadedEncoder:
    """Load the BERTScore encoder in float32 evaluation mode on the configured device.

    Fails when the checkpoint has fewer hidden layers than settings.num_layers.

    Args:
        settings: Encoder checkpoint, layer, device and batch size.
        local_files_only: Whether to load only cached files, as compute nodes must.

    Returns:
        The tokenizer and model with the resolved revision.
    """
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    options = {"revision": settings.revision, "local_files_only": local_files_only}
    tokenizer = transformers.AutoTokenizer.from_pretrained(settings.model_id, **options)
    model = transformers.AutoModel.from_pretrained(
        settings.model_id, dtype=torch.float32, **options
    )
    if model.config.num_hidden_layers < settings.num_layers:
        raise ValueError(
            f"{settings.model_id} has {model.config.num_hidden_layers} layers, "
            f"num_layers is {settings.num_layers}"
        )
    model.to(settings.device).eval()
    revision = getattr(model.config, "_commit_hash", None) or settings.revision
    return LoadedEncoder(tokenizer, model, settings.num_layers, settings.batch_size, revision)


def check_encoder_cached(settings: BertScoreSettings) -> str | None:
    """Confirm the encoder configuration and tokenizer are available offline without loading
    weights.

    Args:
        settings: Encoder checkpoint and revision.

    Returns:
        The resolved revision of the cached checkpoint, or None when unknown.
    """
    transformers = importlib.import_module("transformers")
    options = {"revision": settings.revision, "local_files_only": True}
    checkpoint = transformers.AutoConfig.from_pretrained(settings.model_id, **options)
    transformers.AutoTokenizer.from_pretrained(settings.model_id, **options)
    if checkpoint.num_hidden_layers < settings.num_layers:
        raise ValueError(
            f"{settings.model_id} has {checkpoint.num_hidden_layers} layers, "
            f"num_layers is {settings.num_layers}"
        )
    return getattr(checkpoint, "_commit_hash", None) or settings.revision


def window_capacity(encoder: LoadedEncoder) -> int:
    """Return the number of content tokens one encoder window holds.

    Args:
        encoder: Loaded encoder.

    Returns:
        The positions of the encoder, bounded by the tokenizer limit, minus the two special
        tokens.
    """
    positions = min(
        encoder.tokenizer.model_max_length, encoder.model.config.max_position_embeddings - 2
    )
    return positions - 2


def split_windows(token_ids: list[int], tokens: list[str], capacity: int) -> list[list[int]]:
    """Split a token sequence into consecutive windows of at most capacity tokens, each cut
    after the last sentence end inside it, or at capacity when it has none.

    Args:
        token_ids: Content token ids of one text.
        tokens: Token strings of the same ids.
        capacity: Content tokens per window.

    Returns:
        Windows covering every token once, in order; one empty window for an empty text.
    """
    windows = []
    start = 0
    while start < len(token_ids):
        end = min(start + capacity, len(token_ids))
        if end < len(token_ids):
            sentence_ends = [
                position + 1
                for position in range(start, end)
                if tokens[position].endswith(SENTENCE_ENDS)
            ]
            end = sentence_ends[-1] if sentence_ends else end
        windows.append(token_ids[start:end])
        start = end
    return windows or [[]]


def encode_texts(encoder: LoadedEncoder, texts: list[str]) -> list[tuple[Any, Any, int]]:
    """Embed every token of each text at the configured layer, window by window.

    Each window is encoded with its own classification and separator tokens; their
    embeddings stay as match candidates with weight 0, as in bert-score without idf.

    Args:
        encoder: Loaded encoder.
        texts: Normalized texts.

    Returns:
        Per text: L2-normalized embeddings (tokens by hidden size), token weights, and the
        number of windows.
    """
    torch = importlib.import_module("torch")
    tokenizer = encoder.tokenizer
    capacity = window_capacity(encoder)
    device = encoder.model.device
    owners: list[int] = []
    windows: list[list[int]] = []
    counts = []
    for index, text in enumerate(texts):
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        text_windows = split_windows(token_ids, tokens, capacity)
        counts.append(len(text_windows))
        for window in text_windows:
            owners.append(index)
            windows.append([tokenizer.cls_token_id, *window, tokenizer.sep_token_id])
    embedded: list[Any] = [None] * len(windows)
    order = sorted(range(len(windows)), key=lambda position: len(windows[position]))
    with torch.inference_mode():
        for start in range(0, len(order), encoder.batch_size):
            batch = order[start : start + encoder.batch_size]
            longest = max(len(windows[position]) for position in batch)
            input_ids = torch.full(
                (len(batch), longest), tokenizer.pad_token_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros_like(input_ids)
            for row, position in enumerate(batch):
                length = len(windows[position])
                input_ids[row, :length] = torch.tensor(windows[position], device=device)
                attention_mask[row, :length] = 1
            hidden = encoder.model(
                input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
            ).hidden_states[encoder.num_layers]
            for row, position in enumerate(batch):
                embedded[position] = hidden[row, : len(windows[position])].float()
    encoded = []
    for index, count in enumerate(counts):
        parts = [embedded[position] for position, owner in enumerate(owners) if owner == index]
        weights = torch.cat(
            [torch.tensor([0.0] + [1.0] * (len(part) - 2) + [0.0], device=device) for part in parts]
        )
        embeddings = torch.nn.functional.normalize(torch.cat(parts), dim=-1)
        encoded.append((embeddings, weights, count))
    return encoded


def match_tokens(
    prediction: tuple[Any, Any, int], reference: tuple[Any, Any, int]
) -> dict[str, float]:
    """Greedily match tokens by cosine similarity and average with the token weights.

    Args:
        prediction: Embeddings, weights and windows of the prediction.
        reference: Embeddings, weights and windows of the reference.

    Returns:
        Precision, recall and F1, all 0 when a side has no content tokens.
    """
    prediction_embeddings, prediction_weights, _ = prediction
    reference_embeddings, reference_weights, _ = reference
    if not prediction_weights.sum() or not reference_weights.sum():
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    similarity = prediction_embeddings @ reference_embeddings.T
    precision = float(
        (prediction_weights * similarity.max(dim=1).values).sum() / prediction_weights.sum()
    )
    recall = float(
        (reference_weights * similarity.max(dim=0).values).sum() / reference_weights.sum()
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_bertscore(
    encoder: LoadedEncoder, references: list[str], predictions: list[str]
) -> list[dict[str, float]]:
    """Compute BERTScore per example without truncation, a chunk of examples at a time.

    Args:
        encoder: Loaded encoder.
        references: Normalized reference summaries.
        predictions: Normalized model summaries, aligned with references.

    Returns:
        Per example `bertscore_precision`, `bertscore_recall`, `bertscore_f1`, and the window
        counts `bertscore_prediction_windows` and `bertscore_reference_windows`.
    """
    rows = []
    for start in range(0, len(references), EXAMPLES_PER_CHUNK):
        chunk_references = references[start : start + EXAMPLES_PER_CHUNK]
        chunk_predictions = predictions[start : start + EXAMPLES_PER_CHUNK]
        encoded = encode_texts(encoder, chunk_predictions + chunk_references)
        for offset in range(len(chunk_references)):
            prediction = encoded[offset]
            reference = encoded[len(chunk_predictions) + offset]
            scores = match_tokens(prediction, reference)
            rows.append(
                {
                    **{f"bertscore_{name}": value for name, value in scores.items()},
                    "bertscore_prediction_windows": prediction[2],
                    "bertscore_reference_windows": reference[2],
                }
            )
    return rows
