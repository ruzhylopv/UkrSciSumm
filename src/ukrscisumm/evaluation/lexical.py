import re
import unicodedata
from functools import cache

import pymorphy3
from rouge_score import rouge_scorer, tokenizers
from sacrebleu.metrics import CHRF

from ukrscisumm.evaluation.config import ChrfSettings, RougeSettings

APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'"})
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['-][^\W\d_]+)*")


def normalize_text(text: str) -> str:
    """Normalize a summary before any metric: NFC, one apostrophe form, single spaces.

    pymorphy3 keeps the input apostrophe in the lemma, so without the apostrophe step the
    same word written with ’ and ' would not match.

    Args:
        text: Prediction or reference text.

    Returns:
        The normalized text.
    """
    return " ".join(unicodedata.normalize("NFC", text).translate(APOSTROPHES).split())


@cache
def morph_analyzer() -> pymorphy3.MorphAnalyzer:
    """Return the process-wide Ukrainian morphological analyzer.

    Returns:
        A pymorphy3 analyzer with the Ukrainian dictionary.
    """
    return pymorphy3.MorphAnalyzer(lang="uk")


@cache
def lemmatize(token: str) -> str:
    """Return the normal form of the first dictionary parse of a lowercase token.

    The Ukrainian dictionary has no parse probabilities and no context is used, so homonyms
    may get a wrong lemma; chrF++ is the cross-check for that.

    Args:
        token: Lowercase word or number.

    Returns:
        The lemma.
    """
    return morph_analyzer().parse(token)[0].normal_form


def lemma_tokens(text: str) -> list[str]:
    """Split normalized text into words and numbers and replace each word by its lemma.

    Words keep inner apostrophes and hyphens, numbers keep a decimal comma or point;
    punctuation and markup are dropped.

    Args:
        text: Text to tokenize; normalized here as well.

    Returns:
        Lemmas in text order.
    """
    return [lemmatize(token) for token in TOKEN.findall(normalize_text(text).lower())]


class LemmaTokenizer(tokenizers.Tokenizer):
    """rouge-score tokenizer producing Ukrainian lemmas instead of English ASCII tokens."""

    def tokenize(self, text: str) -> list[str]:
        """Tokenize and lemmatize a text for ROUGE.

        Args:
            text: Prediction or reference text.

        Returns:
            Lemmas in text order.
        """
        return lemma_tokens(text)


def score_rouge(
    references: list[str], predictions: list[str], settings: RougeSettings
) -> list[dict[str, float]]:
    """Compute lemmatized ROUGE per example.

    Args:
        references: Reference summaries.
        predictions: Model summaries, aligned with references.
        settings: ROUGE variants.

    Returns:
        One mapping per example with `<variant>_precision`, `<variant>_recall` and
        `<variant>_f1` for each variant.
    """
    scorer = rouge_scorer.RougeScorer(settings.rouge_types, tokenizer=LemmaTokenizer())
    rows = []
    for reference, prediction in zip(references, predictions, strict=True):
        scores = scorer.score(reference, prediction)
        rows.append(
            {
                f"{variant}_{name}": float(value)
                for variant, score in scores.items()
                for name, value in zip(("precision", "recall", "f1"), score, strict=True)
            }
        )
    return rows


def create_chrf(settings: ChrfSettings) -> CHRF:
    """Create the chrF++ metric with the configured orders and beta.

    Args:
        settings: chrF++ options.

    Returns:
        A sacrebleu CHRF metric, case-sensitive and without whitespace n-grams.
    """
    return CHRF(char_order=settings.char_order, word_order=settings.word_order, beta=settings.beta)


def score_chrf(
    references: list[str], predictions: list[str], settings: ChrfSettings
) -> tuple[list[float], float, str]:
    """Compute chrF++ per example and over the corpus on normalized surface text.

    Args:
        references: Reference summaries.
        predictions: Model summaries, aligned with references.
        settings: chrF++ options.

    Returns:
        Per example scores, the corpus score from pooled statistics (0 for no examples),
        and the sacrebleu signature, all on sacrebleu's 0 to 100 scale. sacrebleu builds the
        signature only after scoring, so an empty input scores one empty pair for it.
    """
    chrf = create_chrf(settings)
    if not predictions:
        chrf.sentence_score("", [""])
        return [], 0.0, str(chrf.get_signature())
    normalized_references = [normalize_text(reference) for reference in references]
    normalized_predictions = [normalize_text(prediction) for prediction in predictions]
    sentence_scores = [
        chrf.sentence_score(prediction, [reference]).score
        for reference, prediction in zip(normalized_references, normalized_predictions, strict=True)
    ]
    corpus = chrf.corpus_score(normalized_predictions, [normalized_references]).score
    return sentence_scores, corpus, str(chrf.get_signature())
