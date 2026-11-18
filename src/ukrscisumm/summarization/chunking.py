import logging
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from weakref import proxy

from chonkie import Chunk as ChonkieChunk
from chonkie import OverlapRefinery, RecursiveChunker
from chonkie.tokenizer import Tokenizer

from ukrscisumm.llm import TextTokenizer, TokenCounter
from ukrscisumm.summarization.budget import BudgetError
from ukrscisumm.summarization.config import SummarizationConfig
from ukrscisumm.summarization.document import DocumentSection

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A verified original-text interval with stable source provenance.

    Attributes:
        id: Stable chunk identifier for this ordered partition.
        text: Unmodified section substring.
        start: Inclusive section-local character offset.
        end: Exclusive section-local character offset.
        token_count: Verified native raw source token count.
        source_ids: Stable source blocks intersecting the chunk.
        source_pages: Original page numbers when known.
        overlap_tokens: Verified raw tokens shared with the preceding chunk.
        split_kind: Supplied section, paragraph, or library recursive boundary.
    """

    id: str
    text: str
    start: int
    end: int
    token_count: int
    source_ids: tuple[str, ...]
    source_pages: tuple[int, ...]
    overlap_tokens: int = 0
    split_kind: str = "recursive"


class _NativeTokenizer(Tokenizer):
    def __init__(self, counter: TextTokenizer) -> None:
        self._counter = counter

    def __repr__(self) -> str:
        return "NativeTokenizer()"

    def encode(self, text: str) -> list[int]:
        """Delegate encoding to the prepared backend tokenizer."""
        return self._counter.encode_text(text)

    def decode(self, tokens: Sequence[int]) -> str:
        """Delegate decoding without source whitespace cleanup."""
        return self._counter.decode_tokens(tokens)

    def tokenize(self, text: str) -> list[int]:
        """Return the native token identifiers required by Chonkie's protocol."""
        return self.encode(text)

    def count_tokens(self, text: str) -> int:
        """Use the native counter rather than a character or word estimate."""
        return self._counter.count_tokens(text)


def _partition(
    text: str, start: int, end: int, target: int, tokenizer: _NativeTokenizer
) -> list[tuple[int, int, int]]:
    source = text[start:end]
    chunker = RecursiveChunker(
        tokenizer=proxy(tokenizer), chunk_size=target, min_characters_per_chunk=1
    )
    try:
        raw = chunker.chunk(source)
    except UnicodeError as error:
        raise BudgetError(
            f"Cannot decode a lossless source split near offset {start}"
        ) from error
    intervals = []
    covered = 0
    for chunk in raw:
        if chunk.start_index != covered or not covered < chunk.end_index <= len(source):
            raise BudgetError(
                "Chonkie returned invalid offsets or incomplete source coverage"
            )
        if source[chunk.start_index : chunk.end_index] != chunk.text:
            raise BudgetError(
                "Chonkie token decoding is not lossless for this source; "
                "refusing to change source text or offsets"
            )
        intervals.append((start + chunk.start_index, start + chunk.end_index, target))
        covered = chunk.end_index
    if covered != len(source):
        raise BudgetError("Chonkie returned incomplete source coverage")
    return intervals


def _make_chunk(
    document: DocumentSection,
    counter: TokenCounter,
    start: int,
    end: int,
    index: int,
    kind: str,
    overlap: int = 0,
) -> Chunk:
    text = document.text[start:end]
    return Chunk(
        f"{document.id}:c{index:04d}",
        text,
        start,
        end,
        counter.count_tokens(text),
        tuple(block.id for block in document.blocks_for(start, end)),
        document.pages_for(start, end),
        overlap,
        kind,
    )


def _with_overlap(
    document: DocumentSection,
    counter: TokenCounter,
    chunk: Chunk,
    previous: Chunk,
    refinery: OverlapRefinery,
    limit: int,
    index: int,
) -> Chunk:
    raw = [
        ChonkieChunk(
            text=item.text,
            start_index=item.start,
            end_index=item.end,
            token_count=item.token_count,
        )
        for item in (previous, chunk)
    ]
    try:
        refined = refinery.refine(raw)
    except UnicodeError:
        logger.warning(
            "Omitting undecodable optional overlap at offset %d", chunk.start
        )
        return chunk
    context = refined[1].context or ""
    start = chunk.start - len(context)
    overlap = counter.count_tokens(context)
    if (
        start < previous.start
        or document.text[start : chunk.start] != context
        or overlap > limit
    ):
        logger.warning(
            "Omitting non-lossless or oversized overlap at offset %d", chunk.start
        )
        return chunk
    return _make_chunk(
        document, counter, start, chunk.end, index, chunk.split_kind, overlap
    )


def split_section(
    document: DocumentSection,
    counter: TokenCounter,
    config: SummarizationConfig,
    can_fit: Callable[[Chunk], bool],
) -> tuple[Chunk, ...]:
    """Adapt Chonkie's recursive chunking and native-token overlap to source intervals.

    Split supplied subsections independently. Verify exact library offsets and native
    token counts, then validate the complete map prompt. Repartition rejected spans
    with a halved library budget until they fit or the minimum budget fails. Omit
    optional overlap when it prevents a request from fitting. Never truncate input.

    Args:
        document: Original section with optional source metadata.
        counter: Prepared native text tokenizer and prompt counter.
        config: Chunk target and maximum overlap budgets.
        can_fit: Validator for the complete map prompt and generation reserves.

    Returns:
        Ordered, source-faithful chunks covering the entire section.
    """
    if not isinstance(counter, TextTokenizer):
        raise BudgetError(
            "Chonkie chunking requires native encode_text() and decode_tokens()"
        )
    tokenizer = _NativeTokenizer(counter)
    target = config.chunk_tokens - config.overlap_tokens
    boundaries = sorted({0, *document.heading_starts, len(document.text)})
    pending = deque(
        interval
        for start, end in zip(boundaries, boundaries[1:])
        for interval in _partition(document.text, start, end, target, tokenizer)
    )
    refinery = (
        OverlapRefinery(
            tokenizer=tokenizer,
            context_size=config.overlap_tokens,
            method="prefix",
            merge=False,
            inplace=False,
        )
        if config.overlap_tokens
        else None
    )
    block_ends = {block.end for block in document.blocks}
    chunks: list[Chunk] = []
    previous = None
    while pending:
        start, end, target = pending.popleft()
        kind = (
            "section"
            if end in document.heading_starts
            else "paragraph" if end in block_ends else "recursive"
        )
        base = _make_chunk(document, counter, start, end, len(chunks) + 1, kind)
        candidate = (
            _with_overlap(
                document,
                counter,
                base,
                previous,
                refinery,
                config.overlap_tokens,
                len(chunks) + 1,
            )
            if previous is not None and refinery is not None
            else base
        )
        if candidate.token_count <= config.chunk_tokens and can_fit(candidate):
            chunks.append(candidate)
        elif base.token_count <= config.chunk_tokens and can_fit(base):
            chunks.append(base)
        else:
            if target <= 1:
                raise BudgetError(
                    f"Cannot fit source near offset {start}; increase the map input budget"
                )
            intervals = _partition(document.text, start, end, target // 2, tokenizer)
            pending.extendleft(reversed(intervals))
            continue
        previous = base
    return tuple(chunks)
