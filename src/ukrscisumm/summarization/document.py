import bisect
import re
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path

from ukrscisumm.storage import read_text


@dataclass(frozen=True, slots=True)
class SourceBlock:
    """A stable source locator independent of chunk overlap.

    Attributes:
        id: Document ID and local block offset.
        start: Inclusive section-local character offset.
        end: Exclusive section-local character offset.
        source_pages: Original PDF page numbers when page starts were supplied.
        is_section_start: Whether this block starts at a supplied section boundary.
    """

    id: str
    start: int
    end: int
    source_pages: tuple[int, ...]
    is_section_start: bool = False


@dataclass(frozen=True, slots=True)
class SourceExcerpt:
    """Original source text resolved from a stable identifier.

    Attributes:
        text: Unmodified source block text.
        start: Section-local start offset.
        end: Section-local end offset.
        source_start: Original joined-text offset when supplied.
        source_end: Original joined-text end offset when supplied.
        source_pages: Original PDF pages when known.
    """

    text: str
    start: int
    end: int
    source_start: int | None
    source_end: int | None
    source_pages: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DocumentSection:
    """A section retaining source whitespace and optional silver-layer positions.

    Attributes:
        id: Stable identifier assigned by the caller.
        text: Original section text without normalization.
        source_start: Section start in the joined clean document, if known.
        page_starts: Original page starts returned by storage.read_text, if known.
        heading_starts: Section-local subsection heading offsets.
        blocks: Contiguous source blocks spanning the entire input.
    """

    id: str
    text: str
    source_start: int | None = None
    page_starts: tuple[int, ...] = ()
    heading_starts: tuple[int, ...] = ()
    blocks: tuple[SourceBlock, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Document id must be nonempty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Document text must contain non-whitespace content")
        if self.source_start is not None and (
            type(self.source_start) is not int or self.source_start < 0
        ):
            raise ValueError("source_start must be a nonnegative integer")
        if self.page_starts and (
            self.source_start is None
            or self.page_starts[0] != 0
            or any(type(value) is not int or value < 0 for value in self.page_starts)
            or any(
                left >= right
                for left, right in zip(self.page_starts, self.page_starts[1:])
            )
        ):
            raise ValueError(
                "page_starts require source_start and increasing page offsets from zero"
            )
        if any(
            type(start) is not int or not 0 <= start < len(self.text)
            for start in self.heading_starts
        ):
            raise ValueError(
                "heading_starts must be section-local offsets within the text"
            )
        paragraphs = (match.end() for match in re.finditer(r"\n[ \t]*\n+", self.text))
        boundaries = sorted({0, len(self.text), *paragraphs, *self.heading_starts})
        blocks = tuple(
            SourceBlock(
                f"{self.id}:b{start:08d}",
                start,
                end,
                self.pages_for(start, end),
                start in self.heading_starts,
            )
            for start, end in zip(boundaries, boundaries[1:])
        )
        object.__setattr__(self, "blocks", blocks)

    def pages_for(self, start: int, end: int) -> tuple[int, ...]:
        """Resolve original pages for a nonempty local interval.

        Args:
            start: Inclusive section-local offset.
            end: Exclusive section-local offset.

        Returns:
            Known original page numbers, or an empty tuple without page metadata.
        """
        if not self.page_starts or self.source_start is None:
            return ()
        first = bisect.bisect_right(self.page_starts, self.source_start + start)
        last = bisect.bisect_right(self.page_starts, self.source_start + end - 1)
        return tuple(range(first, last + 1))

    def lookup(self, source_id: str) -> SourceExcerpt:
        """Retrieve original evidence without an embedding or retrieval service.

        Args:
            source_id: A block identifier belonging to this section.

        Returns:
            Unmodified text and available original positions.
        """
        block = next((block for block in self.blocks if block.id == source_id), None)
        if block is None:
            raise KeyError(f"Unknown source id: {source_id}")
        return SourceExcerpt(
            self.text[block.start : block.end],
            block.start,
            block.end,
            self.source_start + block.start if self.source_start is not None else None,
            self.source_start + block.end if self.source_start is not None else None,
            block.source_pages,
        )

    def blocks_for(self, start: int, end: int) -> tuple[SourceBlock, ...]:
        """Select source blocks intersecting a local interval using ordered offsets.

        Args:
            start: Inclusive local offset.
            end: Exclusive local offset.

        Returns:
            Intersecting source blocks in document order.
        """
        left = bisect.bisect_right(self.blocks, start, key=attrgetter("end"))
        right = bisect.bisect_left(self.blocks, end, key=attrgetter("start"))
        return self.blocks[left:right]


def load_section(
    pages_path: str | Path,
    start: int,
    end: int,
    document_id: str,
    heading_starts: tuple[int, ...] = (),
) -> DocumentSection:
    """Read an existing silver span using its original page join and global offsets.

    Args:
        pages_path: Existing clean page JSONL file.
        start: Inclusive global offset from the structure parser.
        end: Exclusive global offset from the structure parser.
        document_id: Caller-assigned section identifier.
        heading_starts: Global heading offsets within the selected span.

    Returns:
        The section with local blocks and original PDF positions.
    """
    text, page_starts = read_text(Path(pages_path))
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
    ):
        raise ValueError(
            "Section offsets must select a nonempty interval within the clean text"
        )
    return DocumentSection(
        document_id,
        text[start:end],
        start,
        tuple(page_starts),
        tuple(offset - start for offset in heading_starts),
    )
