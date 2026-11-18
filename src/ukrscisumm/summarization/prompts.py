import json
from collections.abc import Sequence
from functools import cache
from importlib.resources import files

from ukrscisumm.llm import Message
from ukrscisumm.summarization.chunking import Chunk
from ukrscisumm.summarization.document import DocumentSection
from ukrscisumm.summarization.notes import ScientificNotes, combine_notes

PROMPT_VERSION = "example-uk-scientific-v1"


@cache
def _read_prompt(name: str) -> str:
    return (
        files("ukrscisumm.summarization")
        .joinpath("prompt_templates", PROMPT_VERSION, f"{name}.txt")
        .read_text(encoding="utf-8")
        .rstrip("\r\n")
    )


def source_fragments(
    document: DocumentSection, chunk: Chunk | None = None
) -> list[dict[str, object]]:
    """Serialize only source intervals visible in a direct or map request.

    Args:
        document: Original section and source locators.
        chunk: Optional chunk limiting visible source text.

    Returns:
        Source IDs, exact fragment offsets, pages, and original text.
    """
    start, end = (chunk.start, chunk.end) if chunk else (0, len(document.text))
    return [
        {
            "source_id": block.id,
            "start": max(start, block.start),
            "end": min(end, block.end),
            "pages": document.pages_for(max(start, block.start), min(end, block.end)),
            "text": document.text[max(start, block.start) : min(end, block.end)],
        }
        for block in document.blocks_for(start, end)
    ]


def build_messages(stage: str, payload: object) -> tuple[Message, ...]:
    """Build a versioned request sharing the final objective across all strategies.

    Args:
        stage: direct, map, reduce, or final.
        payload: Source fragments or validated scientific notes.

    Returns:
        System and user messages ready for native template measurement.
    """
    if stage not in ("direct", "map", "reduce", "final"):
        raise ValueError(f"Unsupported summarization stage: {stage}")
    return (
        Message("system", _read_prompt("system")),
        Message(
            "user",
            json.dumps(
                {"stage": stage, "instruction": _read_prompt(stage), "data": payload},
                ensure_ascii=False,
            ),
        ),
    )


def retry_feedback(error: str) -> str:
    """Format the example retry instruction from its text template.

    Args:
        error: Structured-output validation failure.

    Returns:
        Feedback appended to the next bounded retry request.
    """
    return _read_prompt("retry").format(error=error)


def map_messages(document: DocumentSection, chunk: Chunk) -> tuple[Message, ...]:
    """Build the same chunk request for budget validation and map inference.

    Args:
        document: Original section with source locators.
        chunk: Verified source interval.

    Returns:
        Map messages containing only the chunk's original source fragments.
    """
    return build_messages(
        "map", {"chunk_id": chunk.id, "fragments": source_fragments(document, chunk)}
    )


def notes_messages(stage: str, notes: Sequence[ScientificNotes]) -> tuple[Message, ...]:
    """Build a reduction or synthesis request from deduplicated scientific notes.

    Args:
        stage: reduce or final.
        notes: Validated intermediate results.

    Returns:
        Prepared messages retaining evidence categories and source IDs.
    """
    return build_messages(stage, combine_notes(tuple(notes)))
