import json
from itertools import islice
from pathlib import Path
from typing import Any

from pydantic_core import to_jsonable_python

PAGE_JOIN = "\n"


def load_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: JSON file.

    Returns:
        The parsed content.
    """
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_json_if_exists(path: Path) -> Any:
    """Read a JSON file that may be missing.

    Args:
        path: JSON file.

    Returns:
        The parsed content, None if the file does not exist.
    """
    return load_json(path) if path.exists() else None


def save_json(path: Path, data: Any) -> None:
    """Write data as indented UTF-8 JSON, creating parent folders, atomically; pydantic models
    are dumped.

    Args:
        path: Target file.
        data: JSON-serializable data, possibly holding pydantic models.
    """
    text = json.dumps(data, ensure_ascii=False, indent=1, default=to_jsonable_python)
    write_text(path, text)


def write_text(path: Path, text: str) -> None:
    """Write a UTF-8 text file, creating parent folders. The text goes to a temporary file that
    replaces the target, so an interrupted write never leaves a partial file behind.

    Args:
        path: Target file.
        text: File content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_pages(path: Path, pages: list[str], fields: list[dict[str, Any]] | None = None) -> None:
    """Write page texts as JSONL, one {"page": n, "text": ...} line per page, numbered from 1.

    Args:
        path: Target file.
        pages: Page texts in PDF order.
        fields: More keys per page, in the same order, appended after the text.
    """
    extra = fields or [{} for _ in pages]
    lines = [
        json.dumps({"page": n, "text": text, **more}, ensure_ascii=False)
        for n, (text, more) in enumerate(zip(pages, extra, strict=True), 1)
    ]
    write_text(path, "".join(f"{line}\n" for line in lines))


def read_pages(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read a page-per-line JSONL file.

    Args:
        path: JSONL file written by write_pages.
        limit: Read only this many first pages.

    Returns:
        [{"page": n, "text": ...}, ...], empty if the file is missing.
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in islice(file, limit)]


def read_text(path: Path) -> tuple[str, list[int]]:
    """Read a whole document as one string; structure offsets point into this string.

    Args:
        path: JSONL file written by write_pages.

    Returns:
        The page texts joined with PAGE_JOIN, and the offset of every page (page n at n - 1).
    """
    pages = [page["text"] for page in read_pages(path)]
    starts, position = [], 0
    for text in pages:
        starts.append(position)
        position += len(text) + len(PAGE_JOIN)
    return PAGE_JOIN.join(pages), starts


def markdown_table(header: list[str], rows: list[list[Any]]) -> list[str]:
    """Render rows as the lines of a Markdown table.

    Args:
        header: Column names.
        rows: Cell values, one list per row.

    Returns:
        Table lines: header, separator and one line per row.
    """
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]
