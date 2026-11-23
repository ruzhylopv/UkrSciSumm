import re
import subprocess
from functools import cache
from pathlib import Path


def run_poppler(arguments: list[str]) -> str:
    """Run a poppler command line tool.

    Args:
        arguments: The command and its arguments.

    Returns:
        Standard output. A RuntimeError is raised when the tool exits with an error.
    """
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.strip()[-300:]
        raise RuntimeError(f"{arguments[0]} exit {result.returncode}: {message}")
    return result.stdout


def pdftotext(
    path: Path, is_layout: bool = True, first_page: int | None = None, last_page: int | None = None
) -> list[str]:
    """Extract text with poppler's pdftotext, one string per PDF page (split on form feeds).

    Args:
        path: PDF file.
        is_layout: Keep the physical layout (-layout) instead of the reading order.
        first_page: First page to extract, from 1.
        last_page: Last page to extract.

    Returns:
        Page texts in PDF order.
    """
    pages_range = [
        *(["-f", str(first_page)] if first_page else []),
        *(["-l", str(last_page)] if last_page else []),
    ]
    layout = ["-layout"] if is_layout else []
    output = run_poppler(["pdftotext", *layout, *pages_range, "-enc", "UTF-8", str(path), "-"])
    pages = output.split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def page_count(path: Path) -> int:
    """Count the pages of a PDF with poppler's pdfinfo.

    Args:
        path: PDF file.

    Returns:
        Number of pages. A RuntimeError is raised when the PDF cannot be read.
    """
    match = re.search(r"^Pages:\s+(\d+)", run_poppler(["pdfinfo", str(path)]), re.M)
    if not match:
        raise RuntimeError(f"pdfinfo reported no page count for {path}")
    return int(match.group(1))


@cache
def pdftotext_version() -> str | None:
    """Read the installed pdftotext version, once per process.

    Returns:
        The version, None if it cannot be parsed.
    """
    result = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True)
    match = re.search(r"version\s+(\S+)", result.stderr + result.stdout)
    return match.group(1) if match else None
