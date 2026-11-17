import bisect
import re
from collections.abc import Callable
from pathlib import Path

from ukrscisumm.models import Bounds, Span
from ukrscisumm.storage import read_text

MatchTest = Callable[[re.Match[str]], bool]


class Document:
    """The joined clean text of a document, its lines with offsets, and spans that know their
    pages.

    Attributes:
        text: Clean pages joined with "\\n".
        starts: Offset of every page in text, page n at index n - 1.
        lines: (offset, line) for every line of text.
        line_starts: Offsets of the lines, for bisection.

    Args:
        path: Page-per-line JSONL file of the clean text.
    """

    def __init__(self, path: Path) -> None:
        self.text, self.starts = read_text(path)
        self.lines: list[tuple[int, str]] = []
        position = 0
        for line in self.text.split("\n"):
            self.lines.append((position, line))
            position += len(line) + 1
        self.line_starts = [offset for offset, _ in self.lines]

    @property
    def page_count(self) -> int:
        """Number of pages."""
        return len(self.starts)

    def page(self, offset: int) -> int:
        """Find the page of a character.

        Args:
            offset: Character offset.

        Returns:
            Page number, from 1.
        """
        return bisect.bisect_right(self.starts, offset)

    def line_at(self, offset: int) -> int:
        """Find the line of a character.

        Args:
            offset: Character offset.

        Returns:
            Line index.
        """
        return bisect.bisect_right(self.line_starts, offset) - 1

    def end_of(self, index: int) -> int:
        """Find where a line ends.

        Args:
            index: Line index.

        Returns:
            Offset past the last character of the line.
        """
        return self.lines[index][0] + len(self.lines[index][1])

    def offset_of(self, index: int | None) -> int:
        """Find where a line starts, as the end of a section that stops before it.

        Args:
            index: Line index; None or an index past the last line means the end of the text.

        Returns:
            Offset of the line, or the length of the text.
        """
        if index is None or index >= len(self.lines):
            return len(self.text)
        return self.lines[index][0]

    def indent_end(self, index: int) -> int:
        """Find the first non-space character of a line.

        Args:
            index: Line index.

        Returns:
            Offset of the first non-space character.
        """
        offset, line = self.lines[index]
        return offset + len(line) - len(line.lstrip())

    def page_line(self, n: int) -> int:
        """Find the first line of a page.

        Args:
            n: Page number, from 1.

        Returns:
            Line index, len(lines) past the last page.
        """
        return self.line_at(self.starts[n - 1]) if n <= self.page_count else len(self.lines)

    def bounds(self, start: int, end: int) -> Bounds | None:
        """Trim whitespace around a span and find its pages.

        Args:
            start: Offset of the first character.
            end: Offset past the last character.

        Returns:
            The trimmed bounds, None for an empty span.
        """
        text = self.text[start:end]
        start, end = start + len(text) - len(text.lstrip()), end - len(text) + len(text.rstrip())
        if end <= start:
            return None
        return Bounds(start=start, end=end, pages=[self.page(start), self.page(end - 1)])

    def span(self, start: int, end: int) -> Span | None:
        """Trim whitespace around a span and attach its text.

        Args:
            start: Offset of the first character.
            end: Offset past the last character.

        Returns:
            The trimmed span with its text, None for an empty span.
        """
        bounds = self.bounds(start, end)
        if bounds is None:
            return None
        return Span(**bounds.model_dump(), text=self.text[bounds.start : bounds.end])

    def nonempty_bounds(self, start: int, end: int) -> Bounds:
        """Bounds of a span that must hold text, such as one starting at a heading.

        Args:
            start: Offset of the first character.
            end: Offset past the last character.

        Returns:
            The trimmed bounds. A ValueError is raised for an empty span.
        """
        bounds = self.bounds(start, end)
        if bounds is None:
            raise ValueError(f"empty span {start}:{end}")
        return bounds

    def nonempty_span(self, start: int, end: int) -> Span:
        """Span with text that must not be empty, such as one starting at a numbered point.

        Args:
            start: Offset of the first character.
            end: Offset past the last character.

        Returns:
            The trimmed span. A ValueError is raised for an empty span.
        """
        span = self.span(start, end)
        if span is None:
            raise ValueError(f"empty span {start}:{end}")
        return span

    def find(
        self,
        pattern: re.Pattern[str],
        lo: int = 0,
        hi: int | None = None,
        test: MatchTest | None = None,
    ) -> tuple[int, re.Match[str]] | None:
        """Find the first line in [lo, hi) that matches a pattern and passes a test.

        Args:
            pattern: Pattern searched in every line.
            lo: First line index.
            hi: Line index to stop before, None for the end.
            test: Extra condition on the match.

        Returns:
            Line index and match, None if no line matches.
        """
        stop = len(self.lines) if hi is None else min(hi, len(self.lines))
        for i in range(lo, stop):
            match = pattern.search(self.lines[i][1])
            if match and (test is None or test(match)):
                return i, match
        return None

    def find_line(
        self,
        pattern: re.Pattern[str],
        lo: int = 0,
        hi: int | None = None,
        test: MatchTest | None = None,
    ) -> int | None:
        """Find the index of the first line in [lo, hi) that matches a pattern and passes a test.

        Args:
            pattern: Pattern searched in every line.
            lo: First line index.
            hi: Line index to stop before, None for the end.
            test: Extra condition on the match.

        Returns:
            Line index, None if no line matches.
        """
        found = self.find(pattern, lo, hi, test)
        return found[0] if found else None
