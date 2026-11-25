import re

from ukrscisumm.document import Document
from ukrscisumm.models import Conclusions, NumberedItem, Span
from ukrscisumm.settings import load_settings

NUMBER = r"(\d{1,2}|[IVXІХ]{1,5})"
ITEM = re.compile(r"^\s*(\d{1,2})[.)]\s+\S", re.M)
ROMAN = {"I": 1, "V": 5, "X": 10}


def ignore_case(pattern: str) -> re.Pattern[str]:
    """Compile a case-insensitive pattern.

    Args:
        pattern: Regex.

    Returns:
        The compiled pattern.
    """
    return re.compile(pattern, re.I)


def whole_line(pattern: str) -> re.Pattern[str]:
    """Compile a case-insensitive heading pattern that must fill the whole line, so prose like
    «висновки. Разом з…» never matches.

    Args:
        pattern: Regex of the heading words.

    Returns:
        The compiled pattern, allowing a trailing «.» or «:».
    """
    return ignore_case(r"^\s*" + pattern + r"\s*[.:]?\s*$")


def to_int(numeral: str) -> int:
    """Read an Arabic or Roman numeral: «3» -> 3, «IV» or Cyrillic «ІV» -> 4.

    Args:
        numeral: The numeral.

    Returns:
        Its value.
    """
    if numeral.isdigit():
        return int(numeral)
    roman = numeral.upper().replace("І", "I").replace("Х", "X")
    value = 0
    for digit, following in zip(roman, roman[1:] + " "):
        is_subtracted = ROMAN.get(following, 0) > ROMAN[digit]
        value += -ROMAN[digit] if is_subtracted else ROMAN[digit]
    return value


def split_conclusions(document: Document, section: Span | None) -> Conclusions | None:
    """Split a conclusions section into its numbered points 1., 2., 3. …

    Numbering must run 1, 2, 3 without gaps, which skips numbers inside the prose; a second «1.»
    (the start of a publication list) ends it. A list that starts late, with a preamble over
    max_preamble of the section, is a periodization inside prose conclusions, not its points.

    Args:
        document: The document.
        section: The conclusions section.

    Returns:
        The section with its preamble and points, None without a section.
    """
    if section is None:
        return None
    found, expected = [], 1
    for match in ITEM.finditer(document.text, section.start, section.end):
        number = int(match.group(1))
        if number == expected:
            found.append(match.start())
            expected += 1
        elif found and number == 1:
            break
    length = section.end - section.start
    max_preamble = load_settings().structure.max_preamble
    if len(found) < 2 or found[0] - section.start > max_preamble * length:
        return Conclusions(**section.model_dump(), preamble=None, items=[])
    ends = found[1:] + [section.end]
    items = [
        NumberedItem(n=n, **document.nonempty_span(start, end).model_dump())
        for n, (start, end) in enumerate(zip(found, ends), 1)
    ]
    preamble = document.span(section.start, found[0])
    return Conclusions(**section.model_dump(), preamble=preamble, items=items)
