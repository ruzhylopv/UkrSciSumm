import re
from collections.abc import Set

MONTHS = {
    month: i
    for i, month in enumerate(
        (
            "січня",
            "лютого",
            "березня",
            "квітня",
            "травня",
            "червня",
            "липня",
            "серпня",
            "вересня",
            "жовтня",
            "листопада",
            "грудня",
        ),
        1,
    )
}

TRANSLIT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "h",
    "ґ": "g",
    "д": "d",
    "е": "e",
    "є": ("ye", "ie"),
    "ж": "zh",
    "з": "z",
    "и": "y",
    "і": "i",
    "ї": ("yi", "i"),
    "й": ("y", "i"),
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ь": "",
    "ю": ("yu", "iu"),
    "я": ("ya", "ia"),
    "'": "",
    "’": "",
    "ʼ": "",
}
QUOTE_PAIRS = (("«", "»"), ("“", "”"), ("„", "“"), ('"', '"'))


def squash(text: str) -> str:
    """Collapse all whitespace, newlines included, to single spaces.

    Args:
        text: Any text.

    Returns:
        The text on one line.
    """
    return " ".join(text.split())


def unspace(text: str) -> str:
    """Undo letter-spacing like «А В Т О Р Е Ф Е Р А Т»: 4+ single letters separated by spaces.

    Args:
        text: Text on one line.

    Returns:
        The text with letter-spaced words joined.
    """
    return re.sub(
        r"(?<!\w)(?:\w ){3,}\w(?!\w)", lambda match: match.group(0).replace(" ", ""), text
    )


def is_cyrillic(char: str) -> bool:
    """Check whether a character is in the Cyrillic block.

    Args:
        char: One character.

    Returns:
        Whether it is Cyrillic.
    """
    return "Ѐ" <= char <= "ӿ"


def has_cyrillic(text: str) -> bool:
    """Check whether a text holds any Cyrillic character.

    Args:
        text: Any text.

    Returns:
        Whether it holds Cyrillic.
    """
    return any(map(is_cyrillic, text))


def cyrillic_ratio(text: str) -> float:
    """Compute the share of Cyrillic among letters.

    Args:
        text: Any text.

    Returns:
        Share from 0 to 1, 0 for a text without letters.
    """
    letters = [char for char in text if char.isalpha()]
    return sum(map(is_cyrillic, letters)) / (len(letters) or 1)


def is_ukrainian(text: str) -> bool:
    """Check whether a text is Cyrillic and not Russian: has і/ї/є/ґ, or none of ы/э/ъ/ё.

    Args:
        text: Any text.

    Returns:
        Whether it looks Ukrainian.
    """
    has_ukrainian_letters = bool(re.search(r"[іїєґ]", text, re.I))
    return has_cyrillic(text) and (has_ukrainian_letters or not re.search(r"[ыэъё]", text, re.I))


def strip_name(text: str) -> str:
    """Trim dashes, punctuation and quotes around a name, keeping quotes that are part of it
    («Полтавський …»).

    Args:
        text: A name with surrounding punctuation.

    Returns:
        The trimmed name.
    """
    text = re.sub(r"^[\s:–—-]+|[\s.,;]+$", "", text)
    for opening, closing in QUOTE_PAIRS:
        quote_count = text.count(opening) + text.count(closing)
        if text.startswith(opening) and text.endswith(closing) and quote_count <= 2:
            text = text[1:-1]
        elif text.startswith(opening) and text.count(closing) < text.count(opening):
            text = text[1:]
        elif text.endswith(closing) and text.count(opening) < text.count(closing):
            text = text[:-1]
    return text.strip(" .,;")


def translit(text: str) -> str:
    """Transliterate Ukrainian to Latin by the official КМУ 2010 rules: «Близнюк» -> «blyzniuk»,
    «Згурівка» -> «zghurivka». Є, ї, й, ю, я differ at the start of a word; «зг» gives «zgh».

    Args:
        text: Ukrainian text.

    Returns:
        Lowercase Latin words joined by spaces.
    """
    words = []
    for word in re.findall(r"[\w'’ʼ]+", text.lower()):
        letters = []
        for i, char in enumerate(word):
            latin = TRANSLIT.get(char, char)
            if char == "г" and i and word[i - 1] == "з":
                latin = "gh"
            letters.append(latin[0 if i == 0 else 1] if isinstance(latin, tuple) else latin)
        words.append("".join(letters))
    return " ".join(words)


def match_text(text: str) -> str:
    """Reduce a text to lowercase words and digits separated by single spaces, so texts that
    differ in punctuation, quotes, hyphenation marks and line breaks compare equal.

    Args:
        text: Any text.

    Returns:
        The normalized text.
    """
    return " ".join(re.findall(r"\w+", text.lower().replace("’", "").replace("'", "")))


def char_ngrams(text: str, size: int) -> set[str]:
    """Collect the distinct character n-grams of a text.

    Args:
        text: Text, normalized by the caller.
        size: Length of an n-gram.

    Returns:
        The n-grams, empty for a text shorter than size.
    """
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def overlap_coefficient(first: Set[str], second: Set[str]) -> float | None:
    """Compute |A ∩ B| / min(|A|, |B|), which stays high when one side is a truncated or overlong
    extraction of the other.

    Args:
        first: A set.
        second: A set.

    Returns:
        The coefficient from 0 to 1, None when a set is empty.
    """
    if not first or not second:
        return None
    return len(first & second) / min(len(first), len(second))


def containment(part: Set[str], whole: Set[str]) -> float | None:
    """Compute the share of a set found in another one, |A ∩ B| / |A|.

    Args:
        part: The set whose members are looked up.
        whole: The set searched.

    Returns:
        The share from 0 to 1, None when part is empty.
    """
    if not part:
        return None
    return len(part & whole) / len(part)


HYPHEN_END = re.compile(r"([^\W\d_]+)[-‐­]$")
WORD_START = re.compile(r"^([^\W\d_]+)")
MIN_VOCABULARY_WORD = 4
TAIL_CHARS = 60


def build_vocabulary(lines: list[str]) -> set[str]:
    """Collect the lowercase words of a document that occur unbroken, which tell a word split by a
    line break from a compound that keeps its hyphen. The fragments on both sides of a
    line-break hyphen are left out.

    Args:
        lines: Every line of the document's clean text.

    Returns:
        Words of at least four letters.
    """
    words: set[str] = set()
    is_continuation = False
    for line in lines:
        found = re.findall(r"[^\W\d_]+", line)
        if is_continuation and found:
            found = found[1:]
        is_continuation = bool(HYPHEN_END.search(line.rstrip()))
        if is_continuation and found:
            found = found[:-1]
        words.update(word.lower() for word in found if len(word) >= MIN_VOCABULARY_WORD)
    return words


def reflow_lines(lines: list[tuple[str, bool]], vocabulary: set[str]) -> str:
    """Turn the hard-wrapped lines of a span into running text. A line-break hyphen «a-⏎b» is
    removed when «ab» occurs unbroken elsewhere in the document and kept otherwise, so a split
    word is joined and a compound keeps its hyphen; wrapped lines of one paragraph are joined with
    a space; a paragraph start or a blank line becomes a blank line.

    Args:
        lines: (line, whether it starts a paragraph) in reading order.
        vocabulary: Unbroken words of the document from build_vocabulary.

    Returns:
        The paragraphs separated by blank lines.
    """
    paragraphs: list[str] = []
    current = ""
    for line, is_start in lines:
        text = line.strip()
        if not text:
            if current:
                paragraphs.append(current)
            current = ""
            continue
        if is_start and current:
            paragraphs.append(current)
            current = ""
        if not current:
            current = text
            continue
        end, start = HYPHEN_END.search(current[-TAIL_CHARS:]), WORD_START.match(text)
        if end and start and start.group(1)[:1].islower():
            joined = (end.group(1) + start.group(1)).lower()
            separator = "" if joined in vocabulary else "-"
            current = current[:-1] + separator + text
        else:
            current = f"{current} {text}"
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)
