import re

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
