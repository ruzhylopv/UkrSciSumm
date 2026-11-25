from ukrscisumm.text import is_cyrillic

MIN_BROKEN = 3
SHIFTED = range(0x023A, 0x027A)
GLYPH_EXTRAS = {
    "ȯ": "Є",
    "ȱ": "І",
    "Ȳ": "Ї",
    "ʈ": "Ґ",
    "ɽ": "є",
    "ɿ": "і",
    "ʀ": "ї",
    "ʉ": "ґ",
    "ɺ": "ё",
    "ʋ": "№",
    "ǻ": "Δ",
    "ȕ": "β",
    "Ȗ": "γ",
    "ș": "θ",
    "Ȝ": "λ",
    "ȝ": "μ",
    "Ȟ": "ν",
    "ĳ": "φ",
    "ʌ": "π",
}
GLYPH_TABLE = {
    **{code: chr(code + 0x1D6) for code in SHIFTED},
    **{ord(glyph): char for glyph, char in GLYPH_EXTRAS.items()},
}


def is_shifted(char: str) -> bool:
    """Check whether a character is a Cyrillic letter at a shifted codepoint.

    Some PDF fonts map Cyrillic 0x1D6 below the real codepoints (а U+0430 -> ɚ U+025A);
    Ukrainian-only letters and the Symbol font's Greek have their own offsets (GLYPH_EXTRAS).

    Args:
        char: One character.

    Returns:
        Whether it is shifted.
    """
    return ord(char) in SHIFTED or char in GLYPH_EXTRAS


def is_broken(page: str) -> bool:
    """Check whether a page has at least MIN_BROKEN shifted letters and more than real Cyrillic.
    References and English pages mix healthy Latin with broken Cyrillic, so only Cyrillic counts.

    Args:
        page: Page text.

    Returns:
        Whether the page needs fix_glyphs.
    """
    shifted = sum(map(is_shifted, page))
    return shifted >= MIN_BROKEN and shifted > sum(map(is_cyrillic, page))


def fix_glyphs(text: str) -> str:
    """Undo the shifted-Cyrillic font mapping. Only call on pages detected as broken: the table
    is not reversible.

    Args:
        text: Page text.

    Returns:
        The text with real Cyrillic codepoints.
    """
    return text.translate(GLYPH_TABLE)
