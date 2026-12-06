import re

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
LATIN_I = re.compile(r"(?<=[Ѐ-ӿ])[iI](?![A-Za-z])|(?<![A-Za-z])[iI](?=[Ѐ-ӿ])")
LATIN_I_TO_CYRILLIC = {"i": "і", "I": "І"}
GLYPH_TABLE = {
    **{code: chr(code + 0x1D6) for code in SHIFTED},
    **{ord(glyph): char for glyph, char in GLYPH_EXTRAS.items()},
}
MISDECODED_LETTERS = range(0x00C0, 0x0100)
RECODE_TABLE = {
    ord(char): bytes([byte]).decode("cp1251")
    for byte in range(0x80, 0x100)
    if bytes([byte]).decode("cp1251", errors="ignore")
    for char in {chr(byte), bytes([byte]).decode("cp1252", errors="ignore") or chr(byte)}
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


def is_misdecoded(page: str) -> bool:
    """Check whether a page is cp1251 Cyrillic read as cp1252 («ÓÊÐÀ¯ÍÑÜÊÈÉ» for «УКРАЇНСЬКИЙ»):
    at least MIN_BROKEN letters in À..ÿ, which make up most of its letters. Hungarian or French
    text has such letters only among plain Latin ones, so it is left alone.

    Args:
        page: Page text.

    Returns:
        Whether the page needs recode_cp1251.
    """
    misdecoded = sum(ord(char) in MISDECODED_LETTERS for char in page)
    return misdecoded >= MIN_BROKEN and misdecoded * 2 > sum(map(str.isalpha, page))


def recode_cp1251(text: str) -> str:
    """Read cp1252 characters, and the Latin-1 control characters pdftotext emits for bytes
    0x80..0x9F, back as the cp1251 bytes an old 8-bit Cyrillic font meant. Only call on pages
    detected as misdecoded: the table also changes healthy Latin-1 letters.

    Args:
        text: Page text.

    Returns:
        The text with real Cyrillic codepoints.
    """
    return text.translate(RECODE_TABLE)


def fix_encoding(page: str) -> str:
    """Undo the broken font mapping a page shows, if any: shifted Cyrillic or cp1251 read as
    cp1252.

    Args:
        page: Page text.

    Returns:
        The page with real Cyrillic codepoints.
    """
    if is_broken(page):
        return fix_glyphs(page)
    if is_misdecoded(page):
        return recode_cp1251(page)
    return page


def fix_latin_i(text: str) -> str:
    """Replace a Latin «i» or «I» that sits in a Cyrillic word with the Ukrainian «і» or «І».
    LaTeX documents typeset with the T2A encoding print «Змiст», «роздiлу» and «ЛIТЕРАТУРИ» with
    a Latin i, which no heading pattern matches. A Latin letter next to the i keeps it, so
    English words and Roman numerals are untouched.

    Args:
        text: Page text.

    Returns:
        The text with Cyrillic і and І in Cyrillic words.
    """
    return LATIN_I.sub(lambda match: LATIN_I_TO_CYRILLIC[match.group(0)], text)
