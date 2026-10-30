"""Repair of PDF fonts whose Unicode map puts Cyrillic at shifted codepoints.

Some fonts map Cyrillic to codepoints 0x1D6 below the real ones (а U+0430 -> ɚ U+025A); Ukrainian-only
letters and the Symbol font's Greek have their own offsets. Seen in ekhnuir-13880/dis_Bliznuk.pdf.
"""
from .text import is_cyrillic

MIN_BROKEN = 3  # a page is broken if it has at least this many shifted letters and more than real Cyrillic

SHIFTED = range(0x023A, 0x027A)  # -> А..я
GLYPH_EXTRAS = {
    'ȯ': 'Є', 'ȱ': 'І', 'Ȳ': 'Ї', 'ʈ': 'Ґ', 'ɽ': 'є', 'ɿ': 'і', 'ʀ': 'ї', 'ʉ': 'ґ', 'ɺ': 'ё', 'ʋ': '№',
    'ǻ': 'Δ', 'ȕ': 'β', 'Ȗ': 'γ', 'ș': 'θ', 'Ȝ': 'λ', 'ȝ': 'μ', 'Ȟ': 'ν', 'ĳ': 'φ', 'ʌ': 'π',
}
GLYPH_TABLE = {**{c: chr(c + 0x1D6) for c in SHIFTED}, **{ord(k): v for k, v in GLYPH_EXTRAS.items()}}


def is_shifted(c): return ord(c) in SHIFTED or c in GLYPH_EXTRAS


def is_broken(page):
    """References and English pages mix healthy Latin with broken Cyrillic, so compare against Cyrillic only."""
    shifted = sum(map(is_shifted, page))
    return shifted >= MIN_BROKEN and shifted > sum(map(is_cyrillic, page))


def fix_glyphs(text):
    """Undo the shifted-Cyrillic font mapping. Only call on pages detected as broken: the table is not reversible."""
    return text.translate(GLYPH_TABLE)
