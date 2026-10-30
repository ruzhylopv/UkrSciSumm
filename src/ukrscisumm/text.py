"""String helpers for Ukrainian text: whitespace, Cyrillic checks, name trimming, transliteration, month names."""
import re

MONTHS = {m: i for i, m in enumerate(('січня', 'лютого', 'березня', 'квітня', 'травня', 'червня', 'липня', 'серпня',
                                      'вересня', 'жовтня', 'листопада', 'грудня'), 1)}  # genitive, as in dates

# Official Ukrainian transliteration (КМУ 2010); the first value is for the start of a word.
TRANSLIT = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'h', 'ґ': 'g', 'д': 'd', 'е': 'e', 'є': ('ye', 'ie'), 'ж': 'zh', 'з': 'z',
    'и': 'y', 'і': 'i', 'ї': ('yi', 'i'), 'й': ('y', 'i'), 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o',
    'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh',
    'щ': 'shch', 'ь': '', 'ю': ('yu', 'iu'), 'я': ('ya', 'ia'), "'": '', '’': '', 'ʼ': '',
}


def squash(text):
    """Collapse all whitespace, newlines included, to single spaces."""
    return ' '.join(text.split())


def unspace(text):
    """Undo letter-spacing like «А В Т О Р Е Ф Е Р А Т» (4+ single letters separated by single spaces)."""
    return re.sub(r'(?<!\w)(?:\w ){3,}\w(?!\w)', lambda m: m.group(0).replace(' ', ''), text)


def is_cyrillic(c): return 'Ѐ' <= c <= 'ӿ'


def has_cyrillic(s): return any(map(is_cyrillic, s))


def cyrillic_ratio(text):
    """Share of Cyrillic among letters."""
    letters = [c for c in text if c.isalpha()]
    return sum(map(is_cyrillic, letters)) / (len(letters) or 1)


def is_ukrainian(s):
    """Cyrillic and not Russian: has і/ї/є/ґ, or at least none of ы/э/ъ/ё."""
    return has_cyrillic(s) and (bool(re.search(r'[іїєґ]', s, re.I)) or not re.search(r'[ыэъё]', s, re.I))


def strip_name(s):
    """Trim dashes, punctuation and quotes around a name, keeping quotes that are part of it («Полтавський …»)."""
    s = re.sub(r'^[\s:–—-]+|[\s.,;]+$', '', s)
    for o, c in (('«', '»'), ('“', '”'), ('„', '“'), ('"', '"')):
        if s.startswith(o) and s.endswith(c) and s.count(o) + s.count(c) <= 2: s = s[1:-1]
        elif s.startswith(o) and s.count(c) < s.count(o): s = s[1:]
        elif s.endswith(c) and s.count(o) < s.count(c): s = s[:-1]
    return s.strip(' .,;')


def translit(text):
    """Ukrainian -> Latin, КМУ 2010: «Близнюк» -> «blyzniuk», «Згурівка» -> «zghurivka». Lowercase, words joined by spaces."""
    words = []
    for w in re.findall(r"[\w'’ʼ]+", text.lower()):
        out = []
        for i, c in enumerate(w):
            t = TRANSLIT.get(c, c)
            if c == 'г' and i and w[i - 1] == 'з': t = 'gh'  # «зг» -> «zgh», not «zh»
            out.append(t[0 if i == 0 else 1] if isinstance(t, tuple) else t)
        words.append(''.join(out))
    return ' '.join(words)
