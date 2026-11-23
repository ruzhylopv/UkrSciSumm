import re

from ukrscisumm.text import squash

FOLD = str.maketrans(
    {
        "и": "і",
        "ы": "і",
        "ї": "і",
        "є": "е",
        "э": "е",
        "ё": "е",
        "ґ": "г",
        "ъ": None,
        "ь": None,
        "'": None,
        "’": None,
        "ʼ": None,
        "`": None,
    }
)
PARTICLES = {"кизи", "кизы", "кызы", "огли", "оглы"}
NAME_WORD = re.compile(r"[^\W\d_][\w'’ʼ-]*")
TITLE_SUFFIX = re.compile(r"\s*[:/]\s*(?:автореф\w*\.?\s*)?дис\w*\.?.*$", re.I)
UDC_CLASS = re.compile(r"\d+(?:\.\d+)*")
SEPARATOR = "|"
SIMILAR_INITIALS = frozenset("оа")


def fold_word(word: str) -> str:
    """Lowercase a word and fold the Russian and Ukrainian spellings of a name together, so
    «Мичурин» and «Мічурін» are equal: и, ы, і, ї -> і; е, є, э, ё -> е; ґ -> г; ъ, ь and
    apostrophes are dropped.

    Args:
        word: A word of a name.

    Returns:
        The folded lowercase word.
    """
    return word.lower().translate(FOLD)


def split_name(name: str) -> tuple[str, list[str]]:
    """Split an author into the surname and the given name and patronymic, whatever the form:
    «Боснюк, Юлія Павлівна», «Боснюк Ю. П.», «Ю. П. Боснюк», «Мусаєва, Росала Шахін кизи».

    Args:
        name: Author as written.

    Returns:
        The surname and the other words in order, particles such as «кизи» left out; an empty
        surname for a text without words.
    """
    before, comma, after = name.partition(",")
    words = NAME_WORD.findall(before if comma else name)
    if comma:
        given = NAME_WORD.findall(after)
        return (words[0] if words else ""), [w for w in given if fold_word(w) not in PARTICLES]
    at = next((i for i, word in enumerate(words) if len(word) > 1), None)
    if at is None:
        return "", []
    given = [word for word in words[:at] + words[at + 1 :] if fold_word(word) not in PARTICLES]
    return words[at], given


def author_key(name: str | None) -> str | None:
    """Build the match key of an author: the folded surname and the folded initials of the given
    name and patronymic, joined by «|», e.g. «мічурін|ео».

    Args:
        name: Author in any form, with the full given names or with initials.

    Returns:
        The key, None without a surname.
    """
    surname, given = split_name(name or "")
    if not surname:
        return None
    initials = "".join(fold_word(word)[:1] for word in given[:2])
    return f"{fold_word(surname)}{SEPARATOR}{initials}"


def key_surname(key: str) -> str:
    """Take the folded surname of an author key.

    Args:
        key: Key from author_key.

    Returns:
        The surname.
    """
    return key.partition(SEPARATOR)[0]


def key_initials(key: str) -> str:
    """Take the folded initials of an author key.

    Args:
        key: Key from author_key.

    Returns:
        The initials, empty when the key has none.
    """
    return key.partition(SEPARATOR)[2]


def are_initials_compatible(first: str, second: str) -> bool:
    """Compare two initial strings position by position: equal, or О and А (Олександр and
    Александр), and an initial one side lacks agrees with anything.

    Args:
        first: Folded initials.
        second: Folded initials.

    Returns:
        Whether no position disagrees.
    """
    return all(a == b or {a, b} <= SIMILAR_INITIALS for a, b in zip(first, second, strict=False))


def are_authors_compatible(first: str, second: str) -> bool:
    """Check that two author keys can name one person: the same folded surname, compatible
    initials.

    Args:
        first: Key from author_key.
        second: Key from author_key.

    Returns:
        Whether the keys are compatible.
    """
    return key_surname(first) == key_surname(second) and are_initials_compatible(
        key_initials(first), key_initials(second)
    )


def title_key(title: str | None) -> str | None:
    """Normalize a work title to compare it between a dissertation and an autoreferat: lowercase,
    without quotes and punctuation, without suffixes like «: дис. … канд. юрид. наук» and
    «: автореф. дис. … канд.».

    Args:
        title: Title from the repository or from a title page.

    Returns:
        The normalized title, None for an empty one.
    """
    stripped = TITLE_SUFFIX.sub("", squash(title or ""))
    words = re.findall(r"[\w]+", re.sub(r"['’ʼ`]", "", stripped.lower()))
    return " ".join(words) or None


def udc_key(udc: str | None) -> str | None:
    """Take the main number of a UDC code: «546.302-386+547.77» -> «546.302».

    Args:
        udc: UDC code as written on a title page.

    Returns:
        The leading number with its dotted parts, None without one.
    """
    match = UDC_CLASS.match((udc or "").strip())
    return match.group(0) if match else None
