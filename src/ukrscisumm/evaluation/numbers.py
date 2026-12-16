import re

LIST_MARKER = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?\d{1,3}[.)][ \t]+"
    r"|(?<=[.!?:;])\s+\d{1,3}[.)][ \t]+(?=[A-ZА-ЯЄІЇҐ«\"])",
    re.MULTILINE,
)
DIGIT_GROUP_SEPARATORS = " \u00a0\u2009\u202f"
NUMBER = re.compile(
    rf"(?<![\d.,])\d{{1,3}}(?:[{DIGIT_GROUP_SEPARATORS}]\d{{3}})+(?!\d)"
    r"(?:[.,]\d+)?|\d+(?:[.,]\d+)*"
)


def canonical_number(number: str) -> str:
    """Write a number in one form, so equal values written differently match.

    Digit group separators are removed and a decimal comma becomes a point; trailing zeros of
    a single decimal part are dropped (`84,20` and `84.2` match, `5,0` and `5` match). Numbers
    with several separators, such as dates or section numbers, keep their parts.

    Args:
        number: Number as written in the text.

    Returns:
        The canonical form.
    """
    parts = re.split(r"[.,]", re.sub(rf"[{DIGIT_GROUP_SEPARATORS}]", "", number))
    if len(parts) == 2:
        fraction = parts[1].rstrip("0")
        return f"{parts[0]}.{fraction}" if fraction else parts[0]
    return ".".join(parts)


def extract_numbers(text: str) -> list[str]:
    """Extract the canonical numbers of a text in order, ignoring list markers at line starts
    and enumeration after a sentence end («... року. 2. Кластери»).

    Numbers written as words («п'ять») and derived values («удвічі») are not found.

    Args:
        text: Source or summary text.

    Returns:
        Canonical numbers, repeated as often as they occur.
    """
    return [canonical_number(number) for number in NUMBER.findall(LIST_MARKER.sub(" ", text))]


def check_numbers(source: str, prediction: str) -> dict[str, int | float | None]:
    """Count the numbers of a prediction that do not occur in its source.

    Args:
        source: Source text the prediction summarizes.
        prediction: Model summary.

    Returns:
        `numbers_total` (prediction numbers, repeats included), `numbers_unsupported` (of them
        absent from the source) and `numbers_precision` (the supported share, None without
        prediction numbers).
    """
    source_numbers = set(extract_numbers(source))
    numbers = extract_numbers(prediction)
    unsupported = sum(number not in source_numbers for number in numbers)
    return {
        "numbers_total": len(numbers),
        "numbers_unsupported": unsupported,
        "numbers_precision": (len(numbers) - unsupported) / len(numbers) if numbers else None,
    }
