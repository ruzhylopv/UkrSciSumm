import json
import re
from dataclasses import asdict, dataclass

CATEGORIES = (
    "objectives",
    "methods",
    "claims",
    "results",
    "quantitative_evidence",
    "limitations",
)


@dataclass(frozen=True, slots=True)
class Evidence:
    """A generated observation with explicit input-source locators.

    Attributes:
        text: Scientific statement with its qualifications and quantitative context.
        source_ids: Known source blocks cited by the model, without factual verification.
    """

    text: str
    source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Evidence text must be nonempty")
        if not self.source_ids or any(
            not isinstance(value, str) or not value for value in self.source_ids
        ):
            raise ValueError("Evidence must cite nonempty source ids")


@dataclass(frozen=True, slots=True)
class ScientificNotes:
    """Validated scientific information used at every summarization stage.

    Attributes:
        summary: Ukrainian narrative summary.
        objectives: Research objectives and hypotheses.
        methods: Methodological and technical observations.
        claims: Scientific claims and their supporting source locators.
        results: Reported outcomes and experimental conditions.
        quantitative_evidence: Numerical findings, units and formula statements.
        limitations: Qualifications, contradictions and limitations.
    """

    summary: str
    objectives: tuple[Evidence, ...] = ()
    methods: tuple[Evidence, ...] = ()
    claims: tuple[Evidence, ...] = ()
    results: tuple[Evidence, ...] = ()
    quantitative_evidence: tuple[Evidence, ...] = ()
    limitations: tuple[Evidence, ...] = ()

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Unique cited source IDs in stable encounter order."""
        return tuple(
            dict.fromkeys(
                source
                for name in CATEGORIES
                for item in getattr(self, name)
                for source in item.source_ids
            )
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _parse_evidence(value: object, allowed: set[str]) -> tuple[Evidence, ...]:
    if not isinstance(value, list):
        raise ValueError("Scientific categories must be lists")
    items = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"text", "source_ids"}:
            raise ValueError("Evidence requires exactly text and source_ids")
        sources = item["source_ids"]
        if (
            not isinstance(sources, list)
            or not sources
            or any(
                not isinstance(source, str) or source not in allowed
                for source in sources
            )
        ):
            raise ValueError("Evidence contains missing or unknown source ids")
        items.append(Evidence(item["text"], tuple(dict.fromkeys(sources))))
    return tuple(items)


def parse_notes(text: str, allowed_source_ids: tuple[str, ...]) -> ScientificNotes:
    """Parse strict generated JSON and validate every source against the request.

    Args:
        text: Entire model response, optionally enclosed in one JSON code fence.
        allowed_source_ids: Source locators visible in this request.

    Returns:
        Validated notes; schema validity does not establish scientific correctness.
    """
    raw = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    data = json.loads(
        fence.group(1) if fence else raw, object_pairs_hook=_unique_object
    )
    if not isinstance(data, dict) or set(data) != {"summary", *CATEGORIES}:
        raise ValueError(
            "Notes require exactly summary and the six scientific categories"
        )
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValueError("Notes summary must be nonempty")
    categories = {
        name: _parse_evidence(data[name], set(allowed_source_ids))
        for name in CATEGORIES
    }
    if not any(categories.values()):
        raise ValueError("Notes must contain at least one source-linked observation")
    return ScientificNotes(data["summary"], **categories)


def combine_notes(notes: tuple[ScientificNotes, ...]) -> dict[str, object]:
    """Deduplicate exact observations while retaining all cited source identifiers.

    Args:
        notes: Validated notes in source order.

    Returns:
        JSON-ready summaries and scientific evidence grouped by category.
    """
    result: dict[str, object] = {
        "summaries": list(dict.fromkeys(note.summary for note in notes))
    }
    for name in CATEGORIES:
        observations: dict[str, Evidence] = {}
        for note in notes:
            for item in getattr(note, name):
                key = " ".join(item.text.split())
                previous = observations.get(key)
                sources = tuple(
                    dict.fromkeys(
                        (previous.source_ids if previous else ()) + item.source_ids
                    )
                )
                observations[key] = Evidence(item.text, sources)
        result[name] = [asdict(item) for item in observations.values()]
    return result
