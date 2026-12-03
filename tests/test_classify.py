import hashlib
from pathlib import Path

import polars as pl
import pytest

from ukrscisumm import classify
from ukrscisumm.catalog import run_catalog
from ukrscisumm.classify import (
    Holder,
    author_on_title,
    build_record,
    decide_role,
    resolve_owner,
    run_classify,
    settle_owners,
)
from ukrscisumm.fetch import stored_name
from ukrscisumm.models import RoleSignals
from ukrscisumm.pipeline import Layers, document_id, load_stage, silver_docs
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, save_json

TITLES = {
    "Автореферат Ю.Боснюк.pdf": "Боснюк Юлія Павлівна Автореферат дисертації на здобуття",
    "Дисертація Боснюк Ю.П..pdf": "Боснюк Юлія Павлівна Дисертація на здобуття ступеня",
    "Боснюк О.П._автореф..pdf": "Боснюк Оксана Павлівна Автореферат дисертації на здобуття",
    "Боснюк О.П._дисертація.pdf": "Боснюк Оксана Павлівна Дисертація на здобуття ступеня",
    "Відгук_Носік.pdf": "ВІДГУК офіційного опонента на дисертацію Боснюк",
    "Ткачівська_дисертація.pdf": "Ткачівська Марія Романівна Дисертація на здобуття ступеня",
    "aref_Ткачівська.pdf": "Ткачівська Марія Романівна Автореферат дисертації на здобуття",
    "Сиюшов автореф.pdf": "Сіюшов Денис Юрійович Автореферат дисертації на здобуття",
}
ITEMS = {
    "onua-1": (
        "Боснюк, Юлія Павлівна",
        "2026-11-18T20:16:00+00:00",
        [
            "Автореферат Ю.Боснюк.pdf",
            "Дисертація Боснюк Ю.П..pdf",
            "Відгук_Носік.pdf",
            "Боснюк О.П._автореф..pdf",
        ],
    ),
    "onua-2": (
        "Боснюк, Оксана Павлівна",
        "2026-11-18T20:17:00+00:00",
        ["Боснюк О.П._автореф..pdf", "Боснюк О.П._дисертація.pdf"],
    ),
    "ekhnuir-1": (
        "Ткачівська, Марія Романівна",
        "2026-11-17T20:10:00+00:00",
        ["Ткачівська_дисертація.pdf", "vidguk_mizin.pdf"],
    ),
    "ekhnuir-2": (
        "Ткачівська, Марія Романівна",
        "2026-11-17T20:11:00+00:00",
        ["aref_Ткачівська.pdf"],
    ),
    "onua-3": (
        "Сіюшов, Денис Юрійович",
        "2026-11-18T20:12:00+00:00",
        ["Сиюшов автореф.pdf", "Дисертація_Сіюшов.doc"],
    ),
    "ela-1": ("Сирватка, Василь Ярославович", "2026-11-19T21:41:00+00:00", []),
}


def sha_of(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def fake_signals(path: Path, description: str) -> RoleSignals:
    """Answer like poppler would for the synthetic bronze files, without reading them."""
    is_dissertation = "дисертація" in path.name.lower()
    return RoleSignals(
        file=path.name,
        description=description,
        pages=200 if is_dissertation else 20,
        title=TITLES.get(path.name),
        error=None,
    )


@pytest.fixture
def bronze(layers: Layers, monkeypatch: pytest.MonkeyPatch) -> Layers:
    """Bronze items mirroring the witnesses: a shared autoreferat of Боснюк О. П., a split pair
    of Ткачівська, a dissertation only as .doc and an item without files."""
    for item, (author, fetched_at, files) in ITEMS.items():
        folder = layers.bronze / item
        save_json(
            folder / "item.json", {"metadata": {"dc.contributor.author": [{"value": author}]}}
        )
        save_json(folder / "bitstreams.json", [{"name": name} for name in files])
        receipt = {
            "given_url": f"https://hdl.handle.net/1/{item}",
            "handle_url": f"https://example.org/handle/1/{item}",
            "handle": f"1/{item}",
            "item_uuid": f"uuid-{item}",
            "api_base": "https://example.org/server/api",
            "fetched_at": fetched_at,
            "files": [
                {"name": name, "bytes": 1, "sha256": sha_of(name), "md5_ok": True} for name in files
            ],
        }
        save_json(folder / "receipt.json", receipt)
    monkeypatch.setattr(classify, "read_signals", fake_signals)
    monkeypatch.setattr(load_settings().pipeline, "workers", 1)
    return layers


def test_decide_role_on_witness_signals(
    witness_signals: dict[str, tuple[RoleSignals, str]],
) -> None:
    roles = {case: decide_role(signals).role for case, (signals, _) in witness_signals.items()}
    assert roles == {case: expected for case, (_, expected) in witness_signals.items()}


def test_page_count_confirms_but_never_decides(
    witness_signals: dict[str, tuple[RoleSignals, str]],
) -> None:
    signals, _ = witness_signals["page count alone decides nothing"]
    decision = decide_role(signals)
    assert decision.decided_by is None
    assert decision.votes["pages"] == "autoreferat"
    short, _ = witness_signals["too short to be a dissertation"]
    assert decide_role(short).decided_by == "pages"


@pytest.mark.parametrize(
    ("file", "title"),
    [
        (
            "Реферат_Буряк.pdf",
            "БУРЯК КАТЕРИНА МИХАЙЛІВНА УДК 343. Реферат дисертації на здобуття наукового "
            "ступеня доктора юридичних наук Одеса – 2025",
        ),
        ("Демедюк С.В._реферат_2026.pdf", None),
    ],
)
def test_a_referat_of_a_doctoral_dissertation_is_an_autoreferat(
    file: str, title: str | None
) -> None:
    signals = RoleSignals(
        file=file, description="", pages=42, title=title, error=None, role_guess=None
    )
    decision = decide_role(signals)
    assert decision.role == "autoreferat"
    assert decision.decided_by == ("title" if title else "name")


def test_role_guess_votes_only_for_a_single_pdf() -> None:
    signals = RoleSignals(
        file="file.pdf", description="", pages=24, title=None, error=None, role_guess=None
    )
    assert decide_role(signals).role == "other"


def test_author_on_title_compares_the_first_initial() -> None:
    title = "Одеський університет БОСНЮК ОКСАНА ПАВЛІВНА УДК 347 Правові засади"
    assert author_on_title(title, "Боснюк, Оксана Павлівна")
    assert author_on_title(title, "Боснюк О. П.")
    assert not author_on_title(title, "Боснюк, Юлія Павлівна")
    assert author_on_title("О. П. Боснюк Правові засади", "Боснюк, Оксана Павлівна")
    assert not author_on_title(None, "Боснюк, Оксана Павлівна")
    academy = "ЮРИДИЧНА АКАДЕМІЯ» БОСНЮК ОКСАНА ПАВЛІВНА УДК 349.422.2"
    assert not author_on_title(academy, "Боснюк, Юлія Павлівна")


def holder(item: str, file: str, sha256: str, author: str, fetched_at: str) -> Holder:
    return Holder(
        item=item,
        file=file,
        sha256=sha256,
        description="",
        authors=(author,),
        fetched_at=fetched_at,
        role_guess=None,
    )


def test_resolve_owner_prefers_the_author_on_the_title_page() -> None:
    sha256 = sha_of("shared")
    holders = [
        holder("onua-24723", "a.pdf", sha256, "Боснюк, Юлія Павлівна", "2026-01-01"),
        holder("onua-27833", "b.pdf", sha256, "Боснюк, Оксана Павлівна", "2026-01-02"),
    ]
    owner, owned_by = resolve_owner(holders, "БОСНЮК Оксана Павлівна Автореферат дисертації")
    assert (owner.item, owned_by) == ("onua-27833", "author")
    owner, owned_by = resolve_owner(holders, None)
    assert (owner.item, owned_by) == ("onua-24723", "fetched_at")


def test_settle_owners_picks_the_item_that_becomes_one_to_one() -> None:
    title = "Автореферат дисертації на здобуття ступеня"
    shared = [
        holder("item-x", "aref.pdf", sha_of("aref"), "Іванов, Іван", "2026-01-02"),
        holder("item-y", "aref.pdf", sha_of("aref"), "Іванов, Іван", "2026-01-01"),
    ]
    own = {
        name: [holder(item, f"{name}.pdf", sha_of(name), "Іванов, Іван", "2026-01-01")]
        for name, item in (("dx", "item-x"), ("dy", "item-y"), ("ay", "item-y"))
    }
    documents = {document_id(sha_of("aref")): shared} | {
        document_id(sha_of(name)): holders for name, holders in own.items()
    }
    records = {
        document_id(sha_of("aref")): build_record(shared, shared[1], "fetched_at", 20, title, None),
        document_id(sha_of("dx")): build_record(
            own["dx"], own["dx"][0], "only", 200, "Дисертація на здобуття", None
        ),
        document_id(sha_of("dy")): build_record(
            own["dy"], own["dy"][0], "only", 200, "Дисертація на здобуття", None
        ),
        document_id(sha_of("ay")): build_record(own["ay"], own["ay"][0], "only", 20, title, None),
    }
    changed = settle_owners(records, documents)
    assert [(record.owner, record.also_in, record.owned_by) for record in changed] == [
        ("item-x", ["item-y"], "role_counts")
    ]


def test_classify_collapses_shared_pdf_and_keeps_singletons(bronze: Layers) -> None:
    run_classify(bronze.root)
    shared = load_json(
        bronze.documents / document_id(sha_of("Боснюк О.П._автореф..pdf")) / "document.json"
    )
    assert (shared["owner"], shared["also_in"], shared["owned_by"]) == (
        "onua-2",
        ["onua-1"],
        "author",
    )
    assert len(list(bronze.documents.iterdir())) == 9
    assert len(silver_docs(bronze)) == 7
    assert not list(bronze.quarantine.glob("*.json"))
    assert not (bronze.silver / "onua-1").exists()
    roles = {
        load_json(path)["file"]: load_json(path)["role"]
        for path in bronze.documents.glob("d-*/document.json")
        if load_json(path)["owner"] == "onua-1"
    }
    assert sorted(roles.values()) == ["autoreferat", "dissertation", "review"]


def test_classify_second_run_skips_and_refresh_reprocesses(bronze: Layers) -> None:
    run_classify(bronze.root)
    run_classify(bronze.root)
    assert {o["status"] for o in load_stage(bronze, "classify")} == {"skipped_existing"}
    run_classify(bronze.root, should_refresh=True)
    assert {o["status"] for o in load_stage(bronze, "classify")} == {"ok", "skipped"}


def test_title_page_repairs_shifted_cyrillic(monkeypatch: pytest.MonkeyPatch) -> None:
    title = "Автореферат дисертації на здобуття наукового ступеня кандидата юридичних наук " * 2
    shifted = "".join(chr(ord(char) - 0x1D6) if "а" <= char <= "я" else char for char in title)
    monkeypatch.setattr(classify, "pdftotext", lambda *args, **kwargs: [shifted])
    page = classify.title_page(Path("aref.pdf"))
    assert page is not None and page.startswith("Автореферат дисертації")


def test_catalog_lists_every_bronze_file_and_marks_the_owner(bronze: Layers) -> None:
    run_classify(bronze.root)
    catalog = run_catalog_frame(bronze)
    assert catalog.height == 12
    formats = dict(catalog.group_by("format").len().iter_rows())
    assert formats == {"pdf": 9 + 1, "doc": 1, "none": 1}
    doc = catalog.filter(format="doc").row(0, named=True)
    assert doc["doc_id"] is None and doc["item"] == "onua-3"
    shared = catalog.filter(file="Боснюк О.П._автореф..pdf").sort("item")
    assert shared["is_owner"].to_list() == [False, True]
    assert shared["owner"].to_list() == ["onua-2", "onua-2"]
    assert shared["also_in"].to_list() == [["onua-2"], ["onua-1"]]
    assert set(catalog.filter(pl.col("doc_id").is_not_null())["status"]) <= {
        "incomplete",
        "skipped",
    }


def run_catalog_frame(layers: Layers) -> pl.DataFrame:
    run_catalog(layers.root)
    return pl.read_parquet(layers.silver / "_catalog.parquet")


def test_classify_reads_a_long_named_pdf_from_its_stored_name(
    layers: Layers, monkeypatch: pytest.MonkeyPatch
) -> None:
    long = (
        "Зінченко В. А. Стратегічне управління конкурентною боротьбою підприємств на зовнішніх "
        "ринках (на прикладі тракторосільгосп-машинобудування) дисертація.pdf"
    )
    folder = layers.bronze / "hneu-1"
    save_json(folder / "item.json", {"metadata": {}})
    save_json(folder / "bitstreams.json", [{"name": long}])
    save_json(
        folder / "receipt.json",
        {
            "given_url": "https://hdl.handle.net/1/hneu-1",
            "handle_url": "https://example.org/handle/1/hneu-1",
            "handle": "1/hneu-1",
            "item_uuid": "uuid-hneu-1",
            "api_base": "https://example.org/server/api",
            "fetched_at": "2026-11-18T20:16:00+00:00",
            "files": [{"name": long, "bytes": 1, "sha256": sha_of(long), "md5_ok": True}],
        },
    )
    read: list[str] = []

    def signals_of(path: Path, description: str) -> RoleSignals:
        read.append(path.name)
        return RoleSignals(
            file=path.name, description=description, pages=200, title=None, error=None
        )

    monkeypatch.setattr(classify, "read_signals", signals_of)
    monkeypatch.setattr(load_settings().pipeline, "workers", 1)
    run_classify(layers.root)
    record = load_json(layers.documents / document_id(sha_of(long)) / "document.json")
    assert read == [stored_name(long)]
    assert (record["file"], record["role"]) == (long, "dissertation")
