import hashlib
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.document import Document
from ukrscisumm.models import DocumentRecord, DocumentRoles, RoleSignals
from ukrscisumm.pipeline import Layers, document_id
from ukrscisumm.storage import save_json, write_pages

DISSERTATION_PAGES = [
    "АНОТАЦІЯ\nТекст анотації українською мовою.\nABSTRACT\nEnglish abstract text.",
    "ЗМІСТ\n"
    "ВСТУП ........ 3\n"
    "РОЗДІЛ 1. ОГЛЯД ЛІТЕРАТУРИ ........ 4\n"
    "1.1. Історія питання ........ 4\n"
    "Висновки до розділу 1 ........ 5\n"
    "РОЗДІЛ 2. РЕЗУЛЬТАТИ ДОСЛІДЖЕННЯ ........ 6\n"
    "2.1. Методи ........ 6\n"
    "Висновки до розділу 2 ........ 7\n"
    "ВИСНОВКИ ........ 8\n"
    "СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ ........ 9",
    "ВСТУП\nАктуальність теми дослідження.",
    "РОЗДІЛ 1\nОГЛЯД ЛІТЕРАТУРИ\n1.1. Історія питання\n\nТекст першого підрозділу.",
    "Висновки до розділу 1\nПерший розділ показав.",
    "РОЗДІЛ 2\nРЕЗУЛЬТАТИ ДОСЛІДЖЕННЯ\n2.1. Методи\n\nТекст про методи.",
    "Висновки до розділу 2\nДругий розділ показав.",
    "ВИСНОВКИ\n1. Перший висновок.\n2. Другий висновок.",
    "СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ\n1. Джерело.",
]
AUTOREFERAT_PAGES = [
    "ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ\nДисертація складається зі вступу, двох розділів, висновків.",
    "ОСНОВНИЙ ЗМІСТ РОБОТИ\n"
    "У вступі обґрунтовано актуальність.\n"
    "У першому розділі розглянуто літературу.\n"
    "У другому розділі наведено результати.",
    "ВИСНОВКИ\n1. Перший.\n2. Другий.",
    "СПИСОК ОПУБЛІКОВАНИХ ПРАЦЬ\n1. Стаття.",
    "АНОТАЦІЯ\nТекст анотації.\nABSTRACT\nAbstract text.",
]

SILVER_DOCUMENTS = {"dissertation": "d-000000000001", "autoreferat": "d-000000000002"}


@pytest.fixture
def layers(tmp_path: Path) -> Layers:
    """Empty data layers in a temporary folder."""
    return Layers(tmp_path)


@pytest.fixture
def silver_document(layers: Layers) -> str:
    """An item in silver owning a dissertation and an autoreferat with synthetic clean pages in
    their document folders; returns the item id."""
    item = "test-1"
    pages = {"dissertation": DISSERTATION_PAGES, "autoreferat": AUTOREFERAT_PAGES}
    for role, doc_id in SILVER_DOCUMENTS.items():
        write_pages(layers.documents / doc_id / "clean.jsonl", pages[role])
    roles = DocumentRoles(
        doc_id=item,
        counts={"dissertation": 1, "autoreferat": 1},
        files=[],
        documents=SILVER_DOCUMENTS,
    )
    save_json(layers.silver / item / "roles.json", roles)
    return item


@pytest.fixture
def dissertation_document(layers: Layers, silver_document: str) -> Document:
    """The synthetic dissertation as a Document."""
    return Document(layers.documents / SILVER_DOCUMENTS["dissertation"] / "clean.jsonl")


@pytest.fixture
def autoreferat_document(layers: Layers, silver_document: str) -> Document:
    """The synthetic autoreferat as a Document."""
    return Document(layers.documents / SILVER_DOCUMENTS["autoreferat"] / "clean.jsonl")


def signals(
    file: str,
    pages: int | None,
    title: str | None = None,
    description: str = "",
    role_guess: str | None = None,
) -> RoleSignals:
    """Build the classification signals of one synthetic PDF."""
    return RoleSignals(
        file=file,
        description=description,
        pages=pages,
        title=title,
        error=None,
        role_guess=role_guess,
    )


WITNESS_SIGNALS = {
    "admin: autoreferat by Ref_ name (onua-27843)": (
        signals("Ref_Кузнєцов.pdf", 43),
        "autoreferat",
    ),
    "admin: department conclusion of 22 pages (onua-27843)": (
        signals(
            "Висновок кафедри.pdf",
            22,
            "ВИСНОВОК кафедри цивільного права про наукову новизну дисертації Кузнєцова",
        ),
        "other",
    ),
    "admin: registration card by name (onua-27843)": (
        signals("Облікова картка дисертації.pdf", 2),
        "other",
    ),
    "admin: council decision naming the dissertation (onua-27843)": (
        signals(
            "Рішення_ДР_Кузнєцов.pdf",
            3,
            "РІШЕННЯ разової спеціалізованої вченої ради про присудження ступеня доктора "
            "філософії. Дисертація Кузнєцова виконана на кафедрі",
        ),
        "other",
    ),
    "admin: the dissertation itself (onua-27843)": (
        signals("Diss_Кузнєцов.pdf", 220, "Кваліфікаційна наукова праця на правах рукопису"),
        "dissertation",
    ),
    "cross-item autoreferat (ekhnuir-16515)": (
        signals("aref_Ткачівська.pdf", 20, "Автореферат дисертації на здобуття ступеня"),
        "autoreferat",
    ),
    "Russian file name (ekhnuir-12205)": (
        signals("Диссер_Сушко-Безденежных.pdf", 210),
        "dissertation",
    ),
    "not a dissertation (ekhnuir-23750)": (
        signals("Гордієнко_диплом.pdf", 60, "ДИПЛОМНА РОБОТА на тему лютеранство в Німеччині"),
        "other",
    ),
    "review by name": (signals("Відгук_Бабін.pdf", 6), "review"),
    "autoreferat by _AKD suffix": (signals("Petrenko_AKD.pdf", 24), "autoreferat"),
    "dissertation by _KD suffix": (signals("Petrenko_KD.pdf", 180), "dissertation"),
    "page count alone decides nothing": (signals("scan.pdf", 22), "other"),
    "too short to be a dissertation": (
        signals("Дисертація.pdf", 50, "Дисертація на здобуття ступеня"),
        "other",
    ),
    "transliterated dissertation name (kpi)": (
        signals("dysertatsiia_2025_Gao_Liang_Implementation.pdf", 285, "THESIS"),
        "dissertation",
    ),
    "transliterated title part too short (kpi)": (
        signals("tytul_dysertatsiia_2023_Malik.pdf", 20),
        "other",
    ),
    "reviewer's review of a PhD dissertation": (
        signals(
            "vysnovok_retsenzenta_Hrechko.pdf",
            10,
            "РЕЦЕНЗІЯ рецензента, кандидата технічних наук, доцента ГРЕЧКО Олександра "
            "Михайловича на дисертаційну роботу",
        ),
        "review",
    ),
    "autoreferat without a title page": (
        signals("abstract-by-Bondarenko.pdf", 41, "1 ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ Актуальність"),
        "autoreferat",
    ),
    "role_guess of an item's single PDF": (
        signals("file.pdf", 24, role_guess="autoreferat"),
        "autoreferat",
    ),
}


def title_page(role: str, author: str, title: str, degree: str, council: str, date: str) -> str:
    """Write a synthetic title page; only an autoreferat states the council and defense date."""
    if role == "dissertation":
        return (
            f"Міністерство освіти і науки України\nКваліфікаційна наукова праця на правах "
            f"рукопису\n{author}\nУДК 347.1\n{title}\nДисертація на здобуття наукового "
            f"ступеня {degree}\nНауковий керівник Петренко Петро Петрович"
        )
    return (
        f"Міністерство освіти і науки України\n{author}\nУДК 347.1\n{title}\nАвтореферат "
        f"дисертації на здобуття наукового ступеня {degree}\nНауковий керівник Петренко Петро "
        f"Петрович\nЗахист відбудеться {date} на засіданні спеціалізованої вченої ради {council}"
    )


SILVER_CASES: list[dict[str, Any]] = [
    {
        "case": "split pair across two items",
        "owner": "ekhnuir-2",
        "role": "autoreferat",
        "author": "Ткачівська Марія Романівна",
        "title": "Культурно-емотивні закономірності відтворення лексики",
        "degree": "кандидата філологічних наук",
    },
    {
        "case": "split pair across two items",
        "owner": "ekhnuir-1",
        "role": "dissertation",
        "author": "Ткачівська Марія Романівна",
        "title": "Культурно-емотивні закономірності відтворення лексики",
        "degree": "кандидата філологічних наук",
    },
    {
        "case": "same author, two works",
        "owner": "ekhnuir-3",
        "role": "dissertation",
        "author": "Мічурін Євген Олександрович",
        "title": "Цивільний договір як один із засобів реалізації права на житло",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "same author, two works",
        "owner": "ekhnuir-4",
        "role": "autoreferat",
        "author": "Мічурін Євген Олександрович",
        "title": "Обмеження майнових прав фізичних осіб",
        "degree": "доктора юридичних наук",
    },
    {
        "case": "same surname and patronymic, shared PDF",
        "owner": "onua-2",
        "also_in": ["onua-1"],
        "role": "autoreferat",
        "author": "Боснюк Оксана Павлівна",
        "title": "Правові засади видачі, обігу та виконання аграрних розписок",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "same surname and patronymic, shared PDF",
        "owner": "onua-2",
        "role": "dissertation",
        "author": "Боснюк Оксана Павлівна",
        "title": "Правові засади видачі, обігу та виконання аграрних розписок",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "same surname and patronymic, shared PDF",
        "owner": "onua-1",
        "role": "autoreferat",
        "author": "Боснюк Юлія Павлівна",
        "title": "Правове регулювання застосування фітосанітарних заходів",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "same surname and patronymic, shared PDF",
        "owner": "onua-1",
        "role": "dissertation",
        "author": "Боснюк Юлія Павлівна",
        "title": "Правове регулювання застосування фітосанітарних заходів",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "admin document next to a dissertation",
        "owner": "onua-3",
        "role": "other",
        "author": "Кузнєцов Іван Іванович",
        "title": "Висновок кафедри про наукову новизну дисертації",
        "degree": "доктора філософії",
    },
    {
        "case": "same-day defenses",
        "owner": "onua-4",
        "role": "autoreferat",
        "author": "Барін Олександр Ігорович",
        "title": "Правові основи податкової системи України",
        "degree": "кандидата юридичних наук",
    },
    {
        "case": "same-day defenses",
        "owner": "onua-5",
        "role": "autoreferat",
        "author": "Стась Ігор Миколайович",
        "title": "Податкове стимулювання підприємництва",
        "degree": "кандидата юридичних наук",
    },
]


@pytest.fixture
def witness_signals() -> dict[str, tuple[RoleSignals, str]]:
    """Signals of synthetic PDFs mirroring the witness cases, with the expected role."""
    return WITNESS_SIGNALS


@pytest.fixture
def silver_corpus(layers: Layers) -> dict[str, DocumentRecord]:
    """Synthetic silver documents mirroring the witness cases: document.json and clean pages
    with a title page per document; returns the records by document id."""
    records = {}
    for n, case in enumerate(SILVER_CASES):
        sha256 = hashlib.sha256(f"{case['case']}:{n}".encode()).hexdigest()
        doc_id = document_id(sha256)
        role = case["role"]
        page = title_page(
            role,
            case["author"],
            case["title"],
            case["degree"],
            "Д 41.086.01",
            "26 жовтня 2018 р.",
        )
        record = DocumentRecord(
            doc_id=doc_id,
            sha256=sha256,
            owner=case["owner"],
            also_in=case.get("also_in", []),
            owned_by="author" if case.get("also_in") else "only",
            file=f"{role}_{n}.pdf",
            pages=200 if role == "dissertation" else 24,
            error=None,
            title_page=" ".join(page.split()),
            role=role,
            decided_by="title",
            votes={"title": role, "name": None, "desc": None, "repository": None, "pages": None},
            conflict=False,
        )
        pages = [page, *(AUTOREFERAT_PAGES if role == "autoreferat" else DISSERTATION_PAGES)]
        save_json(layers.documents / doc_id / "document.json", record)
        write_pages(layers.documents / doc_id / "clean.jsonl", pages)
        records[doc_id] = record
    return records
