import socket
from pathlib import Path

import pytest

from ukrscisumm.document import Document
from ukrscisumm.pipeline import Layers
from ukrscisumm.storage import write_pages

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


@pytest.fixture
def layers(tmp_path: Path) -> Layers:
    """Empty data layers in a temporary folder."""
    return Layers(tmp_path)


@pytest.fixture
def silver_document(layers: Layers) -> str:
    """A document in silver with synthetic clean pages of both files; returns its id."""
    doc_id = "test-1"
    folder = layers.silver / doc_id
    write_pages(folder / "dissertation.clean.jsonl", DISSERTATION_PAGES)
    write_pages(folder / "autoreferat.clean.jsonl", AUTOREFERAT_PAGES)
    (folder / "roles.json").write_text("{}", encoding="utf-8")
    return doc_id


@pytest.fixture
def dissertation_document(layers: Layers, silver_document: str) -> Document:
    """The synthetic dissertation as a Document."""
    return Document(layers.silver / silver_document / "dissertation.clean.jsonl")


@pytest.fixture
def autoreferat_document(layers: Layers, silver_document: str) -> Document:
    """The synthetic autoreferat as a Document."""
    return Document(layers.silver / silver_document / "autoreferat.clean.jsonl")


@pytest.fixture(autouse=True)
def reject_network_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail ordinary tests if any code attempts an outbound network connection."""

    def reject_connection(*arguments: object, **options: object) -> None:
        raise AssertionError(
            "Unit tests must not access the network or download model artifacts"
        )

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket, "create_connection", reject_connection)
