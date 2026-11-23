from typing import Any

import polars as pl
import pytest

from ukrscisumm.prefilter import CATALOG_COLUMNS, TEXT_COLUMNS, flag_candidates

CASES: list[tuple[str, dict[str, str], bool, str]] = [
    (
        "kme doctor type",
        {"type": "dc.type.doctorNASU", "titles": "Матричні зображення скінченних груп"},
        True,
        "dissertation",
    ),
    (
        "btu citation of an autoreferat with type Other",
        {
            "type": "Other",
            "titles": "Облік і аналіз прибутку підприємств",
            "bibliographic": "Дергільова Г. С. Облік і аналіз: автореф. дис. ... канд. екон. наук",
            "collection_path": "Дисертації > 08.06.04 – Бухгалтерський облік",
        },
        True,
        "autoreferat",
    ),
    (
        "onua council collection with type Thesis",
        {
            "type": "Thesis",
            "titles": "Загальнотеоретична характеристика форм правового виховання",
            "collection_path": "Ради > Спеціалізована вчена рада Д 41.086.01",
        },
        True,
        "unknown",
    ),
    (
        "old specialty code collection",
        {
            "type": "Other",
            "titles": "Трансформація електорального простору",
            "collection_path": "Кафедра > 23.00.02",
        },
        True,
        "unknown",
    ),
    (
        "ela.kpi degree fields",
        {
            "type": "Other",
            "titles": "Векторне керування асинхронними двигунами",
            "degree": "candidate | кандидат технічних наук",
            "collection_path": "Автореферати (доступ у чит. залі № 6.6 НТБ)",
        },
        True,
        "dissertation",
    ),
    (
        "autoreferat collection without own markers",
        {"titles": "Розвиток самосвідомості", "collection_path": "Автореферати"},
        True,
        "autoreferat",
    ),
    (
        "degree phrase in the title",
        {"titles": "Право на житло : на здобуття наукового ступеня кандидата юридичних наук"},
        True,
        "unknown",
    ),
    (
        "vntu conference theses",
        {"type": "Thesis", "titles": "Методи оптимізації мереж", "collection_path": "Тези"},
        False,
        "unknown",
    ),
    (
        "master thesis mentioning a dissertation in the abstract",
        {
            "type": "Master thesis",
            "titles": "Ономастичні реалії",
            "abstract": "Матеріали дисертації М. Іваненка використано у роботі",
        },
        False,
        "unknown",
    ),
    (
        "student collection with a bibliographic mention",
        {
            "titles": "Музика у візантійській культурі",
            "bibliographic": "на правах рукопису",
            "collection_path": "Магістри Філол. ф-т",
        },
        False,
        "dissertation",
    ),
    (
        "collection holding both kinds",
        {
            "titles": "Розвиток В.О. Сухомлинським теорії",
            "collection_path": "Дисертації та автореферати дисертацій",
        },
        True,
        "unknown",
    ),
    (
        "kingu dissertation under «Кваліфікаційні роботи»",
        {
            "type": "Book",
            "titles": "Фінансова безпека регіонів України",
            "bibliographic": "автореф. дис. ... канд. екон. наук",
            "collection_path": "Кваліфікаційні роботи > Автореферати",
        },
        True,
        "autoreferat",
    ),
    (
        "graduation works collection",
        {
            "titles": "Формування фізичної культури",
            "abstract": "У дисертаційних дослідженнях розглянуто",
            "collection_path": "Кваліфікаційні випускні роботи здобувачів",
        },
        False,
        "unknown",
    ),
    (
        "university council secretariat",
        {
            "type": "Article",
            "titles": "Засади діяльності",
            "collection_path": "Секретаріат вченої ради",
        },
        False,
        "unknown",
    ),
    (
        "kingu abstract in event materials",
        {
            "type": "Abstract",
            "titles": "Рівні та компетенції військового лідера",
            "collection_path": "Матеріали наукових заходів > 2025 рік",
        },
        False,
        "unknown",
    ),
    (
        "nncise summary of a dissertation",
        {"type": "Other", "titles": "Реферат дисертації на здобуття наукового ступеня доктора"},
        True,
        "autoreferat",
    ),
    (
        "nfe conference abstract",
        {
            "type": "Abstract",
            "titles": "Питання охорони майнових прав",
            "collection_path": "Тези доповідей > Тези міжнародних конференцій",
        },
        False,
        "unknown",
    ),
    (
        "nfe autoreferat typed Abstract",
        {
            "type": "Abstract",
            "titles": "Управління майном дитини",
            "collection_path": "Кваліфікаційні наукові праці > Автореферати дисертацій",
        },
        True,
        "autoreferat",
    ),
    (
        "bare Abstract type alone",
        {"type": "Abstract", "titles": "Методи навчання"},
        True,
        "unknown",
    ),
    (
        "review of an autoreferat",
        {"type": "Article", "titles": "Відгук на автореферат дисертації Срібної Ю.А."},
        False,
        "autoreferat",
    ),
    (
        "pedagogy dissertation about master students",
        {
            "type": "Дисертація",
            "titles": "Підготовка магістрів педагогіки",
            "collection_path": "Студентам",
        },
        True,
        "dissertation",
    ),
]


def catalog_of(rows: list[dict[str, str]]) -> pl.DataFrame:
    """Build a catalog with every column, empty where a row gives none."""
    columns = dict.fromkeys(CATALOG_COLUMNS + TEXT_COLUMNS)
    return pl.DataFrame(
        [{column: row.get(column, "") for column in columns} for row in rows],
        schema={column: pl.String for column in columns},
    )


@pytest.mark.parametrize(("case", "row", "is_candidate", "role"), CASES, ids=[c[0] for c in CASES])
def test_flag_candidates(case: str, row: dict[str, str], is_candidate: bool, role: str) -> None:
    flagged = flag_candidates(catalog_of([row])).row(0, named=True)
    assert flagged["is_candidate"] == is_candidate
    assert flagged["role_guess"] == role


def test_flag_candidates_lists_fired_signals() -> None:
    row: dict[str, Any] = {
        "type": "Автореферат",
        "titles": "Тема",
        "collection_path": "Спеціалізована вчена рада К 64.051.25",
    }
    flagged = flag_candidates(catalog_of([row])).row(0, named=True)
    assert flagged["signals"] == ["type_autoreferat", "place_council"]


def test_flag_candidates_marks_items_that_state_rights() -> None:
    rows = [
        {"type": "Автореферат", "rights": "https://creativecommons.org/licenses/by/4.0/"},
        {"type": "Автореферат"},
    ]
    flagged = flag_candidates(catalog_of(rows))
    assert flagged["has_rights"].to_list() == [True, False]
