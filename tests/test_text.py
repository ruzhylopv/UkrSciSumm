import pytest

from ukrscisumm.degrees import field_for_code, parse_council, parse_degree
from ukrscisumm.glyphs import fix_encoding, fix_glyphs, fix_latin_i, is_broken, is_misdecoded
from ukrscisumm.text import cyrillic_ratio, is_ukrainian, squash, strip_name, translit, unspace


def test_squash_collapses_whitespace() -> None:
    assert squash("  a\n\tb   c ") == "a b c"


def test_unspace_joins_letter_spaced_words() -> None:
    assert unspace("А В Т О Р Е Ф Е Р А Т дисертації") == "АВТОРЕФЕРАТ дисертації"
    assert unspace("а б в") == "а б в"


@pytest.mark.parametrize(
    ("ukrainian", "latin"),
    [("Близнюк", "blyzniuk"), ("Згурівка", "zghurivka"), ("Юрій Яковенко", "yurii yakovenko")],
)
def test_translit_follows_kmu_2010(ukrainian: str, latin: str) -> None:
    assert translit(ukrainian) == latin


def test_strip_name_keeps_inner_quotes() -> None:
    assert strip_name("– «Полтавський університет».") == "Полтавський університет"
    assert strip_name("ТОВ «Полтава»") == "ТОВ «Полтава»"


def test_is_ukrainian_rejects_russian() -> None:
    assert is_ukrainian("Іваненко Петро")
    assert not is_ukrainian("Сыроежкин Эдуард")
    assert not is_ukrainian("Smith")


def test_cyrillic_ratio_of_empty_text_is_zero() -> None:
    assert cyrillic_ratio("") == 0
    assert cyrillic_ratio("аб cd") == 0.5


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ("ÓÊÐÀ¯ÍÑÜÊÈÉ ÍÀÓÊÎÂÎ-ÄÎÑË²ÄÍÈÉ ²ÍÑÒÈÒÓÒ", "УКРАЇНСЬКИЙ НАУКОВО-ДОСЛІДНИЙ ІНСТИТУТ"),
        (
            "Õàðê³âñüêèé íàóêîâî-äîñë³äíèé ³íñòèòóò – 2007 ð.",
            "Харківський науково-дослідний інститут – 2007 р.",
        ),
        ("\x93Ïðèìåíåíèå ëàçåðîâ\x94", "“Применение лазеров”"),
    ],
)
def test_fix_encoding_reads_cp1251_cyrillic_shown_as_cp1252(page: str, expected: str) -> None:
    assert is_misdecoded(page)
    assert fix_encoding(page) == expected


@pytest.mark.parametrize(
    "page",
    [
        "PÉCSI TUDOMÁNYEGYETEM BÖLCSÉSZETTUDOMÁNYI KAR Pszichológia Doktori Iskola",
        "Український науково-дослідний інститут",
        "Résumé",
    ],
)
def test_fix_encoding_leaves_latin_with_accents_and_healthy_cyrillic(page: str) -> None:
    assert not is_misdecoded(page)
    assert fix_encoding(page) == page


def test_fix_glyphs_repairs_shifted_cyrillic() -> None:
    broken = "".join(chr(ord(char) - 0x1D6) for char in "текст")
    assert is_broken(broken)
    assert fix_glyphs(broken) == "текст"
    assert not is_broken("текст text")


def test_parse_degree_reads_level_and_field() -> None:
    assert parse_degree("на здобуття ступеня кандидата історичних наук") == (
        "candidate",
        "історичні науки",
    )
    assert parse_degree("ступеня доктора філософії") == ("phd", None)
    assert parse_degree("без ступеня") == (None, None)


def test_parse_council_normalizes_code() -> None:
    assert parse_council("рада Д64.051.13 при університеті") == "Д 64.051.13"
    assert parse_council("немає") is None


def test_field_for_code_handles_old_and_new_codes() -> None:
    assert field_for_code("07.00.01")[0] == "історичні науки"
    assert field_for_code("091")[0] == "Біологія"
    assert field_for_code(None) == (None, None)


def test_fix_latin_i_repairs_cyrillic_words_only() -> None:
    assert fix_latin_i("Змiст\nРОЗДIЛ 1. ЛIТЕРАТУРИ") == "Зміст\nРОЗДІЛ 1. ЛІТЕРАТУРИ"
    assert fix_latin_i("Дисертацiя на здобуття, фiлософiї") == "Дисертація на здобуття, філософії"
    assert fix_latin_i("Wikipedia i IEEE, розділ I і II, Pi-мезон") == (
        "Wikipedia i IEEE, розділ I і II, Pi-мезон"
    )
