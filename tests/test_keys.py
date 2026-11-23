import pytest

from ukrscisumm.keys import (
    are_authors_compatible,
    author_key,
    fold_word,
    key_initials,
    key_surname,
    title_key,
    udc_key,
)


@pytest.mark.parametrize(
    "name",
    [
        "Мічурін, Євген Олександрович",
        "Мічурін Є. О.",
        "Є. О. Мічурін",
        "МІЧУРІН ЄВГЕН ОЛЕКСАНДРОВИЧ",
    ],
)
def test_author_key_is_equal_for_full_initial_and_russian_forms(name: str) -> None:
    assert author_key(name) == author_key("Мічурін, Євген Олександрович")


def test_russian_form_is_compatible_not_equal_for_olexandr() -> None:
    ukrainian = author_key("Мічурін, Євген Олександрович")
    russian = author_key("Мичурин Евгений Александрович")
    assert ukrainian and russian and ukrainian != russian
    assert are_authors_compatible(ukrainian, russian)


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Сушко-Безденежних, Марія Григорівна", "сушко-безденежніх|мг"),
        ("Сушко-Безденежних, М. Г.", "сушко-безденежніх|мг"),
        ("Сушко-Безденежных Мария Григорьевна", "сушко-безденежніх|мг"),
        ("Біла-Тюріна, Юлія", "біла-тюріна|ю"),
        ("Мусаєва, Росала Шахін кизи", "мусаева|рш"),
    ],
)
def test_author_key_handles_compound_surnames_and_particles(name: str, key: str) -> None:
    assert author_key(name) == key


def test_author_key_without_a_surname_is_none() -> None:
    assert author_key("") is None
    assert author_key(None) is None


def test_fold_word_merges_russian_spellings() -> None:
    assert fold_word("Мичурин") == fold_word("Мічурін")
    assert fold_word("Безденежных") == fold_word("Безденежних")
    assert fold_word("Об’єкт") == fold_word("Объект".replace("ъ", "'"))


def test_same_surname_and_patronymic_is_incompatible_by_initials() -> None:
    boris = author_key("Боснюк Юлія Павлівна")
    oksana = author_key("Боснюк Оксана Павлівна")
    assert boris and oksana
    assert key_surname(boris) == key_surname(oksana)
    assert key_initials(boris) == "юп"
    assert not are_authors_compatible(boris, oksana)


def test_missing_and_similar_initials_are_compatible() -> None:
    assert are_authors_compatible("петренко|", "петренко|ор")
    assert are_authors_compatible("петренко|ор", "петренко|ар")
    assert not are_authors_compatible("петренко|ор", "іваненко|ор")


def test_title_key_ignores_quotes_and_the_dissertation_suffix() -> None:
    dissertation = "«Правові засади обігу аграрних розписок»: дис. … канд. юрид. наук"
    autoreferat = "Правові засади обігу аграрних розписок : автореф. дис. ... канд. юрид. наук."
    expected = "правові засади обігу аграрних розписок"
    assert title_key(dissertation) == title_key(autoreferat) == expected
    assert title_key("") is None


def test_udc_key_takes_the_main_number() -> None:
    assert udc_key("546.302-386+547.77") == "546.302"
    assert udc_key("(477)") is None
