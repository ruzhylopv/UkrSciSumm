import pytest

from ukrscisumm.evaluation.numbers import canonical_number, check_numbers, extract_numbers

SOURCE = (
    "Опитано 1 250 респондентів у 2023 році. Точність зросла з 71,5 % до 84,20 %.\n"
    "Навчання тривало 3 години на одному GPU, див. розділ 2.3.1."
)


@pytest.mark.parametrize(
    ("written", "canonical"),
    [
        ("1 250", "1250"),
        ("1 250", "1250"),
        ("1 250", "1250"),
        ("71,5", "71.5"),
        ("71.5", "71.5"),
        ("84,20", "84.2"),
        ("5,0", "5"),
        ("2.3.1", "2.3.1"),
        ("12.05.2020", "12.05.2020"),
    ],
)
def test_equal_values_share_a_canonical_form(written: str, canonical: str) -> None:
    assert canonical_number(written) == canonical


def test_numbers_are_extracted_in_order_with_repeats() -> None:
    assert extract_numbers(SOURCE) == ["1250", "2023", "71.5", "84.2", "3", "2.3.1"]
    assert extract_numbers("3 години, 3 дні") == ["3", "3"]


def test_grouped_thousands_with_a_decimal_part_stay_one_number() -> None:
    assert extract_numbers("сума 1 250,75 грн") == ["1250.75"]


def test_adjacent_numbers_without_groups_of_three_stay_apart() -> None:
    assert extract_numbers("у 2020 році 15 зразків") == ["2020", "15"]


def test_sentence_end_after_a_number_is_not_a_decimal_point() -> None:
    assert extract_numbers("Це сталося у 2020. Далі 5.") == ["2020", "5"]


def test_list_markers_are_not_numbers() -> None:
    summary = "1. Опитано 1 250 осіб.\n 2) Точність 84,2 %.\n- 3. Тривало 3 години."
    assert extract_numbers(summary) == ["1250", "84.2", "3"]


def test_enumeration_after_a_sentence_end_is_not_a_number() -> None:
    summary = "Підтримки немає з 2014 року. 273. Кластери діють; 4) Мережі ростуть на 5 %."
    assert extract_numbers(summary) == ["2014", "5"]


def test_number_ending_a_sentence_before_a_lowercase_word_is_kept() -> None:
    assert extract_numbers("Опитано осіб: 15. зразків було 20.") == ["15", "20"]


def test_number_words_and_derived_values_are_not_found() -> None:
    assert extract_numbers("п'ять зразків, точність зросла вдвічі") == []


def test_supported_and_unsupported_numbers_are_counted() -> None:
    summary = "Опитано 1250 осіб, точність зросла до 84,2 %. Навчання тривало 10 годин."
    assert check_numbers(SOURCE, summary) == {
        "numbers_total": 3,
        "numbers_unsupported": 1,
        "numbers_precision": pytest.approx(2 / 3),
    }


def test_repeated_unsupported_number_counts_each_time() -> None:
    result = check_numbers(SOURCE, "10 годин і ще 10 годин")
    assert (result["numbers_total"], result["numbers_unsupported"]) == (2, 2)


@pytest.mark.parametrize("summary", ["", "Метод працює без чисел."])
def test_summary_without_numbers_has_no_precision(summary: str) -> None:
    assert check_numbers(SOURCE, summary) == {
        "numbers_total": 0,
        "numbers_unsupported": 0,
        "numbers_precision": None,
    }
