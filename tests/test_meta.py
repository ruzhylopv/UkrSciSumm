from ukrscisumm.keys import are_authors_compatible
from ukrscisumm.meta import collect_meta, supervisor_on, title_on, title_year_on, udc_on
from ukrscisumm.models import DocumentMeta, DocumentRecord, MatchKeys
from ukrscisumm.pipeline import TEXT_ROLES, Layers
from ukrscisumm.storage import load_json

DISSERTATION_PAGE = (
    "КИЇВСЬКИЙ НАЦІОНАЛЬНИЙ УНІВЕРСИТЕТ\nКваліфікаційна наукова\nпраця на правах рукопису\n\n"
    "СВІТОВЕНКО ДАРИНА ВІКТОРІВНА\nУДК 349.22\nДИСЕРТАЦІЯ\n\nНа тему:\n\n"
    "«ФОРМИ ТА СПОСОБИ РЕАЛІЗАЦІЇ ПРИНЦИПУ ГЕНДЕРНОЇ\nРІВНОСТІ ЗА ТРУДОВИМ ЗАКОНОДАВСТВОМ»\n\n"
    "Спеціальність 081 – право\n\nНауковий керівник:\nДоктор юридичних наук, доцент\n"
    "Венедіктов Сергій Валентинович\n\nКиїв – 2023"
)
AUTOREFERAT_PAGE = (
    "МІНІСТЕРСТВО ОСВІТИ І НАУКИ УКРАЇНИ\n\nАТРОШЕНКО ОЛЕКСАНДР ОЛЕКСАНДРОВИЧ\n\n"
    "УДК 539.3\n\nАНАЛІЗ КОНСТРУКЦІЙНОЇ МІЦНОСТІ\nСКЛАДЕНИХ ТОНКОСТІННИХ КОНСТРУКЦІЙ\n\n"
    "Спеціальність 05.02.09 – динаміка та міцність машин\n\nАвтореферат\n"
    "дисертації на здобуття наукового ступеня\nкандидата технічних наук\n\nХарків – 2016"
)


def test_title_after_a_lone_dissertation_line_and_on_the_topic_line() -> None:
    assert title_on(DISSERTATION_PAGE, "Світовенко") == (
        "ФОРМИ ТА СПОСОБИ РЕАЛІЗАЦІЇ ПРИНЦИПУ ГЕНДЕРНОЇ РІВНОСТІ ЗА ТРУДОВИМ ЗАКОНОДАВСТВОМ"
    )


def test_title_of_an_autoreferat_stops_at_the_specialty() -> None:
    assert title_on(AUTOREFERAT_PAGE, "Атрошенко") == (
        "АНАЛІЗ КОНСТРУКЦІЙНОЇ МІЦНОСТІ СКЛАДЕНИХ ТОНКОСТІННИХ КОНСТРУКЦІЙ"
    )


def test_title_is_found_without_the_repository_surname_and_with_a_spaced_udc() -> None:
    page = AUTOREFERAT_PAGE.replace("УДК 539.3", "У Д К 539.3")
    assert title_on(page, None) is not None
    assert udc_on(page) == "539.3"


def test_title_stops_before_a_two_digit_specialty_line() -> None:
    page = AUTOREFERAT_PAGE.replace("05.02.09 – динаміка", "07 – Управління")
    assert "07" not in (title_on(page, "Атрошенко") or "")


def test_supervisor_in_full_and_with_initials_and_in_capitals() -> None:
    assert supervisor_on(" ".join(DISSERTATION_PAGE.split())) == "Венедіктов Сергій Валентинович"
    assert supervisor_on("Науковий керівник – ДУДЧЕНКО Валентина Віталіївна, доктор") == (
        "Дудченко Валентина Віталіївна"
    )
    assert supervisor_on("Науковий консультант: д-р хім. наук Фрицький І. О.") == "Фрицький І. О."
    assert supervisor_on("Без керівника Петренко Петро Петрович") is None


def test_udc_is_joined_without_spaces() -> None:
    assert udc_on("Автор\nУДК 546.302 - 386 + 547.77\nНазва") == "546.302-386+547.77"
    assert udc_on("Назва без коду") is None


def test_title_page_year() -> None:
    assert title_year_on("Назва\nХарків – 2018") == 2018
    assert title_year_on("Назва") is None


def metas(layers: Layers, silver_corpus: dict[str, DocumentRecord]) -> dict[str, DocumentMeta]:
    texts = {
        doc_id: record for doc_id, record in silver_corpus.items() if record.role in TEXT_ROLES
    }
    for doc_id in texts:
        collect_meta(layers, doc_id)
    return {
        doc_id: DocumentMeta.model_validate(load_json(layers.documents / doc_id / "meta.json"))
        for doc_id in texts
    }


def keys_of(
    metas_by_doc: dict[str, DocumentMeta], silver_corpus: dict[str, DocumentRecord], owner: str
) -> dict[str, MatchKeys]:
    return {
        record.role: metas_by_doc[doc_id].keys
        for doc_id, record in silver_corpus.items()
        if record.owner == owner and doc_id in metas_by_doc
    }


def test_split_pair_documents_share_author_and_title_keys(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    metas_by_doc = metas(layers, silver_corpus)
    dissertation = keys_of(metas_by_doc, silver_corpus, "ekhnuir-1")["dissertation"]
    autoreferat = keys_of(metas_by_doc, silver_corpus, "ekhnuir-2")["autoreferat"]
    assert dissertation.author_key == autoreferat.author_key == "ткачівска|мр"
    assert dissertation.author_key_pdf == dissertation.author_key_repository
    assert dissertation.title_key == autoreferat.title_key
    assert dissertation.supervisor_key == "петренко|пп"
    assert dissertation.udc_key == "347.1"


def test_same_author_two_works_differ_in_title_key_and_degree(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    metas_by_doc = metas(layers, silver_corpus)
    by_owner = {
        record.owner: metas_by_doc[doc_id]
        for doc_id, record in silver_corpus.items()
        if record.owner in ("ekhnuir-3", "ekhnuir-4")
    }
    candidate, doctoral = by_owner["ekhnuir-3"], by_owner["ekhnuir-4"]
    assert candidate.keys.author_key == doctoral.keys.author_key
    assert candidate.keys.title_key != doctoral.keys.title_key
    assert candidate.degree_level and candidate.degree_level.value == "candidate"
    assert doctoral.degree_level and doctoral.degree_level.value == "doctor"


def test_shared_surname_and_patronymic_give_incompatible_author_keys(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    metas_by_doc = metas(layers, silver_corpus)
    oksana = keys_of(metas_by_doc, silver_corpus, "onua-2")["autoreferat"].author_key
    yuliia = keys_of(metas_by_doc, silver_corpus, "onua-1")["autoreferat"].author_key
    assert oksana and yuliia and oksana != yuliia
    assert not are_authors_compatible(oksana, yuliia)


def test_only_an_autoreferat_states_the_defense_and_council_comes_from_the_harvested_path(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    metas_by_doc = metas(layers, silver_corpus)
    for doc_id, meta in metas_by_doc.items():
        record = silver_corpus[doc_id]
        assert (meta.defense_date is not None) == (record.role == "autoreferat")
        assert meta.council and meta.council.value == "Д 41.086.01"
        assert meta.collection_path and "Спеціалізована вчена рада" in str(
            meta.collection_path.value
        )
        assert meta.council.provenance == "repository"
