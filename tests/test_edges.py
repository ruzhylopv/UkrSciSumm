import polars as pl

from ukrscisumm.edges import (
    build_candidates,
    chapters_agree,
    edge_features,
    score_edges,
    select_documents,
    title_signature,
    title_similarity,
)
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings


def doc_ids_of(documents: pl.DataFrame, owner: str, role: str) -> str:
    return documents.filter((pl.col("owner") == owner) & (pl.col("role") == role))["doc_id"][0]


def edge_between(
    edges: pl.DataFrame, documents: pl.DataFrame, dissertation: str, autoreferat: str
) -> dict:
    found = edges.filter(
        (pl.col("dissertation") == doc_ids_of(documents, dissertation, "dissertation"))
        & (pl.col("autoreferat") == doc_ids_of(documents, autoreferat, "autoreferat"))
    )
    assert found.height == 1, (dissertation, autoreferat)
    return found.row(0, named=True)


def test_select_documents_keeps_identity_checked_owned_dissertations_and_autoreferats(
    pairing_catalog: pl.DataFrame,
) -> None:
    documents = select_documents(pairing_catalog)
    assert set(documents["role"]) == {"dissertation", "autoreferat"}
    assert documents.height == 10


def test_blocking_finds_the_cross_item_pair_and_the_same_author_trap_only(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    candidates = build_candidates(documents)
    pairs = {
        (
            documents.filter(pl.col("doc_id") == row["dissertation"])["owner"][0],
            documents.filter(pl.col("doc_id") == row["autoreferat"])["owner"][0],
        )
        for row in candidates.iter_rows(named=True)
    }
    assert pairs == {
        ("ekhnuir-1", "ekhnuir-2"),
        ("ekhnuir-3", "ekhnuir-4"),
        ("onua-2", "onua-2"),
        ("onua-1", "onua-1"),
    }
    assert not any(
        row["dissertation"] == row["autoreferat"] for row in candidates.iter_rows(named=True)
    )


def test_incompatible_initials_give_no_edge_between_the_two_bosniuks(
    pairing_catalog: pl.DataFrame,
) -> None:
    documents = select_documents(pairing_catalog)
    candidates = build_candidates(documents)
    oksana = doc_ids_of(documents, "onua-2", "dissertation")
    yuliia = doc_ids_of(documents, "onua-1", "autoreferat")
    assert candidates.filter(
        (pl.col("dissertation") == oksana) & (pl.col("autoreferat") == yuliia)
    ).is_empty()


def test_features_separate_the_true_pair_from_the_trap(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    edges = score_edges(edge_features(layers, documents, build_candidates(documents)))
    pair = edge_between(edges, documents, "ekhnuir-1", "ekhnuir-2")
    trap = edge_between(edges, documents, "ekhnuir-3", "ekhnuir-4")
    assert pair["title_equal"] == 1.0 and pair["author"] == 1.0 and pair["supervisor"] == 1.0
    assert pair["udc"] == 1.0 and not pair["is_vetoed"] and pair["score"] >= 0.75
    assert trap["is_degree_veto"] and trap["is_vetoed"] and trap["score"] == 0.0
    assert trap["title_ngram"] < 0.5
    assert pair["is_same_item"] is False and pair["is_same_repository"]


def test_council_and_defense_date_give_no_positive_evidence(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    edges = edge_features(layers, documents, build_candidates(documents))
    assert {"is_council_equal", "defense_year_gap"} <= set(edges.columns)
    assert not {"is_council_equal", "defense_year_gap"} & set(load_settings().pairing.weights)
    changed = edges.with_columns(is_council_equal=pl.lit(False), defense_year_gap=pl.lit(1))
    assert score_edges(changed)["score"].to_list() == score_edges(edges)["score"].to_list()


def test_title_similarity_is_robust_to_truncation() -> None:
    full = "правові засади видачі обігу та виконання аграрних розписок"
    ngram, tokens, equal = title_similarity(full, "правові засади видачі обігу")
    assert ngram == 1.0 and tokens == 1.0 and equal == 0.0
    assert title_similarity(full, None) == (None, None, None)
    assert title_signature("коротка назва") == "коротка назва"
    signature = title_signature(full)
    assert signature is not None and signature.count("|") == 2


def test_chapters_agree_prefers_the_stated_count() -> None:
    assert chapters_agree(4, 3, 4) == 1.0
    assert chapters_agree(4, 4, None) == 1.0
    assert chapters_agree(4, 3, 3) == 0.0
    assert chapters_agree(4, None, None) is None
