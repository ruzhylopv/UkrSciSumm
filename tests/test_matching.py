import polars as pl

from ukrscisumm.edges import build_candidates, edge_features, score_edges, select_documents
from ukrscisumm.matching import (
    Override,
    PairOverrides,
    assign_edges,
    build_pairs,
    explain_unmatched,
    pair_id,
)
from ukrscisumm.pipeline import Layers


def edge_frame(*edges: tuple[str, str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "dissertation": [d for d, _, _ in edges],
            "autoreferat": [a for _, a, _ in edges],
            "score": [score for _, _, score in edges],
            "is_vetoed": [False] * len(edges),
        }
    )


def decisions(pairs: list[dict]) -> dict[tuple[str, str], str]:
    return {(p["dissertation"], p["autoreferat"]): p["decision"] for p in pairs}


def test_greedy_takes_the_excellent_pair_not_two_mediocre_ones() -> None:
    edges = edge_frame(("b", "a", 0.9), ("b2", "a", 0.7), ("b", "a2", 0.7))
    assert decisions(assign_edges(edges, PairOverrides(), {})) == {("b", "a"): "accepted"}


def test_a_tie_between_two_partners_goes_to_review() -> None:
    edges = edge_frame(("d1", "a1", 0.8), ("d1", "a2", 0.8))
    assigned = assign_edges(edges, PairOverrides(), {})
    assert decisions(assigned) == {("d1", "a1"): "review"}
    assert assigned[0]["margin"] == 0.0


def test_an_assigned_edge_below_the_accept_score_goes_to_review_and_below_review_is_dropped() -> (
    None
):
    edges = edge_frame(("d1", "a1", 0.6), ("d2", "a2", 0.3))
    assert decisions(assign_edges(edges, PairOverrides(), {})) == {("d1", "a1"): "review"}


def test_a_forced_reject_wins_over_a_high_score() -> None:
    edges = edge_frame(("d1", "a1", 0.99), ("d1", "a2", 0.8))
    overrides = PairOverrides(
        reject=[Override(dissertation="d1", autoreferat="a1", note="two works")]
    )
    assert decisions(assign_edges(edges, overrides, {})) == {("d1", "a2"): "accepted"}


def test_a_forced_accept_is_fixed_and_removes_its_endpoints_from_the_graph() -> None:
    edges = edge_frame(("d1", "a1", 0.2), ("d1", "a2", 0.99), ("d2", "a1", 0.99))
    overrides = PairOverrides(accept=[Override(dissertation="d1", autoreferat="a1", note="split")])
    assigned = assign_edges(edges, overrides, {})
    assert decisions(assigned) == {("d1", "a1"): "accepted"}
    assert assigned[0]["source"] == "override" and assigned[0]["score"] == 0.2


def test_variant_edges_are_not_competitors_for_the_margin() -> None:
    edges = edge_frame(("d1", "a1", 0.9), ("d1", "a1_v2", 0.89))
    assert decisions(assign_edges(edges, PairOverrides(), {"a1": ["a1_v2"]})) == {
        ("d1", "a1"): "accepted"
    }
    assert decisions(assign_edges(edges, PairOverrides(), {})) == {("d1", "a1"): "review"}


def test_pair_id_depends_on_content_only() -> None:
    assert pair_id("a" * 64, "b" * 64) == pair_id("a" * 64, "b" * 64)
    assert pair_id("a" * 64, "b" * 64) != pair_id("b" * 64, "a" * 64)
    assert pair_id("a" * 64, "b" * 64).startswith("p-") and len(pair_id("a" * 64, "b" * 64)) == 14


def test_corpus_pairs_the_split_pair_and_the_shared_pdf_cases_and_leaves_the_trap_unmatched(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    edges = score_edges(edge_features(layers, documents, build_candidates(documents)))
    pairs, variants = build_pairs(layers, documents, edges, PairOverrides())
    owners = dict(documents.select("doc_id", "owner").iter_rows())
    accepted = pairs.filter(pl.col("decision") == "accepted")
    assert sorted(
        (owners[d], owners[a]) for d, a in accepted.select("dissertation", "autoreferat").rows()
    ) == [
        ("ekhnuir-1", "ekhnuir-2"),
        ("onua-1", "onua-1"),
        ("onua-2", "onua-2"),
    ]
    assert variants == {}
    assert accepted["slug"].n_unique() == 3
    assert accepted["slug"].str.starts_with("2018_").all()

    unmatched = explain_unmatched(layers, documents, edges, pairs, variants, pairing_catalog)
    by_owner = {owners[row["doc_id"]]: row["reason"] for row in unmatched.iter_rows(named=True)}
    assert by_owner["ekhnuir-3"] == by_owner["ekhnuir-4"] == "vetoed"
    assert by_owner["onua-4"] == by_owner["onua-5"] == "no_candidate"


def test_a_missing_dissertation_item_with_a_doc_file_explains_the_unmatched_autoreferat(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    edges = score_edges(edge_features(layers, documents, build_candidates(documents)))
    pairs, variants = build_pairs(layers, documents, edges, PairOverrides())
    extra = pairing_catalog.head(1).with_columns(
        item=pl.lit("onua-4"), format=pl.lit("doc"), doc_id=pl.lit(None, dtype=pl.String)
    )
    unmatched = explain_unmatched(
        layers, documents, edges, pairs, variants, pl.concat([pairing_catalog, extra])
    )
    reasons = {
        row["owner"]: row["reason"]
        for row in unmatched.filter(pl.col("role") == "autoreferat").iter_rows(named=True)
    }
    assert reasons["onua-4"] == "partner_unsupported_format"
    assert reasons["onua-5"] == "no_candidate"
