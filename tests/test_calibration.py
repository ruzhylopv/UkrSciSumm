import polars as pl

from ukrscisumm.calibration import (
    Witness,
    calibration_set,
    evaluate_calibration,
    evaluate_witnesses,
    known_positives,
    same_day_negatives,
)
from ukrscisumm.edges import build_candidates, edge_features, score_edges, select_documents
from ukrscisumm.matching import Override, PairOverrides
from ukrscisumm.pipeline import Layers


def owners_of(documents: pl.DataFrame, pairs: pl.DataFrame) -> set[tuple[str, str]]:
    owner = dict(documents.select("doc_id", "owner").iter_rows())
    return {(owner[d], owner[a]) for d, a in pairs.select("dissertation", "autoreferat").rows()}


def test_known_positives_are_the_items_with_one_dissertation_and_one_autoreferat(
    pairing_catalog: pl.DataFrame,
) -> None:
    documents = select_documents(pairing_catalog)
    assert owners_of(documents, known_positives(documents)) == {
        ("onua-1", "onua-1"),
        ("onua-2", "onua-2"),
    }


def test_same_day_negatives_cross_positives_of_one_council_and_year(
    pairing_catalog: pl.DataFrame,
) -> None:
    documents = select_documents(pairing_catalog)
    crosses = same_day_negatives(documents, known_positives(documents))
    assert owners_of(documents, crosses) == {("onua-1", "onua-2"), ("onua-2", "onua-1")}


def test_positives_outscore_the_hard_negatives_on_pdf_evidence(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    documents = select_documents(pairing_catalog)
    edges = score_edges(edge_features(layers, documents, build_candidates(documents)))
    overrides = PairOverrides(
        reject=[Override(dissertation="d-unknown", autoreferat="a-unknown", note="not in data")]
    )
    calibration = calibration_set(layers, documents, edges, overrides)
    assert dict(calibration.group_by("kind").len().iter_rows()) == {
        "positive": 2,
        "negative_same_day": 2,
    }
    positives = calibration.filter(pl.col("label"))["score"]
    negatives = calibration.filter(~pl.col("label"))["score"]
    assert min(positives.to_list()) > max(negatives.to_list())
    metrics = evaluate_calibration(calibration)
    assert metrics["thresholds"]["accept_score"]["false_accepts"] == 0
    assert metrics["thresholds"]["accept_score"]["recall"] == 1.0


def test_witnesses_report_accepted_pair_trap_and_unmatched(pairing_catalog: pl.DataFrame) -> None:
    owners = dict(pairing_catalog.select("doc_id", "owner").iter_rows())
    by_owner = {
        (owner, role): doc for (doc, owner), role in zip(owners.items(), pairing_catalog["role"])
    }
    pairs = pl.DataFrame(
        {
            "dissertation": [by_owner[("ekhnuir-1", "dissertation")]],
            "autoreferat": [by_owner[("ekhnuir-2", "autoreferat")]],
            "decision": ["accepted"],
        }
    )
    unmatched = pl.DataFrame(
        {
            "doc_id": [
                by_owner[("ekhnuir-3", "dissertation")],
                by_owner[("ekhnuir-4", "autoreferat")],
            ],
            "owner": ["ekhnuir-3", "ekhnuir-4"],
            "reason": ["vetoed", "vetoed"],
        }
    )
    witnesses = [
        Witness(case="split pair", items=["ekhnuir-1", "ekhnuir-2"], expect="accepted_pair"),
        Witness(case="trap", items=["ekhnuir-3", "ekhnuir-4"], expect="no_pair"),
        Witness(
            case="trap unmatched",
            items=["ekhnuir-3", "ekhnuir-4"],
            expect="unmatched",
            reason="vetoed",
        ),
        Witness(case="not in the root", items=["missing-1"], expect="no_documents"),
        Witness(case="admin", items=["onua-3"], expect="no_documents"),
    ]
    results = {
        r["case"]: r for r in evaluate_witnesses(witnesses, pairing_catalog, pairs, unmatched)
    }
    assert results["split pair"]["is_ok"] and results["trap"]["is_ok"]
    assert results["trap unmatched"]["is_ok"]
    assert results["not in the root"]["is_present"] is False
    assert results["admin"]["is_ok"]
