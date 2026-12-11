import pytest

from ukrscisumm.evaluation.bootstrap import bootstrap_difference, bootstrap_mean
from ukrscisumm.evaluation.config import BootstrapSettings

SETTINGS = BootstrapSettings(resamples=200)
VALUES = [0.1, 0.4, 0.35, 0.8, 0.6, 0.2]
GROUPS = ["a", "a", "b", "c", "c", "d"]


def test_same_seed_gives_the_same_interval() -> None:
    assert bootstrap_mean(VALUES, GROUPS, SETTINGS) == bootstrap_mean(VALUES, GROUPS, SETTINGS)
    other = bootstrap_mean(VALUES, GROUPS, BootstrapSettings(resamples=200, seed=7))
    assert other["mean"] == pytest.approx(sum(VALUES) / len(VALUES))


def test_interval_contains_the_mean_and_counts_groups() -> None:
    result = bootstrap_mean(VALUES, GROUPS, SETTINGS)
    assert result["n"] == 6
    assert result["groups"] == 4
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert result["ci_low"] < result["ci_high"]


def test_single_group_collapses_the_interval_to_the_mean() -> None:
    result = bootstrap_mean([0.1, 0.5, 0.9], ["g", "g", "g"], SETTINGS)
    assert result["ci_low"] == pytest.approx(0.5)
    assert result["ci_high"] == pytest.approx(0.5)


def test_empty_input_gives_zero_mean() -> None:
    assert bootstrap_mean([], [], SETTINGS) == {
        "n": 0,
        "groups": 0,
        "mean": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
    }
    assert bootstrap_difference([], [], [], SETTINGS)["difference"] == 0.0


def test_difference_of_a_run_with_itself_is_zero() -> None:
    result = bootstrap_difference(VALUES, VALUES, GROUPS, SETTINGS)
    assert (result["difference"], result["ci_low"], result["ci_high"]) == (0.0, 0.0, 0.0)
    assert result["share_positive"] == 0.0


def test_constant_improvement_is_recovered_with_a_tight_interval() -> None:
    better = [value + 0.1 for value in VALUES]
    result = bootstrap_difference(VALUES, better, GROUPS, SETTINGS)
    assert result["difference"] == pytest.approx(0.1)
    assert result["ci_low"] == pytest.approx(0.1)
    assert result["ci_high"] == pytest.approx(0.1)
    assert result["share_positive"] == 1.0
    assert result["candidate"] - result["baseline"] == pytest.approx(0.1)
