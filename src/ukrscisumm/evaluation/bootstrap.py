from collections.abc import Sequence

import numpy as np

from ukrscisumm.evaluation.config import BootstrapSettings


def resample_means(
    values: Sequence[float], groups: Sequence[str], settings: BootstrapSettings
) -> tuple[float, np.ndarray]:
    """Resample whole groups with replacement and compute the example mean of each resample.

    Groups are sorted and drawn from a generator seeded with settings.seed, so the same group
    set yields the same draws for every metric and model, which pairs comparisons.

    Args:
        values: Per example scores.
        groups: Group of each example, such as the pair id.
        settings: Resamples and seed.

    Returns:
        The mean over examples and the resampled means; 0 and an empty array without examples.
    """
    if not values:
        return 0.0, np.zeros(0)
    names = sorted(set(groups))
    index = {name: position for position, name in enumerate(names)}
    membership = np.array([index[group] for group in groups])
    sums = np.bincount(membership, weights=np.asarray(values, dtype=float), minlength=len(names))
    sizes = np.bincount(membership, minlength=len(names)).astype(float)
    generator = np.random.default_rng(settings.seed)
    draws = generator.integers(0, len(names), size=(settings.resamples, len(names)))
    counts = np.zeros((settings.resamples, len(names)))
    np.add.at(counts, (np.arange(settings.resamples)[:, None], draws), 1)
    return float(np.mean(values)), (counts @ sums) / (counts @ sizes)


def interval(means: np.ndarray, confidence: float) -> tuple[float, float]:
    """Return the percentile interval of resampled means.

    Args:
        means: Resampled means.
        confidence: Interval coverage.

    Returns:
        Lower and upper bounds; (0, 0) without resamples.
    """
    if not means.size:
        return 0.0, 0.0
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(low), float(high)


def bootstrap_mean(
    values: Sequence[float], groups: Sequence[str], settings: BootstrapSettings
) -> dict[str, float | int]:
    """Estimate a mean with a clustered percentile bootstrap interval.

    Args:
        values: Per example scores.
        groups: Group of each example.
        settings: Resamples, seed and confidence.

    Returns:
        `n`, `groups`, `mean`, `ci_low` and `ci_high`; zeros without examples.
    """
    mean, means = resample_means(values, groups, settings)
    low, high = interval(means, settings.confidence)
    return {
        "n": len(values),
        "groups": len(set(groups)),
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
    }


def bootstrap_difference(
    baseline: Sequence[float],
    candidate: Sequence[float],
    groups: Sequence[str],
    settings: BootstrapSettings,
) -> dict[str, float | int]:
    """Estimate the paired mean difference candidate minus baseline with a clustered bootstrap.

    Args:
        baseline: Baseline per example scores.
        candidate: Candidate per example scores, aligned with baseline.
        groups: Group of each example.
        settings: Resamples, seed and confidence.

    Returns:
        `n`, `groups`, `baseline`, `candidate`, `difference`, `ci_low`, `ci_high` and
        `share_positive`, the fraction of resamples with a positive mean difference.
    """
    differences = [second - first for first, second in zip(baseline, candidate, strict=True)]
    difference, means = resample_means(differences, groups, settings)
    low, high = interval(means, settings.confidence)
    return {
        "n": len(differences),
        "groups": len(set(groups)),
        "baseline": float(np.mean(baseline)) if baseline else 0.0,
        "candidate": float(np.mean(candidate)) if candidate else 0.0,
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "share_positive": float(np.mean(means > 0)) if means.size else 0.0,
    }
