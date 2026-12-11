# Aggregation, intervals and comparison

Everything here applies to the test split only; the baseline is the base model
evaluated before training, candidates are trained models.

## Why clustered

Examples of one `group_id` (`pair_id`: one dissertation with its autoreferat) share
author, topic and writing style, so their scores are correlated. Resampling single
examples would give intervals that are too narrow. The benchmark splits are grouped by
author for the same reason.

## Bootstrap of a mean

```
bootstrap_mean(values, groups, resamples, seed, confidence):
    n == 0 -> mean 0, interval (0, 0), n 0
    unique_groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    for b in range(resamples):
        drawn = rng.choice(len(unique_groups), size=len(unique_groups), replace=True)
        means[b] = mean of the values of all examples in the drawn groups,
                   each group counted as often as drawn
    alpha = (1 - confidence) / 2
    return mean(values), quantile(means, alpha), quantile(means, 1 - alpha), n
```

- Point estimate: mean over examples, not over groups.
- Draw the group indices once per resample and reuse them for every metric and every
  model in a comparison, so paired differences use the same resamples. Simplest: draw an
  index matrix of shape `(resamples, number_of_groups)` from the seed and pass it around.
- Per task: restrict to the task's examples and groups, then bootstrap with the same seed.
  `all` pools every example.
- Use `np.quantile(..., method="linear")` (numpy default) and record the method.
- Settings from `[bootstrap]`: `resamples = 1000`, `seed = 2026`, `confidence = 0.95`.

## Paired difference

Both evaluations must share the `test_hash`, so they score the same test ids. Align by id, take
`difference = candidate - baseline` per example and bootstrap its mean with the shared
group draws. Report:

| Field               | Meaning                                               |
| ------------------- | ----------------------------------------------------- |
| `baseline`          | baseline mean                                         |
| `candidate`         | candidate mean                                        |
| `difference`        | mean paired difference                                |
| `ci_low`, `ci_high` | interval of the difference                            |
| `share_positive`    | fraction of resamples with a positive mean difference |
| `n`, `groups`       | examples and groups                                   |

Do not convert `share_positive` into a p-value or adjust for multiple comparisons
silently. State in the report that five metrics over several tasks are compared.

## Refusals in `compare-evaluations`

Refuse, naming the differing field, when the baseline and a candidate differ in `test_hash`,
metric configuration hash, prompt version, `max_new_tokens` or task. Different code
revisions are allowed but reported, because the scoring code may have changed.

## `comparison.md`

One table per task and `all`, rows per model, values as `mean [ci_low, ci_high]` with
three decimals for ROUGE and BERTScore, two for chrF++. Then a difference table per
candidate with `difference [ci_low, ci_high]`. Then the protocol: release version and `test_hash`,
excluded counts, prompt version, `max_new_tokens`, models with revisions or adapter
paths and training `dataset_version`, metric configuration hash, chrF++ signature, encoder
revision, bootstrap settings,
code revisions. No source, reference or summary text.
