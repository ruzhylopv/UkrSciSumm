# Lemmatized ROUGE-1/2/L

Verified on Python 3.14 with rouge-score 0.1.2, pymorphy3 2.0.6 and pymorphy3-dicts-uk
2.4.1.1.1663094765 (`.artifacts/evaluation-design/library-checks.md`).

## Normalization (shared with chrF++)

`normalize_text(text) -> str`, applied to predictions and references alike:

01. `unicodedata.normalize("NFC", text)`.
02. Apostrophes U+2019 (’), U+02BC (ʼ) and U+0060 (grave accent) become U+0027 (').
03. `" ".join(text.split())`.

Step 2 is required: pymorphy3 parses every variant but keeps the input character in the
lemma, so «м'якого», «м’якого» and «мʼякого» give the three lemmas «м'який», «м’який»
and «мʼякий».

## Tokenizer

```python
WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['-][^\W\d_]+)*")
```

Numbers keep a decimal comma or point («94,2»); words keep inner apostrophes and hyphens
(«науково-дослідний», «п'ять»). Everything else (punctuation, markdown `*`, `#`, `|`) is
dropped. Mixed tokens such as «H2O» split into «h» and «2» and «o»; accept that, both
sides are split the same way.

Lemma of a token: `analyzer.parse(token.lower())[0].normal_form`, where
`analyzer = pymorphy3.MorphAnalyzer(lang="uk")` is created once per process and reused.
Cache lemmas in a dict or `functools.lru_cache`; scientific texts repeat terms heavily.

Observed parses:

| Token               | Lemma             | Tag               | Note                                   |
| ------------------- | ----------------- | ----------------- | -------------------------------------- |
| «Розроблено»        | розробити         | VERB, impersonal  |                                        |
| «Розробили»         | розробити         | VERB, past plural |                                        |
| «нову»              | нова              | NOUN              | wrong: first parse picks the noun      |
| «нові»              | новий             | ADJF              |                                        |
| «методики»          | методика          | NOUN              | 4 parses, same lemma                   |
| «ґрунтів», «ґрунту» | ґрунт             | NOUN              |                                        |
| «дисертації»        | дисертація        | NOUN              | 6 parses, same lemma                   |
| «мати»              | мата              | NOUN              | wrong for the verb and the noun «мати» |
| «науково-дослідний» | науково-дослідний | ADJF              |                                        |
| «94,2»              | 94,2              | NUMB              |                                        |
| «DNA»               | dna               | LATN              |                                        |

The Ukrainian dictionary has no parse probabilities, so the first parse is arbitrary among
homonyms. Do not add heuristics such as preferring adjectives; the decision table in
`docs/EVALUATION.md` lists a contextual lemmatizer as the alternative.

`LemmaTokenizer(rouge_score.tokenizers.Tokenizer)` implements
`tokenize(self, text: str) -> list[str]` as normalize, find tokens, lemmatize.

## ROUGE

```python
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=LemmaTokenizer())
scores = scorer.score(reference, prediction)
```

- The first argument is the target. Swapping arguments swaps precision and recall.
- Without `tokenizer=` the default tokenizer lowercases and keeps only `[a-z0-9]`, so every
  Ukrainian pair scores 0.0 (verified). `use_stemmer=True` is English Porter stemming and has
  no effect with a custom tokenizer; never set it.
- `rougeL` is the LCS over the whole token sequence. `rougeLsum` splits on newlines and
  would need a Ukrainian sentence splitter; it is not reported.
- Store `precision`, `recall` and `fmeasure` (as `f1`) per example, cast to `float`. An
  empty prediction, or one with only punctuation, scores 0 without raising (verified);
  `rougeL` then returns the integer `0`, hence the cast.
- rouge-score's `BootstrapAggregator` resamples examples independently; use
  `ukrscisumm.evaluation.bootstrap` instead (groups).

## Pinned example

Reference «Розроблено нову методику оцінювання ґрунтів.», prediction «Розробили нові
методики оцінювання ґрунту.»:

| Score    | Precision | Recall | F1  |
| -------- | --------- | ------ | --- |
| `rouge1` | 0.8       | 0.8    | 0.8 |
| `rouge2` | 0.5       | 0.5    | 0.5 |
| `rougeL` | 0.8       | 0.8    | 0.8 |

Lemma sequences: reference [розробити, нова, методика, оцінювання, ґрунт], prediction
[розробити, новий, методика, оцінювання, ґрунт]. The default tokenizer gives 0.0 for all
three. If a dictionary upgrade changes these values, update the test and report the
change as a protocol change.
