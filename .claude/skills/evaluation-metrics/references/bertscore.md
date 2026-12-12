# BERTScore

Implemented in `ukrscisumm.evaluation.semantic` with transformers (already locked through
the inference extra). Definition: Zhang et al., "BERTScore: Evaluating Text Generation
with BERT", ICLR 2020, without idf weighting and without baseline rescaling.

## Why not the bert-score package

Verified in bert-score 0.3.13 (latest release):

- Every text is encoded with `truncation=True` at `tokenizer.model_max_length`; text after
  512 positions is ignored without warning. Autoreferat annotations and chapter summaries
  are often longer.
- Layers are cut by replacing `model.encoder.layer` with a slice, a pattern written for
  older transformers releases.
- Rescaling baselines exist for cs, de, en, es, et, fi, fr, it, lv, pt, zh and not for
  Ukrainian.
- For xlm-roberta-large the tuned layer is 17 (`model2layers`), which is reused here.

## Algorithm

```
encode(text):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    windows = split ids into chunks of at most W = tokenizer.model_max_length - 2 tokens;
              each chunk ends at the last sentence end token inside it (a token whose text
              ends with ".", "!", "?" or "…"), or at W tokens when there is none
    for each window: [bos] + window + [eos] -> encoder(output_hidden_states=True)
                     take hidden_states[num_layers], shape (len, hidden)
    embeddings = concatenation over windows, including each window's special tokens
    weights    = 1 for content tokens, 0 for special tokens
    return L2-normalized embeddings, weights, number of windows

score(prediction, reference):
    x, wx, nx = encode(prediction); y, wy, ny = encode(reference)
    S = x @ y.T                                  # cosine similarities
    precision = sum(wx * S.max(axis=1)) / sum(wx)
    recall    = sum(wy * S.max(axis=0)) / sum(wy)
    f1        = 2 * precision * recall / (precision + recall)
    any side without content tokens -> precision = recall = f1 = 0
```

- `hidden_states[0]` is the embedding output; `hidden_states[17]` is the output of the
  17th transformer layer, which equals bert-score's truncated model output.
- Special tokens stay in `S` as match candidates and get zero weight, which reproduces
  bert-score without idf (it sets the idf weight of `cls` and `sep` to 0).
- `tokenizer.model_max_length` for XLM-R is 512; with `<s>` and `</s>` a window holds 510
  content tokens. Read the value from the tokenizer, do not hardcode it.
- Use `AutoModel` (encoder only), `torch.no_grad()` or `torch.inference_mode()`, float32,
  `model.eval()`. Batch windows of similar length with attention masks; the result must
  not depend on the batch size (test it).
- Compute the similarity matrix per pair on the device; long annotations give matrices of
  a few thousand by a few thousand, which fits easily.
- Text is `normalize_text` output, so apostrophes agree with the lexical metrics.

## Configuration and staging

`[bertscore]` in `config/evaluation.toml`: `model_id`, `revision`, `num_layers`, `device`,
`batch_size`. Loading uses `local_files_only` from the CLI option, like `summarize`. On
JUPITER the encoder is staged by the user with
`scripts/jupiter/stage_model.sh FacebookAI/xlm-roberta-large <commit> --download`; the
printed commit goes into `revision`. `evaluation.json` records the resolved snapshot
commit, dtype and device.

## Tests without downloads

Build an `XLMRobertaConfig` with `hidden_size=32`, `num_hidden_layers=3`,
`num_attention_heads=2`, `intermediate_size=64` and `max_position_embeddings=40` (XLM-R
offsets positions by two, so keep it above `model_max_length + 2`), with random weights
under a fixed `torch.manual_seed`, and a tiny tokenizer trained offline as in
`tests/training/conftest.py` with `<s>`, `</s>`, `<pad>`, `<unk>` and a small
`model_max_length` (for example 16) so that windowing triggers on short synthetic texts.
Use `num_layers = 2` in the test configuration.

## Parity check (one-off, with approval)

Needs the real encoder (about 2.2 GB) on a machine with enough memory:

01. Score 20 short synthetic Ukrainian pairs (each under 510 tokens) with
    `ukrscisumm.evaluation.semantic` in the project environment and save the scores.
02. In a scratch environment (`uv run --no-project --with bert-score --with "transformers<5"`)
    score the same pairs with `bert_score.score` and `model_type="xlm-roberta-large"`,
    `num_layers=17`, `idf=False`, `rescale_with_baseline=False`.
03. Require agreement within 1e-4 on P, R and F1. Record versions, commands and the largest
    difference in `.artifacts/evaluation-metrics/bertscore-parity.md`.

A mismatch usually means a layer index off by one, special tokens removed instead of
weighted 0, or a missing L2 normalization.
