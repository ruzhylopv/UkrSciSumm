# Final presentation sources

Sources for the 7 minute final presentation of UkrSciSumm. The slides are assembled in Canva in the format of the midterm deck: white background, dark red titles, numbered slides, Plotly charts and draw.io diagrams. This folder holds everything that goes onto the slides, so a chart or number can be regenerated instead of retyped.

| Path                | Contents                                                                                |
| ------------------- | --------------------------------------------------------------------------------------- |
| `figures.py`        | writes every chart to `figures/` as SVG (for Canva) and PNG, and `figures/numbers.json` |
| `figures/`          | generated charts and `numbers.json` with every number quoted on the slides              |
| `diagrams/*.drawio` | editable diagram sources, open in draw.io; `*.svg` and `*.png` are exports              |
| `README.md`         | slide plan, on-slide text and speaker notes                                             |
| `demo/`             | interactive results site for the live demo, built by `demo/build.py`                    |

## Regenerating

The charts read aggregate results only. Inputs live on the shared drive and are copied into the gitignored `.artifacts/`:

```bash
rclone copy drive:v2/silver .artifacts/slides-data/v2/silver --max-depth 2 \
  --exclude "documents/**" --exclude "_batches/**" --exclude "alignments/examples.parquet"
rclone copy drive:v2/bronze/_prefilter .artifacts/slides-data/v2/bronze/_prefilter
rclone copy drive:v2/gold/analytics .artifacts/slides-data/v2/gold/analytics
rclone copy drive:v2/gold/benchmark/manifest.json .artifacts/slides-data/v2/gold/benchmark
rclone copy drive:v2/releases/chapter-summary-v1 .artifacts/final-results/chapter-summary-v1 \
  --exclude "*.zip" --exclude "train.jsonl" --exclude "validation.jsonl"
uv run --group slides python slides/figures.py
```

The training loss chart is drawn only when the Trainer state of the last saved LoRA checkpoint is present. Download it from the private adapter repository with a token that can read the `ukrscisumm` organization, or copy it from the run's output directory on JUPITER:

```bash
uv run --extra training hf download ukrscisumm/lapa-12b-ukrscisumm-lora \
  checkpoint-448/trainer_state.json --local-dir .artifacts/slides-data/lora
```

`UKRSCISUMM_SLIDES_DATA_ROOT`, `UKRSCISUMM_SLIDES_RELEASE_RESULTS` and `UKRSCISUMM_SLIDES_TRAINER_STATE` override the input paths. The test requests are needed only for the copying charts, which compare each summary with its source chapter. Export the diagrams with `/Applications/draw.io.app/Contents/MacOS/draw.io -x -f svg -b 20 -o diagrams/pipeline.svg diagrams/pipeline.drawio`.

## Live demo

An interactive results site for presenting live. Tabs:

- **Overview**: headline numbers, funnel and diagrams.
- **Results**: the slide charts, interactive.
- **Examples**: all 507 test chapters with the source, the author's summary, the baseline and LoRA side by side.
- **Try it** (currently hidden, see [docs/MODAL.md](../docs/MODAL.md#live-summaries)): summarizes a pasted text with the baseline and LoRA. It needs the GPU server of `make modal-demo`; with `make demo` it only shows a message.

In Examples, passages of 8 or more words copied from the chapter are highlighted, and clicking one scrolls the source to it. Arrow keys move between examples, `/` focuses the search, and A− / A+ scale the text for the projector. A link such as `#examples/e-e88528e7963d` opens one example directly.

The site contains full dissertation chapters, which are copyrighted. Keep it on team machines and the shared drive: do not publish it, for example to GitHub Pages, and do not commit the built site.

### Launching

From the prebuilt zip on the shared drive (no inputs needed):

```bash
rclone copy drive:v2/releases/demo/demo-site.zip .artifacts/
unzip -q .artifacts/demo-site.zip -d .artifacts/
uv run python -m http.server 8000 --bind 127.0.0.1 --directory .artifacts/demo-site
```

Then open <http://127.0.0.1:8000>. Opening `index.html` directly does not work, because browsers block `fetch` from `file://`.

From source, after copying the inputs listed under [Regenerating](#regenerating):

```bash
make demo
```

It runs `slides/demo/build.py` into `.artifacts/demo-site` (about 10 s) and serves it on port 8000. `UKRSCISUMM_DEMO_SITE` overrides the output directory. After a rebuild, refresh the zip on the drive:

```bash
(cd .artifacts && zip -qr demo-site.zip demo-site) && rclone copy .artifacts/demo-site.zip drive:v2/releases/demo/
```

To open the same site from another machine, `make modal-demo` serves `.artifacts/demo-site` at a temporary Modal URL, behind a login page with a shared password, until Ctrl-C. See [docs/MODAL.md](../docs/MODAL.md#results-demo).

### How the site works

`build.py` precomputes everything into static JSON; `index.html`, `app.js` and `style.css` are plain HTML, JavaScript and CSS with no build step. Only the Try it tab needs server logic, the summaries API of `scripts/modal/demo.py`. The front end reads:

| File                       | Contents                                                                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/examples.json`       | one row per test chapter: id, field, year, chapter, word counts, per model metrics and capped flags, `featured` rank                                              |
| `data/texts/{id}.json`     | `source`, `reference`, `baseline`, `lora` texts and `copied.{reference,baseline,lora}`: `[summary_start, summary_end, source_start, source_end]` character ranges |
| `data/numbers.json`        | numbers quoted on the slides, used by the Overview cards                                                                                                          |
| `data/figures/{name}.json` | Plotly figures written by `figures.py`                                                                                                                            |

Live summaries are described in [docs/MODAL.md](../docs/MODAL.md#live-summaries). They are shown without the copied passages highlighted; `copied_spans` in `build.py` would give the same highlighting if it ran server side.

## Slide plan

About 12 main slides for 7 minutes, roughly 35 seconds each. Backup slides go after the thank you slide and are shown only for questions. Fix two midterm typos when reusing slides: «ROGUE» and «asses», and the numbering jump from 5 to 7.

| #   | Slide                           | Visual                                                     | Status vs midterm |
| --- | ------------------------------- | ---------------------------------------------------------- | ----------------- |
| 0   | Title                           | midterm title slide, subtitle «Final report»               | reuse             |
| 1   | Problem and goals               | text                                                       | update goals      |
| 2   | Data sources                    | NRAT screenshot                                            | reuse, add counts |
| 3   | Data pipeline                   | `diagrams/pipeline.svg`                                    | replace           |
| 4   | Data funnel                     | `figures/funnel.svg`                                       | replace           |
| 5   | Benchmark                       | `figures/benchmark_tasks.svg`, `figures/compression.svg`   | replace           |
| 6   | Training and evaluation setup   | `diagrams/training_evaluation.svg`                         | replace           |
| 7   | Results: overlap with reference | `figures/results_relevance.svg`                            | new               |
| 8   | Results: faithfulness           | `figures/results_faithfulness.svg`                         | new               |
| 9   | Example                         | source, reference, baseline, LoRA side by side             | new               |
| 10  | What did LoRA learn             | `figures/lengths.svg`, `figures/copying.svg`               | new               |
| 11  | Can we trust the NLI metric     | `figures/copying_faithfulness.svg`                         | new               |
| 12  | Limitations                     | text                                                       | new               |
| 13  | Conclusions and next steps      | text                                                       | replace           |
| 14  | Thank you                       | midterm slide                                              | reuse             |
| B1  | Quarantine reasons              | `figures/quarantine.svg`                                   | replace           |
| B2  | Metrics                         | midterm slides 10 and 11                                   | reuse             |
| B3  | Faithfulness by summary length  | `figures/length_faithfulness.svg`                          | new               |
| B4  | LoRA training loss              | `figures/training_loss.svg`, once the Trainer state exists | new               |

## Slide text and speaker notes

Numbers below come from `figures/numbers.json`, the release READMEs on the drive (`drive:v2/releases/chapter-summary-v1/{baseline,lora}/README.md`) and the training `run.json` of the LoRA run.

### 1. Problem and goals

On the slide:

- Summarization for Ukrainian remains an open problem; existing datasets (XL-Sum, Hromadske) are news only
- To our knowledge, no open dataset for academic texts
- Goals: 1. Data: task definition and dataset ✓ 2. Models: fine-tuned summarizer ✓ LoRA, Full SFT blocked 3. Evaluation: benchmark and metrics ✓

Notes (20 s): Same problem as at the midterm. Since then we finished all three parts, with one model variant missing, which we come back to in the limitations.

### 2. Data sources

On the slide: NRAT screenshot, plus «27 DSpace repositories of Ukrainian universities · 607,951 items harvested».

Notes (20 s): Dissertations and their autoreferats. The autoreferat is the author's own summary of the dissertation, chapter by chapter, so it gives natural reference summaries.

### 3. Data pipeline

Visual: `diagrams/pipeline.svg`.

Notes (35 s): Medallion layers. Bronze holds raw items as fetched. Silver turns PDFs into structured documents and quarantines unusable ones, then pairs each autoreferat with its dissertation and aligns chapter k of the dissertation with summary k of the autoreferat. Gold exports the benchmark with licenses. Splits are by author, so no author appears in both train and test.

### 4. Data funnel

Visual: `figures/funnel.svg`.

Notes (30 s): From 608k repository items to 13.5k fetched candidates, 9.7k usable PDFs, 1,471 aligned pairs, and 18,353 benchmark examples. One pair yields many examples, one per chapter plus conclusions and an annotation. For training we use the 5,120 chapter summary examples.

### 5. Benchmark

Visuals: `figures/benchmark_tasks.svg`, `figures/compression.svg`.

On the slide: «chapter-summary-v1: train 4,089 · validation 524 · test 507 (135 dissertations) · source up to 57k tokens».

Notes (30 s): Three tasks. Conclusions are close to copies of their source, so they are a weak summarization task. Chapter summaries compress about 14 times and fit the model context, so they are our main task. Four test examples and 34 training examples longer than the context were excluded.

### 6. Training and evaluation setup

Visual: `diagrams/training_evaluation.svg`.

On the slide:

- Base: Lapa v0.1.3, 12B; LoRA r 16, α 32 on all attention and MLP projections, 65.5M trainable parameters (0.53%)
- Loss on the summary only; lr 2e-4 cosine; effective batch 8; 4 × GH200 on JUPITER
- checkpoint-448 = 0.88 epoch of the planned 2 (a later epoch ran out of memory)
- Inference: greedy, up to 8,192 new tokens, same prompt for both models

Notes (35 s): One sentence per line. Mention that the baseline was generated with Transformers on JUPITER and the LoRA model with vLLM on Modal because JUPITER was unavailable; the decoding settings match.

### 7. Results: overlap with the reference

Visual: `figures/results_relevance.svg`.

Notes (30 s): LoRA more than doubles every overlap metric: ROUGE-1 0.18 to 0.45, ROUGE-2 0.08 to 0.28, chrF++ 16 to 46. Intervals are 95% bootstrap over dissertations and do not overlap. LoRA wins ROUGE-1 on 439 of 507 chapters. BERTScore moves little because it is high for any fluent Ukrainian text.

### 8. Results: faithfulness

Visual: `figures/results_faithfulness.svg`.

Notes (30 s): By the NLI check the picture flips: supported sentences drop from 0.86 to 0.68 and contradicted ones double from 0.07 to 0.15. Numbers are still mostly found in the source. Taken at face value LoRA is closer to the reference but less faithful. The next slides show why we doubt the face value.

### 9. Example

Visual: `e-bc1d81be72f4` (physics and mathematics, chapter 1) in four columns: source chapter, author's summary, baseline, LoRA, with the opening lines in Ukrainian. The source column ends on the chapter's own «Висновки до розділу 1»; the passage LoRA copies from it is in red in both the source and LoRA columns.

On the slide: «How often: 272 of 507 test chapters end with their own conclusions. There a median 75% of the LoRA summary is copied from them (authors: 6%), and 151 LoRA summaries take over half their text from them.»

Notes (40 s): The baseline writes a short paraphrase. LoRA finds the chapter's own conclusions and copies them almost verbatim, 99% of its words here. The authors write their summaries separately and copy only 6% from that section. This is a shortcut in the input, not train and test leakage: the test chapters were never trained on. Numbers come from copied spans of 8 or more words matched against the conclusions heading, so chapters with an unusual heading count as having none.

### 10. What did LoRA learn

Visuals: `figures/lengths.svg`, `figures/copying.svg`.

On the slide: «Median length: reference 773 words · baseline 128 · LoRA 800» and «LoRA copies long passages: a median 95% of its words come from verbatim runs of 8+ words, against 45% for the reference and 29% for the baseline».

Notes (35 s): Two things. First, length: the baseline writes six times less than the reference, LoRA matches it. Second, style: LoRA copies long verbatim passages from the chapter, much more than the human authors do: almost the whole summary is lifted in runs of eight or more words. Part of the ROUGE gain is copying.

### 11. Can we trust the NLI metric

Visual: `figures/copying_faithfulness.svg`.

On the slide: «Copied text cannot contradict its source, yet the NLI model labels 17% of sentences in the most copied LoRA summaries (99% copied) as contradicted».

Notes (35 s): We split the LoRA summaries into quarters by the share of words copied verbatim, from 79% in the first to 99% in the last. The contradicted share does not fall as copying grows: 9% in the first quarter, 16 to 19% in the others, and 17% in the quarter that is 99% verbatim, with only 67% supported. So the entailment model most likely mislabels a large share of correct sentences on long scientific Ukrainian text, and the faithfulness drop on the previous slide is at least partly a metric artifact. Shorter summaries also score higher (backup B3), which flatters the short baseline.

### 12. Limitations

On the slide:

- JUPITER was largely unavailable: a smoke run waited 1 to 2 days, then full runs failed with OOM and other errors
- LoRA stopped at 0.88 of 2 planned epochs; Full SFT was not trained
- 272 of 507 chapters contain their own conclusions, which LoRA copies; inputs should exclude them
- Baseline and LoRA came from different engines (Transformers vs vLLM)
- One reference per chapter; the NLI check is not validated for this domain
- 73 LoRA and 45 baseline outputs hit the 8,192 token limit

Notes (30 s): Read the first three, mention the rest briefly.

### 13. Conclusions and next steps

On the slide:

- To our knowledge, the first benchmark of Ukrainian scientific summarization: 18,353 examples, three tasks
- LoRA (0.53% of weights) matches reference length: ROUGE-1 0.18 → 0.45
- Part of the gain is a shortcut: LoRA copies the chapter's own conclusions (ROUGE-1 0.49 with them, 0.40 without)
- Next: drop chapter conclusions from inputs, retrain with Full SFT, calibrate faithfulness metrics

Notes (30 s): Close on the benchmark as the main contribution. LoRA still beats the baseline on chapters without their own conclusions (0.40 vs 0.18), so the gain is real but inflated by the shortcut.

### B3. Faithfulness by summary length

Visual: `figures/length_faithfulness.svg`. Notes: both models score lower as summaries grow; at 401 to 800 words they are close (0.75 vs 0.74), but the baseline has only 18 examples there. Observational, not a controlled comparison.
