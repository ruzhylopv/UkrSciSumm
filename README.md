# UkrSciSumm

A benchmark and a fine-tuned model for summarizing Ukrainian scientific texts.

A Ukrainian dissertation comes with an autoreferat, in which the author summarizes the work chapter by chapter. UkrSciSumm collects both documents from university repositories, aligns every dissertation chapter with its summary, and uses the pairs to fine-tune and evaluate [Lapa LLM](https://huggingface.co/lapa-llm/lapa-v0.1.3-instruct) (12B). The repository covers the whole path: harvesting, PDF cleaning, pairing and alignment, LoRA and full fine-tuning, inference, and evaluation of relevance and faithfulness.

Course project in Natural Language Processing, Ukrainian Catholic University, 2026.

## Authors

| Author                                          | Main contribution                                         |
| ----------------------------------------------- | --------------------------------------------------------- |
| [Pavlo Ruzhylo](https://github.com/ruzhylopv)   | data pipeline, batch processing, cluster runs, demo       |
| [Andriy Kryvyi](https://github.com/draklowell)  | data pipeline, repo harvesting, inference and scoring on Modal |
| [Nikita Lenyk](https://github.com/ke1rro)       | Lapa inference, summarization, LoRA and full fine-tuning  |
| [Taras Kopach](https://github.com/rasthpop)     | dataset release, relevance evaluation                     |
| [Yustyna Hayevska](https://github.com/hayevska) | faithfulness evaluation                                   |

## Data

![Data pipeline](slides/diagrams/pipeline.png)

| Stage                                                     | Count   |
| --------------------------------------------------------- | ------- |
| Repository items harvested                                | 607,951 |
| Items fetched                                             | 13,538  |
| Dissertations and autoreferats                            | 10,834  |
| Passed text and identity checks                           | 9,738   |
| Aligned pairs                                             | 1,471   |
| Benchmark examples, three tasks                           | 18,353  |
| Chapter summary examples used for training and evaluation | 5,120   |

The release has 4,089 training, 524 validation and 507 test examples.

- **Sources**: public DSpace repositories of Ukrainian universities, listed in [manifests/dspace-repositories.txt](manifests/dspace-repositories.txt).
- **Dataset access**: dissertations and autoreferats are copyrighted, so the texts are not published here. They can be rebuilt from the sources with the commands below. The prepared release [chapter-summary-v1](https://drive.google.com/drive/folders/1FYuwWEZ4lZSgS5pVfVk7yCIRcFDAQPuN) is on the team's shared drive; the link opens only with access, which the authors give on request.
- **Models**: the base model is public. The adapter `ukrscisumm/lapa-12b-ukrscisumm-lora` (`checkpoint-448`) is a private Hugging Face repository, available on request.

## Results

Test split of the release `chapter-summary-v1`: 507 chapters of 135 dissertations, split by author, so no author is in both train and test. Values are means with 95% bootstrap intervals over dissertations.

| Metric                                | Baseline Lapa            | Lapa + LoRA              |
| ------------------------------------- | ------------------------ | ------------------------ |
| ROUGE-1 F1 (lemmas)                   | 0.181 [0.170, 0.192]     | **0.447** [0.417, 0.477] |
| ROUGE-2 F1 (lemmas)                   | 0.075 [0.069, 0.082]     | **0.276** [0.248, 0.307] |
| ROUGE-L F1 (lemmas)                   | 0.108 [0.101, 0.114]     | **0.293** [0.266, 0.324] |
| chrF++                                | 15.96 [14.81, 17.13]     | **46.18** [43.71, 48.88] |
| BERTScore F1                          | 0.865 [0.863, 0.866]     | **0.892** [0.888, 0.896] |
| Supported sentences (NLI)             | **0.855** [0.836, 0.874] | 0.682 [0.655, 0.705]     |
| Contradicted sentences (NLI)          | **0.070** [0.059, 0.082] | 0.149 [0.132, 0.168]     |
| Numbers found in the source           | 0.983 [0.969, 0.995]     | 0.963 [0.941, 0.980]     |
| Median summary length (reference 773) | 128 words                | 800 words                |

How to read them:

- LoRA is much closer to the author's summaries, and it matches their length.
- Part of this gain is copying. A median 95% of the words of a LoRA summary come from verbatim runs of 8 or more words, against 45% in the author's summaries. 272 of the 507 chapters end with their own conclusions, which LoRA tends to copy.
- The drop in supported sentences is at least partly an artifact of the NLI model: it labels 17% of the sentences as contradicted even in the summaries that are 99% verbatim.
- LoRA stopped at 0.88 of the 2 planned epochs when a later epoch ran out of memory. Full fine-tuning was not completed.
- The baseline was generated with Transformers and the LoRA summaries with vLLM, with the same prompt and greedy decoding.

The metrics are in [slides/figures/numbers.json](slides/figures/numbers.json), and the analysis behind these notes is in [slides/README.md](slides/README.md).

## Installation

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/) and poppler. uv installs Python 3.14.

```bash
sudo apt install poppler-utils      # macOS: brew install poppler
git clone https://github.com/ruzhylopv/UkrSciSumm.git
cd UkrSciSumm
uv sync --locked
uv run --locked pytest
```

This is enough for the data pipeline and needs no GPU. The models need extras:

| Command                               | Adds                                      |
| ------------------------------------- | ----------------------------------------- |
| `uv sync --locked --extra inference`  | running Lapa locally                      |
| `uv sync --locked --extra training`   | LoRA and full fine-tuning                 |
| `uv sync --locked --extra evaluation` | ROUGE, chrF++, BERTScore and faithfulness |

Lapa needs a CUDA GPU; our test inference ran on 48 GB cards. A plain `uv run` removes the extras again, so pass the same `--extra` or `--no-sync`.

## Quick start

Build benchmark examples from one real dissertation and its autoreferat. It takes about a minute on a laptop, without a GPU or any account:

```bash
mkdir -p .artifacts/sample && touch .artifacts/sample/test_authors.toml
uv run ukrscisumm fetch --root .artifacts/sample \
  https://ekhnuir.karazin.ua/handle/123456789/16515 \
  https://ekhnuir.karazin.ua/handle/123456789/16690
uv run ukrscisumm silver --root .artifacts/sample
uv run ukrscisumm gold --root .artifacts/sample
```

The result is `.artifacts/sample/gold/benchmark/examples.parquet` with 7 examples: 5 chapter summaries, the conclusions and the annotation.

`test_authors.toml` lists the authors frozen in the test split. The pipeline refuses to run without it; an empty file means that nobody is frozen.

## Running each stage

`uv run ukrscisumm --help` lists all commands.

### 1. Data

```bash
uv run ukrscisumm harvest      # metadata of every repository item
uv run ukrscisumm bronze       # select and fetch dissertations and autoreferats
uv run ukrscisumm silver       # classify, extract text, parse structure, pair, align
uv run ukrscisumm gold         # licenses and benchmark export
```

The full run downloads about 155 GB. The data root is `.data/` unless `--root` or `UKRSCISUMM_DATA_ROOT` names another. Then freeze the train, validation and test files; this step needs the cached Lapa tokenizer:

```bash
uv run --extra inference ukrscisumm dataset-release --version chapter-summary-v1 \
  --task chapter_summary --max-source-tokens 57290 --output-dir outputs/chapter-summary-v1
```

Details: [docs/DATA.md](docs/DATA.md).

### 2. Training

```bash
uv run --locked --extra training python scripts/train_sft.py --config config/lora.toml \
  --train-data <release>/train.jsonl --eval-data <release>/validation.jsonl
```

Add `--check-only` to validate the inputs without loading the model. Our runs used four GH200 GPUs of the JUPITER supercomputer, where `make train METHOD=lora` submits the job. Details: [training README](src/ukrscisumm/training/README.md), [docs/JUPITER.md](docs/JUPITER.md).

### 3. Inference

```bash
uv run --locked --extra inference ukrscisumm summarize --input <release>/test/requests.jsonl \
  --output-dir outputs/base --shard-index 0 --shard-count 1 \
  --prompt-version example-uk-section-summary-v1 --max-new-tokens 8192
uv run --locked ukrscisumm merge-summaries --input <release>/test/requests.jsonl \
  --output-dir outputs/base --shard-count 1
```

`--adapter-path` selects a LoRA adapter. `make modal-evaluate` runs the same on rented GPUs, see [docs/MODAL.md](docs/MODAL.md).

### 4. Evaluation

```bash
uv sync --locked --extra evaluation
uv run --no-sync ukrscisumm evaluate --dataset <release> --predictions outputs/base
uv run --no-sync ukrscisumm evaluate-faithfulness --dataset <release> --predictions outputs/base
```

`evaluate` compares summaries with the author's summary: ROUGE on lemmas, chrF++ and BERTScore. `evaluate-faithfulness` compares them with the source chapter: an NLI model checks every sentence, and numbers absent from the chapter are counted. `compare-evaluations` and `compare-faithfulness` compare models with paired bootstrap intervals. Details: [docs/EVALUATION.md](docs/EVALUATION.md).

### 5. Demo

`make demo` serves a local site with the results and all 507 test chapters, with copied passages highlighted. It shows copyrighted texts, so it needs access to the shared drive and must not be published. Details: [slides/README.md](slides/README.md).

## Repository structure

```
config/                 settings of the pipeline, training, inference and evaluation
docs/                   data, evaluation, JUPITER and Modal guides
manifests/              source repositories, batches and the development subset
scripts/                training entry point; JUPITER, Kaggle and Modal jobs
slides/                 figures, diagrams and demo of the final presentation
src/ukrscisumm/         data pipeline and command line interface
  llm/                  Lapa through Transformers or an OpenAI-compatible server
  summarization/        prompts, chunking and the summarization pipeline
  training/             LoRA and full fine-tuning
  evaluation/           relevance and faithfulness metrics
tests/                  pytest suite, runs offline without a GPU
```

## Development

```bash
uv run isort --check-only .
uv run black --check .
uv run flake8 src/ tests/
uv run --extra evaluation --group slides ty check
uv run pytest
```

Conventions are in [AGENTS.md](AGENTS.md).

## Copyright

Dissertations and autoreferats belong to their authors. Source texts, reference summaries and the benchmark files stay out of Git; only code, configuration and text-free scores are published.
