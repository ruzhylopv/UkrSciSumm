# Test split inference on Modal

Status on 2026-12-16: smoke runs on one L40S with `ukrscisumm/lapa-12b-ukrscisumm-lora`
`checkpoint-448`, on test chapter requests from the gold benchmark:

| Engine                  | Requests | Input tokens | Output tokens | Wall time                  | Output tokens/s |
| ----------------------- | -------- | ------------ | ------------- | -------------------------- | --------------- |
| Transformers `generate` | 2        | 19 431       | 9 288         | 1 148 s                    | 8               |
| vLLM 0.35.0, 16 workers | 25       | 472 856      | 73 966        | 936 s with 2.5 min startup | 79              |

The 25 requests were spread over the length range (every 22nd by source length, and the
median). Six of them, 24 %, stopped at the 8 192 token limit, and they produced two thirds
of the output tokens. On the two requests run with both engines, greedy outputs diverged
early: the median request kept a text similarity of 0.93 (1 096 and 1 069 tokens), and the
shortest, which runs to the limit with both, did not resemble its counterpart.

`scripts/modal/inference.py` produces test predictions with a LoRA adapter from the Hugging
Face Hub on Modal L40S GPUs (48 GB, native bf16). It does what `scripts/jupiter/evaluate.sh`
does for predictions on JUPITER, with the same records: each container serves the base
model and adapter with vLLM, and its workers run `run_inference_shard` for one shard each
through the `openai` backend of `ukrscisumm.llm`, so the server batches their requests.
`merge_inference_shards` writes `summaries.jsonl` and `summaries.report.json`.
`scripts/modal/evaluation.py` scores a prediction run (see [Scoring](#scoring)).

vLLM and the Transformers backend on JUPITER both decode greedily with the checkpoint's stop
tokens, but their kernels differ, so outputs can differ in places. Compare models whose
predictions came from the same engine; `modal-run.json` and each record's `runtime.device`
(`openai:http://127.0.0.1:8000/v1`) name it.

## One-time setup

```bash
uv sync --locked                                   # installs the modal client (dev group)
uv run modal setup                                 # authenticates this machine
uv run modal secret create huggingface-secret HF_TOKEN=<token with read access to the adapter>
```

The image, defined in `scripts/modal/vllm_server.py`, is built from `pyproject.toml` and `uv.lock` (`training` extra, without the dev
group), the package sources and `config/`. vLLM pins its own PyTorch, so it lives in a
separate environment, `/opt/vllm`, with `vllm==0.35.0` and the locked `transformers==5.23.0`;
the project environment only talks to it over HTTP. Two volumes are created on first use:

| Volume                 | Mounted at           | Content                                                                    |
| ---------------------- | -------------------- | -------------------------------------------------------------------------- |
| `ukrscisumm-inference` | `/vol`               | `data/<release>/<sha256 prefix>/requests.jsonl`, `runs/<run name>/`        |
| `ukrscisumm-hf-cache`  | `/cache/huggingface` | base checkpoint at the revision of `config/lapa.toml`, and adapter commits |

## Run

```bash
make modal-evaluate RELEASE_DIR=<release dir> ADAPTER=ukrscisumm/lapa-12b-ukrscisumm-lora \
  SUBFOLDER=checkpoint-448 LIMIT=4 GPUS=1             # smoke test first
make modal-evaluate RELEASE_DIR=<release dir> ADAPTER=ukrscisumm/lapa-12b-ukrscisumm-lora \
  SUBFOLDER=checkpoint-448
```

The make target calls `uv run modal run scripts/modal/inference.py`; `--help` lists all
options. Defaults follow `evaluate.sh`: `--prompt-version example-uk-section-summary-v1`,
`--max-new-tokens 8192`; `GPUS` (`--gpus`, default 4) sets the containers and `WORKERS`
(`--workers`, default 16) the concurrent requests and shards per container. Steps:

01. Validate the local `test/requests.jsonl` of the release (the first `--limit` requests for a
    smoke test) and upload it under its SHA-256, so a changed file never mixes with an earlier
    run.
02. Download the base checkpoint and the adapter once into the cache volume on a CPU
    container. The adapter is used from `.../snapshots/<commit>/<subfolder>`, so records name
    the adapter commit. An adapter whose `adapter_config.json` names another base model or
    revision is refused.
03. Start `vllm serve` offline in one L40S container per GPU (base checkpoint at the
    configured revision, bf16, context 131072, the adapter as `adapter`, seed 2026) and run
    the workers against it. Containers retry twice; a shard whose record file exists is
    resumed, so the same command with the same `GPUS` and `WORKERS` continues an interrupted
    run.
04. Merge on the volume, write `modal-run.json` (launcher, vLLM settings, release, request
    hash, base model, adapter repository, revision and path, decoding and the local Git
    revision, which the containers cannot see), and download the run directory to `outputs/modal/<run name>`
    (gitignored). The command exits with 1 when a request failed or has no record.

The default run name is `test-<release>-<adapter>[-<subfolder>][-first<limit>]`. Size a
full run from the `elapsed_seconds` of the smoke records.

## Scoring

`scripts/modal/evaluation.py` scores one prediction run on one L40S, as
`scripts/jupiter/evaluation.sbatch` and the Kaggle faithfulness kernel do. Its container calls
the functions behind `ukrscisumm evaluate` (ROUGE-1/2/L, chrF++, BERTScore) and
`ukrscisumm evaluate-faithfulness` (numbers, NLI entailment) unchanged, with every metric and
every check of [docs/EVALUATION.md](EVALUATION.md). The image is built from the `evaluation`
extra.

```bash
make modal-score RELEASE_DIR=<release dir> PREDICTIONS=<prediction run> \
  TRAINING_RELEASE=chapter-summary-v1
```

01. Upload `manifest.json`, `test/requests.jsonl` and `test/references.jsonl` of the release,
    and `summaries.jsonl` of the run, each set under its SHA-256 on the `ukrscisumm-inference`
    volume (`releases/<release>/<prefix>/`, `scoring/<run name>/<prefix>/`).
02. Run `run_evaluation` and then `run_faithfulness`. The encoder and the NLI model are
    downloaded at the revisions of `config/evaluation.toml` and `config/faithfulness.toml`
    into the `ukrscisumm-hf-cache` volume on first use. The NLI model runs on CUDA with batch
    size 32, like the Kaggle kernel; device and batch size are outside the configuration
    hash, so its scores compare with CPU runs.
03. Download `evaluation/` and `faithfulness/` into the local prediction run and write
    `modal-evaluation.json` there: launcher, volume paths, the summaries digest, the declared
    training release and the local Git revision, which the container cannot see (the
    `code` fields of `evaluation.json` and `faithfulness.json` are null).

An existing local `evaluation/` or `faithfulness/` is refused without `OVERWRITE=1`. On the
volume, a finished output directory is kept, so the same command again only runs what is
missing; `OVERWRITE=1` scores again.

The training release check expects `run.json` of the training run in the parent directory of
`adapter_path`. Predictions made from a Hub adapter have none, because
`scripts/jupiter/push.sh` does not upload it; `TRAINING_RELEASE` (`--training-release` of
`ukrscisumm evaluate`) declares the release instead. It must equal the scored release and is
recorded as `"is_declared": true` in `model.training`, which the faithfulness record reuses.

Uploading the test requests sends copyrighted source text to Modal; the downloaded
summaries stay out of `.artifacts/` and Git.

## Results demo

`scripts/modal/demo.py` serves the built results site of [slides/README.md](../slides/README.md#live-demo)
at a Modal URL. It hosts `.artifacts/demo-site` unchanged, on one container with 1 CPU core
and 256 MiB of memory. The **Try it** page, which summarizes a pasted text with the base model and
with the LoRA adapter, is currently disabled (see [Live summaries](#live-summaries)).

The site shows copyrighted chapters, so every visitor first gets a login page
(`scripts/modal/login.html`) that asks for one shared password; nothing of the site is sent before
it is entered. A session cookie keeps the browser logged in until it is closed or the password
changes. Set the password once, use a long random one because the URL is public, and give it only
to the people who need it. The same command with `--force` changes it:

```bash
uv run modal secret create ukrscisumm-demo DEMO_PASSWORD=<password>
```

Get the site from the shared drive or build it, as described in
[slides/README.md](../slides/README.md#launching), then start it:

```bash
make modal-demo
```

The command prints the URL, `https://<workspace>--d-dev.us-east.modal.run`. Modal always
puts the workspace name first. The command stays in the foreground, and Ctrl-C stops the app and
takes the URL down. The container stops after 5 minutes without requests, and the next visit starts
it again, so open the page shortly before presenting.

### Live summaries

Live summaries are disabled: the Try it tab is hidden, the summaries API is off, and
`make modal-demo` creates no GPU container and builds no vLLM image. To enable them, set
`IS_INFERENCE_ENABLED = True` in `scripts/modal/demo.py`, remove `hidden` from the Try it tab in
`slides/demo/index.html`, and rebuild the site. The rest of this section describes the enabled
state.

`SummaryServer` in `scripts/modal/demo.py` is one L40S container, at most one at a time, running
the same `vllm serve` as the test inference; both scripts take it from
`scripts/modal/vllm_server.py`. The base weights are loaded once. Each request names either the
base model or `adapter` in the `model` field, and vLLM applies the LoRA weights only to the
latter, so both summaries of a text are decoded together on the same GPU.

The adapter is `checkpoint-448` at the commit that produced the test predictions, with the same
prompt and greedy decoding up to 8 192 tokens. A summary that stops at this limit is marked on the
page. A text can have up to 300 000 characters.

| Request                   | Answer                                                                             |
| ------------------------- | ---------------------------------------------------------------------------------- |
| `POST /api/summaries`     | text as the body; 202 with one Modal call identifier under `baseline` and `lora`   |
| `GET /api/summaries/<id>` | 202 while it is queued or running, 200 with `text` and `is_capped`, 500 on failure |

Both need the session cookie. The page polls, because Modal ends HTTP requests after 150 seconds
and a cold start alone takes longer.

The GPU container starts with the first text, not with the page, and stops after 5 minutes without
requests. Submit a short text a few minutes before presenting. It needs `huggingface-secret` from
[One-time setup](#one-time-setup). Submitted texts are sent to Modal.
