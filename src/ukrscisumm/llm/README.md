# LLM inference

Python 3.14 and `uv`. Only text chat inference is implemented.

## Development

```bash
uv sync --locked
uv run --locked pytest
```

Tests use mocked runtimes and block network access. They need no GPU, Hugging Face
credentials, model cache, or inference dependencies.

## Configuration

The default is [config/lapa.toml](../../../config/lapa.toml): Lapa v0.1.3, CUDA,
BF16, SDPA, greedy decoding, and a 256-token output limit.

Root settings:

- `model_id`: Hub checkpoint ID or local directory; required.
- `backend`: `huggingface` (default) loads the checkpoint in process; `openai` sends chat
  completions to an OpenAI-compatible server, such as vLLM, through `PoliteSession`.
- `device`: `auto`, `cpu`, `mps`, `cuda`, or `cuda:N`; default `auto`.
- `dtype`: `auto`, `bfloat16`, or `float32`; default `auto` preserves checkpoint precision.
- `revision`: optional Hub commit, tag, or branch. Pin a commit for experiments.
- `attn_implementation`: optional `sdpa` or `eager`.
- `local_files_only`: default `false`; set `true` to require local artifacts.
- `max_auto_output_tokens`: positive output cap required when `max_new_tokens` is
  `None`; the Lapa configuration sets it to 4096.
- `adapter_path`: optional PEFT LoRA adapter directory or Hub ID; omitted by default.
- `base_url`: API root such as `http://127.0.0.1:8000/v1`; required by `openai`.
- `model`: served model name sent with each request, such as the LoRA module name; required
  by `openai`.

The `openai` backend loads nothing: the server owns weights, chat template and decoding,
and `model_id`, `revision`, `dtype` and `adapter_path` describe what it was started with,
reported in `RuntimeInfo` with `openai:<base_url>` as the device. `load()` checks that the
server lists `model`. Requests send `max_tokens` and `temperature`; with sampling, unset
`top_p` and `top_k` are sent as 1.0 and 0, as in the Hugging Face backend, so checkpoint
presets never apply silently. It needs an explicit `max_new_tokens` and offers no token
counting, so scientific summarization, which budgets tokens, needs the Hugging Face backend.
`scripts/modal/inference.py` uses it with vLLM ([docs/MODAL.md](../../../docs/MODAL.md)).

Generation settings belong in `[generation]`. Omitted values use
`max_new_tokens=256` and `temperature=0.0`. Zero temperature selects greedy decoding;
positive values enable sampling. Optional `top_p` and `top_k` require sampling;
when omitted they apply no filtering.

To use the remaining context as the output budget:

```toml
[generation]
max_new_tokens = "auto"
temperature = 0.0
```

In Python, use `max_new_tokens=None`. The backend subtracts the tokenized prompt
length, including chat formatting, from the decoder's `max_position_embeddings`,
then caps the result at `max_auto_output_tokens`. Without that explicit cap,
automatic generation fails. Missing context metadata or exhausted context also fails.
It does not truncate input.
The effective budget is logged and returned as `GenerationResult.max_new_tokens`.
This is a context limit, not a GPU memory estimate. EOS can stop generation earlier.

## API

Run model inference only on a machine with enough memory:

```python
from ukrscisumm.llm import GenerationConfig, Message, create_llm, load_model_config

settings = load_model_config("config/lapa.toml")
llm = create_llm(settings)
runtime = llm.load()
result = llm.generate(
    [Message("user", "Поясни одним реченням, що таке обробка природної мови.")],
    GenerationConfig(max_new_tokens=None),
)
print(result.text)
```

Construction does not load artifacts. `load()` initializes the model once and
reports its device, dtype, and available revision. Reuse the instance sequentially.
`prepare_tokenizer()` explicitly prepares only metadata and tokenizer/processor for
preflight without model weights. `measure_prompt(messages)` includes native chat
formatting; `count_tokens(text)` counts raw text without special tokens.
The associated `TextTokenizer` capability exposes native `encode_text()` and
`decode_tokens()` for chunking, with whitespace cleanup disabled. Neither operation
loads model weights; tokenizer preparation remains explicit.
Omit generation settings to use the configuration defaults. Results contain only
the completion, model ID, token counts, and effective output budget.

The backend owns loading, native chat templates, inference mode, and decoding.
Gemma 3 uses `Gemma3ForConditionalGeneration` with `AutoProcessor`; other supported
decoder-only models use `AutoModelForCausalLM` with `AutoTokenizer`. These rules live in
`load_checkpoint_metadata()` and `load_pretrained_model()`, which LoRA training reuses.
With `adapter_path`, `load()` attaches the adapter through `PeftModel.from_pretrained`
with `is_trainable=False`, without merging. It fails when the adapter's recorded base
model or base revision differs from the loaded checkpoint, or when any parameter stays
trainable. `RuntimeInfo.adapter_path` reports the attached adapter; `GenerationResult`
keeps the base `model_id`. Adapter loading needs `peft` from the `training` extra. Gemma accepts
an optional initial system turn, alternating user/assistant turns, and a final user
turn. Custom remote code is disabled. Backend errors retain their original cause.
Checkpoint generation presets are preserved; request parameters override only the
requested length and decoding controls. Summarization orchestration lives in
[summarization](../summarization/README.md).

## Remote CUDA run

Install the inference extra on the execution machine. Check Linux ARM64 wheel and
NVIDIA driver compatibility using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
uv sync --locked --extra inference
uv run --locked --extra inference python -c \
  'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.cuda.is_bf16_supported(including_emulation=False))'
uv run --locked --extra inference python scripts/smoke_test_lapa.py \
  --run-model --max-new-tokens 64
```

Use `--max-new-tokens auto` for an automatic budget, or `--model-id` to change the
checkpoint. Explicit CUDA requests fail if CUDA is unavailable. Check the runtime
log for `cuda:N` and `torch.bfloat16`; inspect `nvidia-smi` during execution.
The smoke test requires nonempty decoded output without the original prompt.

Set `HF_HOME` or `HF_HUB_CACHE` before starting Python to choose persistent cache
storage. If authentication is required, use `uv run --locked --extra inference hf auth login`
or supply `HF_TOKEN` through the execution environment.

For an offline server, run `hf download MODEL_ID --revision COMMIT` through
`uv run --locked --extra inference` on an authorized staging machine. Copy the
complete `HF_HUB_CACHE`, preserving snapshot symlinks and all weight shards.
On the server, set `HF_HUB_OFFLINE=1` and add `--local-files-only --revision COMMIT`
to the smoke command. Prepare Python dependencies separately for offline installation.

For batch summarization on a cluster use `ukrscisumm summarize` (see
[summarization](../summarization/README.md)); JUPITER job templates and staging are in
[docs/JUPITER.md](../../../docs/JUPITER.md).

Lapa's BF16 weights alone occupy roughly 24 GB; runtime allocations and KV cache
require additional memory. Real Lapa loading, CUDA/BF16/SDPA execution, memory use,
and Ukrainian output have not been verified on GH200. No local model downloads or
execution were performed. LoRA training is described in
[training](../training/README.md). Multimodal input, batching, serving, and
summarization benchmarks are outside the current implementation.
