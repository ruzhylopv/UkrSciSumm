import importlib
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ukrscisumm.llm import (
    GenerationConfig,
    GenerationError,
    Message,
    ModelConfig,
    ModelLoadError,
    Role,
    create_llm,
)


@dataclass
class MockRuntime:
    """Narrow mocks for optional libraries and the artifact-loading boundary."""

    torch: MagicMock
    transformers: MagicMock
    model: MagicMock
    processor: MagicMock
    tokenizer: MagicMock
    batch: MagicMock
    peft: MagicMock


@pytest.fixture
def runtime() -> Iterator[MockRuntime]:
    """Replace inference libraries so tests cannot access model artifacts."""
    torch = MagicMock()
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = 2
    torch.cuda.current_device.return_value = 0
    torch.cuda.is_bf16_supported.return_value = True
    torch.cuda.device.side_effect = lambda device: nullcontext()
    torch.backends.mps.is_available.return_value = False
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    transformers = MagicMock()
    transformers.AutoConfig.from_pretrained.return_value = SimpleNamespace(
        model_type="gemma3",
        is_encoder_decoder=False,
        dtype="bfloat16",
        _commit_hash="resolved-sha",
        get_text_config=MagicMock(
            return_value=SimpleNamespace(max_position_embeddings=32)
        ),
    )
    transformers.GenerationConfig.side_effect = lambda **kwargs: SimpleNamespace(
        **kwargs
    )
    model = MagicMock()
    model.config = transformers.AutoConfig.from_pretrained.return_value
    model.device = "cuda:0"
    model.dtype = "bfloat16"
    model.config.get_text_config.return_value = SimpleNamespace(
        max_position_embeddings=32
    )
    model.generation_config = SimpleNamespace(
        bos_token_id=2, eos_token_id=[1, 106], pad_token_id=0, do_sample=True, top_k=64
    )
    model.eval.return_value = model
    model.generate.return_value = [[2, 3, 4, 5, 11, 12, 106]]
    transformers.Gemma3ForConditionalGeneration.from_pretrained.return_value = model
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    processor = MagicMock()
    tokenizer = MagicMock()
    batch = MagicMock()
    batch.to.return_value = {
        "input_ids": SimpleNamespace(shape=(1, 4)),
        "attention_mask": object(),
        "token_type_ids": object(),
    }
    batch.__getitem__.side_effect = batch.to.return_value.__getitem__
    for formatter in (processor, tokenizer):
        formatter.apply_chat_template.return_value = batch
        formatter.decode.return_value = "Це відповідь."
    transformers.AutoProcessor.from_pretrained.return_value = processor
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    peft = MagicMock()
    peft.PeftConfig.from_pretrained.return_value = SimpleNamespace(
        base_model_name_or_path="org/model", revision="resolved-sha"
    )
    adapted = peft.PeftModel.from_pretrained.return_value
    adapted.eval.return_value = adapted
    adapted.device = "cuda:0"
    adapted.dtype = "bfloat16"
    adapted.config = model.config
    adapted.parameters.return_value = [
        SimpleNamespace(requires_grad=False, device="cuda:0")
    ]
    adapted.generate.return_value = [[2, 3, 4, 5, 11, 12, 106]]
    original_import = importlib.import_module

    def import_runtime(name: str, package: str | None = None) -> object:
        """Intercept optional runtime imports without affecting other libraries."""
        if name == "torch":
            return torch
        if name == "transformers":
            return transformers
        if name == "peft":
            return peft
        return original_import(name, package)

    with patch("importlib.import_module", side_effect=import_runtime):
        yield MockRuntime(torch, transformers, model, processor, tokenizer, batch, peft)


def test_loading_is_explicit_and_idempotent(runtime: MockRuntime) -> None:
    """Initialize the selected checkpoint only once after an explicit request."""
    backend = create_llm(ModelConfig("org/model", device="cuda", dtype="bfloat16"))
    runtime.transformers.AutoConfig.from_pretrained.assert_not_called()
    with pytest.raises(RuntimeError, match="load"):
        backend.generate([Message("user", "Привіт")])
    first = backend.load()
    assert backend.load() is first
    assert first.model_id == "org/model"
    assert first.device == "cuda:0"
    assert first.dtype == "bfloat16"
    assert first.revision == "resolved-sha"
    runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.assert_called_once()
    runtime.model.eval.assert_called_once()


@pytest.mark.parametrize("model_type", ["gemma3", "qwen3"])
def test_text_tokenization_preserves_source_without_loading_weights(
    runtime: MockRuntime, model_type: str
) -> None:
    """Expose native token operations to chunking without a runtime-specific object."""
    from ukrscisumm.llm.huggingface import HuggingFaceBackend

    runtime.transformers.AutoConfig.from_pretrained.return_value.model_type = model_type
    backend = HuggingFaceBackend(ModelConfig("org/model"))
    backend.prepare_tokenizer()
    tokenizer = (
        runtime.processor.tokenizer if model_type == "gemma3" else runtime.tokenizer
    )
    tokenizer.encode.return_value = [17, 23]
    tokenizer.decode.return_value = "  E = mc²\n"
    assert backend.encode_text("  E = mc²\n") == [17, 23]
    assert backend.decode_tokens([17, 23]) == "  E = mc²\n"
    tokenizer.encode.assert_called_once_with("  E = mc²\n", add_special_tokens=False)
    tokenizer.decode.assert_called_once_with(
        [17, 23], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.assert_not_called()
    runtime.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()


def test_load_passes_revision_precision_and_offline_settings(
    runtime: MockRuntime,
) -> None:
    """Keep artifact selection, precision, and direct device placement configurable."""
    backend = create_llm(
        ModelConfig(
            "org/model",
            device="cuda",
            dtype="bfloat16",
            revision="commit-123",
            local_files_only=True,
            attn_implementation="sdpa",
        )
    )
    backend.load()
    for loader in (
        runtime.transformers.AutoConfig,
        runtime.transformers.AutoProcessor,
        runtime.transformers.Gemma3ForConditionalGeneration,
    ):
        arguments = loader.from_pretrained.call_args
        assert arguments.args == ("org/model",)
        assert arguments.kwargs["revision"] == "commit-123"
        assert arguments.kwargs["local_files_only"] is True
        assert arguments.kwargs["trust_remote_code"] is False
    arguments = (
        runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.call_args.kwargs
    )
    assert arguments["dtype"] == "bfloat16"
    assert arguments["device_map"] == "cuda:0"
    assert arguments["attn_implementation"] == "sdpa"


def test_auto_dtype_preserves_native_precision(runtime: MockRuntime) -> None:
    """Let Transformers resolve native checkpoint precision without an FP32 override."""
    info = create_llm(ModelConfig("org/model", device="cuda")).load()
    arguments = (
        runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.call_args.kwargs
    )
    assert arguments["dtype"] == "auto"
    assert info.dtype == "bfloat16"


def test_explicit_float32_is_supported(runtime: MockRuntime) -> None:
    """Honor explicitly requested numerical experiments."""
    runtime.model.dtype = "float32"
    create_llm(ModelConfig("org/model", device="cuda", dtype="float32")).load()
    arguments = (
        runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.call_args.kwargs
    )
    assert arguments["dtype"] == "float32"


def test_unavailable_cuda_fails_before_artifact_access(runtime: MockRuntime) -> None:
    """Do not silently fall back to CPU for a required accelerator."""
    runtime.torch.cuda.is_available.return_value = False
    with pytest.raises(ModelLoadError, match="CUDA"):
        create_llm(ModelConfig("org/model", device="cuda")).load()
    runtime.transformers.AutoConfig.from_pretrained.assert_not_called()


def test_invalid_cuda_index_fails_before_artifact_access(runtime: MockRuntime) -> None:
    """Reject unavailable user-selected accelerator indices."""
    with pytest.raises(ModelLoadError, match="cuda:3"):
        create_llm(ModelConfig("org/model", device="cuda:3")).load()
    runtime.transformers.AutoConfig.from_pretrained.assert_not_called()


def test_unsupported_bfloat16_is_not_upcast(runtime: MockRuntime) -> None:
    """Report incompatible hardware rather than changing checkpoint precision."""
    runtime.torch.cuda.is_bf16_supported.return_value = False
    with pytest.raises(ModelLoadError, match="bfloat16"):
        create_llm(ModelConfig("org/model", device="cuda", dtype="bfloat16")).load()
    runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.assert_not_called()


def test_auto_device_reports_cpu_selection(
    runtime: MockRuntime, caplog: pytest.LogCaptureFixture
) -> None:
    """Make a permitted automatic CPU selection visible to callers and logs."""
    runtime.torch.cuda.is_available.return_value = False
    runtime.model.device = "cpu"
    info = create_llm(ModelConfig("org/model")).load()
    assert info.device == "cpu"
    assert "cpu" in caplog.text


@pytest.mark.parametrize("device", ["mps", "auto"])
def test_mps_selection_is_supported(runtime: MockRuntime, device: str) -> None:
    """Keep non-CUDA execution available when explicitly configured."""
    runtime.torch.backends.mps.is_available.return_value = True
    runtime.torch.cuda.is_available.return_value = False
    runtime.model.device = "mps:0"
    info = create_llm(ModelConfig("org/model", device=device)).load()
    assert info.device == "mps:0"


@pytest.mark.parametrize(
    "error",
    [
        ImportError("No module named torch"),
        OSError("Native runtime library unavailable"),
        RuntimeError("Incompatible runtime installation"),
    ],
)
def test_dependency_import_failures_explain_installation(error: Exception) -> None:
    """Explain the optional installation command and preserve import context."""
    with patch("importlib.import_module", side_effect=error):
        with pytest.raises(ModelLoadError, match="uv sync --extra inference") as caught:
            create_llm(ModelConfig("org/model")).load()
    assert caught.value.__cause__ is error


def test_model_load_failure_preserves_cause_and_allows_retry(
    runtime: MockRuntime,
) -> None:
    """Keep a failed initialization unloaded and report the failing checkpoint."""
    error = OSError("not in local cache")
    loader = runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained
    loader.side_effect = error
    backend = create_llm(ModelConfig("org/model", local_files_only=True))
    with pytest.raises(ModelLoadError, match="org/model") as caught:
        backend.load()
    assert caught.value.__cause__ is error
    with pytest.raises(RuntimeError, match="load"):
        backend.generate([Message("user", "Текст")])
    loader.side_effect = None
    assert backend.load().model_id == "org/model"


def test_native_gemma_template_and_completion_decoding(runtime: MockRuntime) -> None:
    """Use the processor's template once and decode only new assistant tokens."""
    backend = create_llm(ModelConfig("org/model", device="cuda"))
    backend.load()
    messages = [
        Message("system", "Відповідай українською."),
        Message("user", "Що таке ОПМ?"),
    ]
    result = backend.generate(messages)
    runtime.processor.apply_chat_template.assert_called_once_with(
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": "Відповідай українською."}],
            },
            {"role": "user", "content": [{"type": "text", "text": "Що таке ОПМ?"}]},
        ],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    runtime.batch.to.assert_called_once_with("cuda:0")
    runtime.processor.decode.assert_called_once_with(
        [11, 12, 106], skip_special_tokens=True
    )
    assert result.text == "Це відповідь."
    assert result.model_id == "org/model"
    assert result.input_tokens == 4
    assert result.output_tokens == 3
    assert runtime.model.generate.call_args.kwargs["attention_mask"] is not None
    runtime.torch.inference_mode.assert_called_once()


def test_generate_runs_inside_inference_mode(runtime: MockRuntime) -> None:
    """Prevent gradient tracking during model execution."""
    is_inference_active = False

    def enter_inference() -> None:
        nonlocal is_inference_active
        is_inference_active = True

    def exit_inference(*arguments: object) -> None:
        nonlocal is_inference_active
        is_inference_active = False

    def generate(**arguments: object) -> list[list[int]]:
        assert is_inference_active
        return [[2, 3, 4, 5, 11, 12, 106]]

    runtime.torch.inference_mode.return_value.__enter__.side_effect = enter_inference
    runtime.torch.inference_mode.return_value.__exit__.side_effect = exit_inference
    runtime.model.generate.side_effect = generate
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    assert backend.generate([Message("user", "Текст")]).text == "Це відповідь."
    assert not is_inference_active


def test_greedy_parameters_override_checkpoint_sampling(runtime: MockRuntime) -> None:
    """Use single-sequence greedy decoding with no active sampling arguments."""
    backend = create_llm(
        ModelConfig("org/model", generation=GenerationConfig(max_new_tokens=19))
    )
    backend.load()
    backend.generate([Message("user", "Текст")])
    arguments = runtime.model.generate.call_args.kwargs
    assert arguments["max_new_tokens"] == 19
    assert arguments["do_sample"] is False
    assert arguments["num_beams"] == 1
    assert arguments["num_return_sequences"] == 1
    assert arguments["use_cache"] is True
    assert arguments["return_dict_in_generate"] is False
    assert not {"temperature", "top_p", "top_k"} & arguments.keys()
    assert runtime.model.generation_config.eos_token_id == [1, 106]
    assert runtime.model.generation_config.do_sample is True
    assert runtime.model.generation_config.top_k == 64


def test_tokenizer_preparation_and_measurement_do_not_load_weights(
    runtime: MockRuntime,
) -> None:
    """Measure native prompts on CPU before loading model weights."""
    from ukrscisumm.llm.huggingface import HuggingFaceBackend

    backend = HuggingFaceBackend(ModelConfig("org/model", device="cuda"))
    runtime.torch.cuda.is_available.return_value = False
    backend.prepare_tokenizer()
    measurement = backend.measure_prompt([Message("user", "Текст")])
    assert measurement.input_tokens == 4
    assert measurement.context_limit == 32
    assert measurement.revision == "resolved-sha"
    runtime.transformers.Gemma3ForConditionalGeneration.from_pretrained.assert_not_called()
    runtime.batch.to.assert_not_called()
    runtime.processor.tokenizer.encode.return_value = [10, 11]
    assert backend.count_tokens("Текст") == 2
    runtime.processor.tokenizer.encode.assert_called_once_with(
        "Текст", add_special_tokens=False
    )


def test_native_prompt_measurement_matches_generation(runtime: MockRuntime) -> None:
    """Use identical chat formatting and preserve generation presets."""
    from ukrscisumm.llm.huggingface import HuggingFaceBackend

    backend = HuggingFaceBackend(ModelConfig("org/model"))
    original_config = runtime.model.generation_config
    backend.load()
    messages = [Message("user", "Текст")]
    measured = backend.measure_prompt(messages)
    result = backend.generate(messages)
    assert measured.input_tokens == result.input_tokens
    calls = runtime.processor.apply_chat_template.call_args_list
    assert calls[0] == calls[1]
    assert runtime.model.generation_config is original_config


def test_weight_loading_reuses_prepared_tokenizer(runtime: MockRuntime) -> None:
    """Avoid repeated artifact initialization after tokenizer-only preflight."""
    from ukrscisumm.llm.huggingface import HuggingFaceBackend

    backend = HuggingFaceBackend(ModelConfig("org/model"))
    backend.prepare_tokenizer()
    backend.load()
    runtime.transformers.AutoConfig.from_pretrained.assert_called_once()
    runtime.transformers.AutoProcessor.from_pretrained.assert_called_once()


def test_automatic_generation_requires_an_explicit_safety_cap(
    runtime: MockRuntime,
) -> None:
    """Prevent unbounded automatic generation based on the architectural window alone."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    with pytest.raises(GenerationError, match="max_auto_output_tokens"):
        backend.generate(
            [Message("user", "Текст")], GenerationConfig(max_new_tokens=None)
        )
    runtime.model.generate.assert_not_called()


def test_automatic_generation_honors_output_cap(runtime: MockRuntime) -> None:
    """Use the smaller of remaining context and configured automatic output budget."""
    backend = create_llm(ModelConfig("org/model", max_auto_output_tokens=9))
    backend.load()
    result = backend.generate(
        [Message("user", "Текст")], GenerationConfig(max_new_tokens=None)
    )
    assert result.max_new_tokens == 9


@pytest.mark.parametrize("model_type", ["gemma3", "qwen3"])
def test_auto_budget_uses_decoder_context_and_formatted_input_length(
    runtime: MockRuntime, model_type: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Subtract all native prompt tokens from the model's decoder context."""
    runtime.transformers.AutoConfig.from_pretrained.return_value.model_type = model_type
    runtime.model.config.max_position_embeddings = 999
    backend = create_llm(ModelConfig("org/model", max_auto_output_tokens=32))
    backend.load()
    with caplog.at_level("INFO"):
        response = backend.generate(
            [Message("user", "Текст")], GenerationConfig(max_new_tokens=None)
        )
    assert runtime.model.generate.call_args.kwargs["max_new_tokens"] == 28
    assert response.max_new_tokens == 28
    assert response.input_tokens == 4
    assert response.output_tokens == 3
    assert "max_new_tokens=28" in caplog.text
    runtime.model.config.get_text_config.assert_called_once_with(decoder=True)


def test_auto_budget_is_recomputed_for_each_prepared_request(
    runtime: MockRuntime,
) -> None:
    """Account for conversation history and template overhead on every call."""
    backend = create_llm(
        ModelConfig(
            "org/model",
            max_auto_output_tokens=32,
            generation=GenerationConfig(max_new_tokens=None),
        )
    )
    backend.load()
    backend.generate([Message("user", "Текст")])
    assert runtime.model.generate.call_args.kwargs["max_new_tokens"] == 28
    runtime.batch.to.return_value["input_ids"] = SimpleNamespace(shape=(1, 11))
    runtime.model.generate.return_value = [list(range(11)) + [11, 12, 106]]
    result = backend.generate(
        [
            Message("user", "Текст"),
            Message("assistant", "Відповідь"),
            Message("user", "Далі"),
        ]
    )
    assert runtime.model.generate.call_args.kwargs["max_new_tokens"] == 21
    assert result.max_new_tokens == 21
    assert result.output_tokens == 3


@pytest.mark.parametrize("context_limit", [4, 3])
def test_auto_budget_rejects_exhausted_context_before_device_transfer(
    runtime: MockRuntime, context_limit: int
) -> None:
    """Reject a full or overflowing prompt without transferring tensors or generating."""
    runtime.model.config.get_text_config.return_value.max_position_embeddings = (
        context_limit
    )
    backend = create_llm(ModelConfig("org/model", max_auto_output_tokens=32))
    backend.load()
    with pytest.raises(GenerationError, match="no room|No room"):
        backend.generate(
            [Message("user", "Текст")], GenerationConfig(max_new_tokens=None)
        )
    runtime.model.generate.assert_not_called()
    runtime.batch.to.assert_not_called()


@pytest.mark.parametrize("context_limit", [None, 0, -1, True, float("inf"), "32"])
def test_auto_budget_requires_valid_model_context_metadata(
    runtime: MockRuntime, context_limit: Any
) -> None:
    """Avoid guessing context size from tokenizer defaults or unrelated model fields."""
    runtime.model.config.get_text_config.return_value.max_position_embeddings = (
        context_limit
    )
    runtime.processor.tokenizer.model_max_length = 10**30
    backend = create_llm(ModelConfig("org/model", max_auto_output_tokens=32))
    backend.load()
    with pytest.raises(GenerationError, match="max_position_embeddings"):
        backend.generate(
            [Message("user", "Текст")], GenerationConfig(max_new_tokens=None)
        )
    runtime.model.generate.assert_not_called()


def test_explicit_budget_does_not_require_context_metadata(
    runtime: MockRuntime,
) -> None:
    """Preserve explicit generation settings for models without usable context metadata."""
    runtime.model.config.get_text_config.side_effect = ValueError(
        "metadata unavailable"
    )
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    response = backend.generate(
        [Message("user", "Текст")], GenerationConfig(max_new_tokens=9)
    )
    assert runtime.model.generate.call_args.kwargs["max_new_tokens"] == 9
    assert response.max_new_tokens == 9
    runtime.model.config.get_text_config.assert_not_called()


@pytest.mark.parametrize("top_p,top_k", [(None, None), (0.85, 12)])
def test_sampling_parameters_are_explicit(
    runtime: MockRuntime, top_p: float | None, top_k: int | None
) -> None:
    """Enable only requested sampling filters without inheriting checkpoint filters."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    backend.generate(
        [Message("user", "Текст")],
        GenerationConfig(max_new_tokens=9, temperature=0.7, top_p=top_p, top_k=top_k),
    )
    arguments = runtime.model.generate.call_args.kwargs
    assert arguments["temperature"] == 0.7
    assert arguments["do_sample"] is True
    assert arguments["top_p"] == (1.0 if top_p is None else 0.85)
    assert arguments["top_k"] == (0 if top_k is None else 12)


def test_other_causal_models_use_tokenizer_template(runtime: MockRuntime) -> None:
    """Substitute text checkpoints without Gemma content blocks or a new backend."""
    runtime.transformers.AutoConfig.from_pretrained.return_value.model_type = "qwen3"
    backend = create_llm(ModelConfig("org/qwen"))
    backend.load()
    result = backend.generate([Message("user", "Текст")])
    runtime.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once()
    runtime.transformers.AutoProcessor.from_pretrained.assert_not_called()
    assert runtime.tokenizer.apply_chat_template.call_args.args == (
        [{"role": "user", "content": "Текст"}],
    )
    assert result.text == "Це відповідь."


def test_integer_temperature_maps_to_float_for_transformers(
    runtime: MockRuntime,
) -> None:
    """Support integer TOML temperatures accepted by the API's numeric contract."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    backend.generate([Message("user", "Текст")], GenerationConfig(temperature=2))
    temperature = runtime.model.generate.call_args.kwargs["temperature"]
    assert isinstance(temperature, float)
    assert temperature == 2.0


@pytest.mark.parametrize(
    "roles",
    [
        ["system"],
        ["assistant", "user"],
        ["user", "user"],
        ["user", "system"],
        ["user", "assistant"],
    ],
)
def test_gemma_rejects_invalid_role_sequences(
    runtime: MockRuntime, roles: list[Role]
) -> None:
    """Require a leading optional system turn and alternating turns ending with a user."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    with pytest.raises(ValueError, match="Gemma 3"):
        backend.generate([Message(role, "Текст") for role in roles])
    runtime.model.generate.assert_not_called()


def test_empty_messages_are_rejected_before_runtime_use(runtime: MockRuntime) -> None:
    """Validate conversations before attempting generation."""
    backend = create_llm(ModelConfig("org/model"))
    with pytest.raises(ValueError, match="messages"):
        backend.generate([])
    runtime.model.generate.assert_not_called()


def test_generation_failure_preserves_original_exception(runtime: MockRuntime) -> None:
    """Report model execution failures with checkpoint and runtime context."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    error = RuntimeError("out of memory")
    runtime.model.generate.side_effect = error
    with pytest.raises(GenerationError, match="org/model") as caught:
        backend.generate([Message("user", "Текст")])
    assert caught.value.__cause__ is error


def test_template_error_preserves_original_exception(runtime: MockRuntime) -> None:
    """Report incompatible native chat templates without silently rewriting turns."""
    backend = create_llm(ModelConfig("org/model"))
    backend.load()
    error = ValueError("no chat template")
    runtime.processor.apply_chat_template.side_effect = error
    with pytest.raises(GenerationError, match="template|generation") as caught:
        backend.generate([Message("user", "Текст")])
    assert caught.value.__cause__ is error


def test_base_model_loading_does_not_require_peft(runtime: MockRuntime) -> None:
    """Keep the original inference configuration independent of adapter support."""
    info = create_llm(ModelConfig("org/model", device="cuda")).load()
    assert info.adapter_path is None
    runtime.peft.PeftConfig.from_pretrained.assert_not_called()
    runtime.peft.PeftModel.from_pretrained.assert_not_called()


def test_adapter_is_attached_in_inference_mode(runtime: MockRuntime) -> None:
    """Load a saved LoRA adapter through PEFT and generate with the existing API."""
    backend = create_llm(
        ModelConfig("org/model", device="cuda", adapter_path="outputs/run/adapter")
    )
    info = backend.load()
    assert info.adapter_path == "outputs/run/adapter"
    assert info.revision == "resolved-sha"
    runtime.peft.PeftConfig.from_pretrained.assert_called_once_with(
        "outputs/run/adapter", local_files_only=False
    )
    arguments = runtime.peft.PeftModel.from_pretrained.call_args
    assert arguments.args == (runtime.model, "outputs/run/adapter")
    assert arguments.kwargs["is_trainable"] is False
    assert arguments.kwargs["local_files_only"] is False
    adapted = runtime.peft.PeftModel.from_pretrained.return_value
    adapted.eval.assert_called_once()
    result = backend.generate([Message("user", "Текст")])
    assert result.text == "Це відповідь."
    assert result.model_id == "org/model"
    adapted.generate.assert_called_once()
    runtime.model.generate.assert_not_called()


@pytest.mark.parametrize(
    "adapter, message",
    [
        (
            SimpleNamespace(base_model_name_or_path="org/other", revision=None),
            "org/other",
        ),
        (
            SimpleNamespace(base_model_name_or_path="org/model", revision="old-sha"),
            "old-sha",
        ),
    ],
)
def test_incompatible_adapter_fails_clearly(
    runtime: MockRuntime, adapter: SimpleNamespace, message: str
) -> None:
    """Reject adapters trained on a different base checkpoint or revision."""
    runtime.peft.PeftConfig.from_pretrained.return_value = adapter
    backend = create_llm(ModelConfig("org/model", adapter_path="adapter"))
    with pytest.raises(ModelLoadError, match=message):
        backend.load()
    runtime.peft.PeftModel.from_pretrained.assert_not_called()
