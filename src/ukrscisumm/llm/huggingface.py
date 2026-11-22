import importlib
import logging
from collections.abc import Sequence
from types import ModuleType
from typing import Any

from ukrscisumm.llm.api import (
    GenerationConfig,
    GenerationError,
    GenerationResult,
    Message,
    ModelLoadError,
    PromptMeasurement,
    RuntimeInfo,
    validate_messages,
)
from ukrscisumm.llm.config import ModelConfig

logger = logging.getLogger(__name__)


def is_gemma3_checkpoint(checkpoint: Any) -> bool:
    """Return whether a checkpoint uses the multimodal Gemma 3 conditional generation wrapper.

    Args:
        checkpoint: A Transformers checkpoint configuration.

    Returns:
        True for Gemma 3 checkpoints requiring the native processor and model class.
    """
    return checkpoint.model_type == "gemma3"


def checkpoint_options(config: ModelConfig) -> dict[str, Any]:
    """Return artifact selection options shared by every checkpoint loader.

    Args:
        config: Checkpoint identifier, revision, and cache settings.

    Returns:
        Keyword arguments for Transformers loaders with custom remote code disabled.
    """
    return {
        "revision": config.revision,
        "local_files_only": config.local_files_only,
        "trust_remote_code": False,
    }


def load_checkpoint_metadata(config: ModelConfig) -> tuple[Any, Any]:
    """Load the checkpoint configuration and native tokenizer or processor without weights.

    Gemma 3 checkpoints use AutoProcessor; other decoder-only checkpoints use AutoTokenizer.

    Args:
        config: Checkpoint identifier, revision, and cache settings.

    Returns:
        The Transformers checkpoint configuration and its native chat formatter.
    """
    transformers = importlib.import_module("transformers")
    options = checkpoint_options(config)
    checkpoint = transformers.AutoConfig.from_pretrained(config.model_id, **options)
    if checkpoint.is_encoder_decoder:
        raise ValueError("Only decoder-only chat checkpoints are currently supported")
    processor_class = (
        transformers.AutoProcessor
        if is_gemma3_checkpoint(checkpoint)
        else transformers.AutoTokenizer
    )
    return checkpoint, processor_class.from_pretrained(config.model_id, **options)


def load_pretrained_model(
    config: ModelConfig, checkpoint: Any, device_map: str | None
) -> Any:
    """Load checkpoint weights with the architecture class and configured precision.

    Args:
        config: Checkpoint, precision, and attention settings.
        checkpoint: Configuration returned by load_checkpoint_metadata.
        device_map: Inference device, or None to keep weights on CPU for trainer placement.

    Returns:
        The loaded Transformers model.
    """
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    model_class = (
        transformers.Gemma3ForConditionalGeneration
        if is_gemma3_checkpoint(checkpoint)
        else transformers.AutoModelForCausalLM
    )
    options: dict[str, Any] = {
        **checkpoint_options(config),
        "config": checkpoint,
        "device_map": device_map,
        "dtype": "auto" if config.dtype == "auto" else getattr(torch, config.dtype),
    }
    if config.attn_implementation is not None:
        options["attn_implementation"] = config.attn_implementation
    return model_class.from_pretrained(config.model_id, **options)


def checkpoint_revision(checkpoint: Any, config: ModelConfig) -> str | None:
    """Return the resolved Hub commit, or the requested revision when none was resolved.

    Args:
        checkpoint: A loaded Transformers checkpoint configuration.
        config: Model settings with the optional requested revision.

    Returns:
        The best available checkpoint revision identifier.
    """
    return getattr(checkpoint, "_commit_hash", None) or config.revision


def load_inference_adapter(
    model: Any,
    adapter_path: str,
    model_id: str,
    revision: str | None,
    local_files_only: bool,
) -> Any:
    """Attach a saved PEFT adapter for inference without merging or enabling training.

    Fail when the adapter records a different base checkpoint or base revision, or when
    any parameter remains trainable or outside the base model device.

    Args:
        model: Loaded base model on its execution device.
        adapter_path: Local directory or Hub identifier of the PEFT adapter.
        model_id: Base checkpoint identifier the adapter must have been trained on.
        revision: Resolved base checkpoint revision, or None when unavailable.
        local_files_only: Whether a Hub adapter must come from the local cache.

    Returns:
        The adapted model in evaluation mode.
    """
    peft = importlib.import_module("peft")
    adapter = peft.PeftConfig.from_pretrained(
        adapter_path, local_files_only=local_files_only
    )
    if adapter.base_model_name_or_path not in (None, model_id):
        raise ValueError(
            f"Adapter {adapter_path!r} was trained on "
            f"{adapter.base_model_name_or_path!r}, not {model_id!r}"
        )
    if None not in (adapter.revision, revision) and adapter.revision != revision:
        raise ValueError(
            f"Adapter {adapter_path!r} was trained on revision "
            f"{adapter.revision!r}, not {revision!r}"
        )
    adapted = peft.PeftModel.from_pretrained(
        model,
        adapter_path,
        config=adapter,
        is_trainable=False,
        local_files_only=local_files_only,
    ).eval()
    parameters = list(adapted.parameters())
    if any(parameter.requires_grad for parameter in parameters):
        raise ValueError("Inference adapter loading left trainable parameters")
    if any(str(parameter.device) != str(model.device) for parameter in parameters):
        raise ValueError(f"Adapter parameters are not all on {model.device}")
    return adapted


class HuggingFaceBackend:
    """A lazily constructed, single-device Transformers text inference backend with optional LoRA.

    Args:
        config: Validated checkpoint and runtime settings.
    """

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self._torch: ModuleType | None = None
        self._model: Any = None
        self._processor: Any = None
        self._checkpoint: Any = None
        self._runtime: RuntimeInfo | None = None
        self._is_gemma3 = False

    def _resolve_device(self, torch: ModuleType) -> str:
        device = self._config.device
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                logger.warning(
                    "Automatic device selection chose cpu; large models may be slow"
                )
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ModelLoadError(
                    "CUDA was requested but is unavailable; no CPU fallback was used"
                )
            index = (
                int(device.split(":")[1])
                if ":" in device
                else torch.cuda.current_device()
            )
            if index >= torch.cuda.device_count():
                raise ModelLoadError(f"Requested cuda:{index} is unavailable")
            device = f"cuda:{index}"
        if device == "mps":
            if not torch.backends.mps.is_available():
                raise ModelLoadError("MPS was requested but is unavailable")
            device = "mps:0"
        return device

    def prepare_tokenizer(self) -> None:
        """Explicitly load checkpoint metadata and tokenizer/processor without model weights.

        Reuse this preparation in load(). No accelerator is needed for token counting.
        """
        if self._processor is not None:
            return
        try:
            checkpoint, processor = load_checkpoint_metadata(self._config)
        except Exception as error:
            raise ModelLoadError(
                f"Could not prepare tokenizer for {self._config.model_id!r}: {error}. "
                "Check uv sync --extra inference, checkpoint access and cache."
            ) from error
        self._checkpoint, self._processor, self._is_gemma3 = (
            checkpoint,
            processor,
            is_gemma3_checkpoint(checkpoint),
        )

    def _prepare_inputs(self, messages: Sequence[Message]) -> Any:
        validate_messages(messages)
        if self._processor is None:
            raise RuntimeError(
                "Call prepare_tokenizer() or load() before token counting"
            )
        if self._is_gemma3:
            self._validate_gemma_messages(messages)
        chat = [
            {
                "role": message.role,
                "content": (
                    [{"type": "text", "text": message.content}]
                    if self._is_gemma3
                    else message.content
                ),
            }
            for message in messages
        ]
        return self._processor.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Measure the native prompt after explicit tokenizer preparation.

        Args:
            messages: Ordered text chat turns.

        Returns:
            Exact prompt length, decoder context capacity, checkpoint and revision.
        """
        inputs = self._prepare_inputs(messages)
        context = getattr(
            self._checkpoint.get_text_config(decoder=True),
            "max_position_embeddings",
            None,
        )
        return PromptMeasurement(
            input_tokens=inputs["input_ids"].shape[-1],
            context_limit=context if type(context) is int and context > 0 else None,
            model_id=self._config.model_id,
            revision=checkpoint_revision(self._checkpoint, self._config),
        )

    def count_tokens(self, text: str) -> int:
        """Count raw text tokens without special tokens after tokenizer preparation.

        Args:
            text: Text to tokenize without normalization.

        Returns:
            Native tokenizer token count.
        """
        return len(self.encode_text(text))

    def encode_text(self, text: str) -> list[int]:
        """Encode raw source text after explicit tokenizer preparation.

        Args:
            text: Original text without chat formatting.

        Returns:
            Native token identifiers without added special tokens.
        """
        if self._processor is None:
            raise RuntimeError(
                "Call prepare_tokenizer() or load() before token counting"
            )
        tokenizer = self._processor.tokenizer if self._is_gemma3 else self._processor
        return list(tokenizer.encode(text, add_special_tokens=False))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Decode source tokens without removing special tokens or cleaning whitespace.

        Args:
            tokens: Native token identifiers.

        Returns:
            Decoded source text, subject to the tokenizer's round-trip limitations.
        """
        if self._processor is None:
            raise RuntimeError(
                "Call prepare_tokenizer() or load() before token decoding"
            )
        tokenizer = self._processor.tokenizer if self._is_gemma3 else self._processor
        return tokenizer.decode(
            list(tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def load(self) -> RuntimeInfo:
        """Explicitly initialize the checkpoint once, preserving standard Hub auth and caching.

        Import the optional runtime, validate the execution device, and select loading
        classes from the checkpoint architecture. Attach the configured LoRA adapter in
        inference mode when adapter_path is set. Publish the loaded state only after
        initialization succeeds. ModelLoadError retains the original failure as its cause.

        Returns:
            The effective checkpoint, device, weight precision, revision, and adapter.
        """
        if self._runtime is not None:
            return self._runtime
        try:
            torch = importlib.import_module("torch")
            importlib.import_module("transformers")
        except (ImportError, OSError, RuntimeError) as error:
            raise ModelLoadError(
                f"Could not import inference dependencies: {error}. "
                "Run uv sync --extra inference on the target machine "
                "and verify the PyTorch installation."
            ) from error
        device = self._resolve_device(torch)
        logger.info(
            "Loading model_id=%s revision=%s device=%s dtype=%s attention=%s "
            "local_files_only=%s adapter_path=%s",
            self._config.model_id,
            self._config.revision,
            device,
            self._config.dtype,
            self._config.attn_implementation,
            self._config.local_files_only,
            self._config.adapter_path,
        )
        try:
            self.prepare_tokenizer()
            checkpoint = self._checkpoint
            dtype = self._config.dtype
            native_dtype = getattr(checkpoint, "dtype", None)
            effective_dtype = native_dtype if dtype == "auto" else dtype
            if device.startswith("cuda") and str(effective_dtype) in (
                "bfloat16",
                "torch.bfloat16",
            ):
                with torch.cuda.device(device):
                    if not torch.cuda.is_bf16_supported(including_emulation=False):
                        raise ValueError(
                            f"{device} does not support native bfloat16 execution"
                        )
            model = load_pretrained_model(self._config, checkpoint, device).eval()
            if str(model.device) != device:
                raise ValueError(
                    f"Requested {device}, but the model loaded on {model.device}"
                )
            revision = checkpoint_revision(checkpoint, self._config)
            if self._config.adapter_path is not None:
                model = load_inference_adapter(
                    model,
                    self._config.adapter_path,
                    self._config.model_id,
                    revision,
                    self._config.local_files_only,
                )
            runtime = RuntimeInfo(
                model_id=self._config.model_id,
                device=str(model.device),
                dtype=str(model.dtype),
                revision=revision,
                adapter_path=self._config.adapter_path,
            )
        except Exception as error:
            raise ModelLoadError(
                f"Could not load {self._config.model_id!r} on {device}: {error}. "
                "Check inference dependencies, checkpoint access/cache, and available memory."
            ) from error
        self._torch, self._model, self._runtime = torch, model, runtime
        logger.info("Loaded inference runtime: %s", runtime)
        return runtime

    def _validate_gemma_messages(self, messages: Sequence[Message]) -> None:
        turns = messages[1:] if messages[0].role == "system" else messages
        if not turns or turns[-1].role != "user":
            raise ValueError("Gemma 3 requires a conversation ending in a user message")
        for index, message in enumerate(turns):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if message.role != expected_role:
                raise ValueError(
                    "Gemma 3 requires alternating user/assistant turns after an optional "
                    "initial system message"
                )

    def _resolve_max_new_tokens(self, requested: int | None, input_tokens: int) -> int:
        if requested is not None:
            return requested
        if self._config.max_auto_output_tokens is None:
            raise ValueError(
                "Automatic generation requires an explicit max_auto_output_tokens cap"
            )
        text_config = self._model.config.get_text_config(decoder=True)
        context_limit = getattr(text_config, "max_position_embeddings", None)
        if type(context_limit) is not int or context_limit <= 0:
            raise ValueError(
                "Automatic token budget requires a positive model max_position_embeddings; "
                "set max_new_tokens explicitly for this checkpoint"
            )
        budget = context_limit - input_tokens
        if budget <= 0:
            raise ValueError(
                f"Prompt uses {input_tokens} tokens with context limit {context_limit}; "
                "no room remains for a completion. Shorten the input."
            )
        budget = min(budget, self._config.max_auto_output_tokens)
        logger.info(
            "Automatic token budget: context_limit=%d input_tokens=%d max_new_tokens=%d",
            context_limit,
            input_tokens,
            budget,
        )
        return budget

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Generate text using the checkpoint's native chat template after explicit loading.

        Apply the native template once and decode only tokens beyond the prompt length.
        Reject unsupported Gemma 3 role sequences rather than rewriting them. GenerationError
        retains template, runtime, and decoding exceptions as its cause.

        Args:
            messages: Nonempty text chat turns using the model's supported role sequence.
            config: Request settings, or None to use the configured generation defaults.

        Returns:
            Newly generated assistant text and actual prompt and completion token counts.
        """
        validate_messages(messages)
        if self._runtime is None or self._torch is None:
            raise RuntimeError(
                f"Model {self._config.model_id!r} is not loaded; call load() first"
            )
        if self._is_gemma3:
            self._validate_gemma_messages(messages)
        generation = config if config is not None else self._config.generation
        arguments: dict[str, object] = {
            "do_sample": generation.temperature > 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "use_cache": True,
            "return_dict_in_generate": False,
        }
        if generation.temperature > 0:
            arguments.update(
                temperature=float(generation.temperature),
                top_p=generation.top_p if generation.top_p is not None else 1.0,
                top_k=generation.top_k if generation.top_k is not None else 0,
            )
        try:
            inputs = self._prepare_inputs(messages)
            input_tokens = inputs["input_ids"].shape[-1]
            max_new_tokens = self._resolve_max_new_tokens(
                generation.max_new_tokens, input_tokens
            )
            arguments["max_new_tokens"] = max_new_tokens
            inputs = inputs.to(self._model.device)
            with self._torch.inference_mode():
                sequences = self._model.generate(**inputs, **arguments)
            completion = sequences[0][input_tokens:]
            text = self._processor.decode(completion, skip_special_tokens=True)
        except Exception as error:
            raise GenerationError(
                f"Text generation failed for {self._config.model_id!r} on "
                f"{self._runtime.device}: {error}"
            ) from error
        return GenerationResult(
            text=text,
            model_id=self._config.model_id,
            input_tokens=input_tokens,
            output_tokens=len(completion),
            max_new_tokens=max_new_tokens,
        )
