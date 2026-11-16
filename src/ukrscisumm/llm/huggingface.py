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


class HuggingFaceBackend:
    """A lazily constructed, single-device Transformers text inference backend.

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
        options = {
            "revision": self._config.revision,
            "local_files_only": self._config.local_files_only,
            "trust_remote_code": False,
        }
        try:
            transformers = importlib.import_module("transformers")
            checkpoint = transformers.AutoConfig.from_pretrained(
                self._config.model_id, **options
            )
            if checkpoint.is_encoder_decoder:
                raise ValueError(
                    "Only decoder-only chat checkpoints are currently supported"
                )
            is_gemma3 = checkpoint.model_type == "gemma3"
            processor_class = (
                transformers.AutoProcessor if is_gemma3 else transformers.AutoTokenizer
            )
            processor = processor_class.from_pretrained(
                self._config.model_id, **options
            )
        except Exception as error:
            raise ModelLoadError(
                f"Could not prepare tokenizer for {self._config.model_id!r}: {error}. "
                "Check uv sync --extra inference, checkpoint access and cache."
            ) from error
        self._checkpoint, self._processor, self._is_gemma3 = (
            checkpoint,
            processor,
            is_gemma3,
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
            revision=getattr(self._checkpoint, "_commit_hash", None)
            or self._config.revision,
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
        classes from the checkpoint architecture. Publish the loaded state only after
        initialization succeeds. ModelLoadError retains the original failure as its cause.

        Returns:
            The effective checkpoint, device, weight precision, and available revision.
        """
        if self._runtime is not None:
            return self._runtime
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except (ImportError, OSError, RuntimeError) as error:
            raise ModelLoadError(
                f"Could not import inference dependencies: {error}. "
                "Run uv sync --extra inference on the target machine "
                "and verify the PyTorch installation."
            ) from error
        device = self._resolve_device(torch)
        logger.info(
            "Loading model_id=%s revision=%s device=%s dtype=%s attention=%s local_files_only=%s",
            self._config.model_id,
            self._config.revision,
            device,
            self._config.dtype,
            self._config.attn_implementation,
            self._config.local_files_only,
        )
        artifact_options = {
            "revision": self._config.revision,
            "local_files_only": self._config.local_files_only,
            "trust_remote_code": False,
        }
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
            is_gemma3 = self._is_gemma3
            model_class = (
                transformers.Gemma3ForConditionalGeneration
                if is_gemma3
                else transformers.AutoModelForCausalLM
            )
            model_options = {
                **artifact_options,
                "config": checkpoint,
                "device_map": device,
                "dtype": "auto" if dtype == "auto" else getattr(torch, dtype),
            }
            if self._config.attn_implementation is not None:
                model_options["attn_implementation"] = self._config.attn_implementation
            model = model_class.from_pretrained(
                self._config.model_id, **model_options
            ).eval()
            if str(model.device) != device:
                raise ValueError(
                    f"Requested {device}, but the model loaded on {model.device}"
                )
            runtime = RuntimeInfo(
                model_id=self._config.model_id,
                device=str(model.device),
                dtype=str(model.dtype),
                revision=getattr(checkpoint, "_commit_hash", None)
                or self._config.revision,
            )
        except Exception as error:
            raise ModelLoadError(
                f"Could not load {self._config.model_id!r} on {device}: {error}. "
                "Check inference dependencies, checkpoint access/cache, and available memory."
            ) from error
        self._torch, self._model = torch, model
        self._is_gemma3, self._runtime = is_gemma3, runtime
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
