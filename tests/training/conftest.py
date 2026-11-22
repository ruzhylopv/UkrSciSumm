from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

SPECIAL_TOKENS = (
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<start_of_image>",
    "<end_of_image>",
    "<image_soft_token>",
)
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}"
    "<start_of_turn>{{ role }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% else %}{% for item in message['content'] %}"
    "{% if item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
    "{% endfor %}{% endif %}"
    "<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)
CORPUS = (
    "Зроби стислий науковий виклад наведеного розділу дисертації українською мовою.",
    "Збережи ключові наукові твердження, методологію, результати та висновки.",
    "У розділі запропоновано метод оцінювання ґрунтів із точністю 94,2 %.",
    "user model document",
)


def build_tokenizer() -> Any:
    """Train a tiny byte-level tokenizer with Gemma-style special tokens offline."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        extra_special_tokens={
            "boi_token": "<start_of_image>",
            "eoi_token": "<end_of_image>",
            "image_token": "<image_soft_token>",
        },
        chat_template=CHAT_TEMPLATE,
    )


def build_gemma3(vocab_size: int = 600, token_ids: dict[str, int] | None = None) -> Any:
    """Construct a tiny randomly initialized Gemma 3 model with a vision tower."""
    transformers = pytest.importorskip("transformers")
    ids = token_ids or {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    config = transformers.Gemma3Config(
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "max_position_embeddings": 512,
            "sliding_window": 64,
            "bos_token_id": ids["<bos>"],
            "eos_token_id": ids["<eos>"],
            "pad_token_id": ids["<pad>"],
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 16,
            "patch_size": 4,
        },
        mm_tokens_per_image=4,
        boi_token_index=ids["<start_of_image>"],
        eoi_token_index=ids["<end_of_image>"],
        image_token_index=ids["<image_soft_token>"],
    )
    model = transformers.Gemma3ForConditionalGeneration(config)
    model.generation_config.eos_token_id = [ids["<eos>"], ids["<end_of_turn>"]]
    return model


@pytest.fixture
def make_gemma3() -> Callable[[], Any]:
    """Provide a builder of fresh tiny Gemma 3 models without saved artifacts."""
    return build_gemma3


@pytest.fixture(scope="session")
def gemma3_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a tiny Gemma 3 checkpoint and native processor to a local directory."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    transformers.set_seed(2026)
    tokenizer = build_tokenizer()
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKENS}
    processor = transformers.Gemma3Processor(
        image_processor=transformers.Gemma3ImageProcessorPil(
            size={"height": 16, "width": 16}
        ),
        tokenizer=tokenizer,
        chat_template=CHAT_TEMPLATE,
        image_seq_length=4,
    )
    directory = tmp_path_factory.mktemp("tiny-gemma3")
    build_gemma3(len(tokenizer), ids).save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory


def force_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Accelerate and Transformers both select CPU, including on Apple MPS hosts."""
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(
        "transformers.training_args.is_torch_mps_available", lambda *args: False
    )


@pytest.fixture
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the trainer onto CPU even when an Apple or CUDA accelerator is visible."""
    pytest.importorskip("transformers")
    force_cpu(monkeypatch)


@pytest.fixture(scope="module")
def cpu_module() -> Iterator[None]:
    """Force CPU training for module-scoped fixtures that train once."""
    pytest.importorskip("transformers")
    with pytest.MonkeyPatch.context() as patcher:
        force_cpu(patcher)
        yield
