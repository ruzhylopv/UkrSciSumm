from collections.abc import Callable
from typing import Any

import pytest

from ukrscisumm.training import AdapterConfig
from ukrscisumm.training.lora import attach_lora, build_target_pattern, inspect_adapter

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def test_gemma3_lora_is_scoped_to_the_language_decoder(
    make_gemma3: Callable[[], Any],
) -> None:
    """Adapt every decoder projection, freeze vision and base weights, and count them."""
    config = AdapterConfig(
        r=4, lora_alpha=8, lora_dropout=0.1, init_lora_weights="gaussian"
    )
    model, report = attach_lora(make_gemma3(), config, revision="commit-1")
    assert report.decoder_prefix == "model.language_model"
    assert len(report.adapted_modules) == 14
    assert all(
        name.startswith("model.language_model.layers.")
        for name in report.adapted_modules
    )
    base = model.get_base_model()
    trainable = [name for name, p in base.named_parameters() if p.requires_grad]
    assert trainable and all(".lora_A." in n or ".lora_B." in n for n in trainable)
    assert not any(
        p.requires_grad
        for name, p in base.named_parameters()
        if "vision_tower" in name or "multi_modal_projector" in name
    )
    assert report.trainable_parameters == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    assert report.total_parameters == sum(p.numel() for p in model.parameters())
    adapter = model.peft_config["default"]
    assert (adapter.r, adapter.lora_alpha, adapter.lora_dropout) == (4, 8, 0.1)
    assert adapter.init_lora_weights == "gaussian"
    assert adapter.revision == "commit-1"
    assert adapter.target_modules == report.target_pattern


def test_unscoped_or_unknown_targets_are_rejected(
    make_gemma3: Callable[[], Any],
) -> None:
    """Fail on vision-only names, vision adapters, and unexpected trainable weights."""
    with pytest.raises(ValueError, match="out_proj"):
        build_target_pattern(make_gemma3(), ("q_proj", "out_proj"))
    model = make_gemma3()
    prefix, pattern = build_target_pattern(model, ("q_proj",))
    unscoped = peft.get_peft_model(
        model, peft.LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM")
    )
    with pytest.raises(ValueError, match="outside the decoder"):
        inspect_adapter(unscoped, prefix, pattern)
    model, report = attach_lora(make_gemma3(), AdapterConfig(r=2))
    norm = model.get_base_model().model.language_model.norm.weight
    norm.requires_grad = True
    with pytest.raises(ValueError, match="language_model.norm"):
        inspect_adapter(model, report.decoder_prefix, report.target_pattern)


def test_causal_language_models_use_their_base_decoder() -> None:
    """Scope adaptation through the generic decoder accessor for text-only models."""
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    with torch.device("meta"):
        model, report = attach_lora(
            transformers.LlamaForCausalLM(config), AdapterConfig(r=2)
        )
    assert report.decoder_prefix == "model"
    assert len(report.adapted_modules) == 7
    assert report.trainable_parameters > 0
    assert all(parameter.is_meta for parameter in model.parameters())
