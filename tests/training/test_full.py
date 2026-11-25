from collections.abc import Callable
from typing import Any

import pytest

from ukrscisumm.training import AdapterConfig
from ukrscisumm.training.full import inspect_full_model, prepare_full_model
from ukrscisumm.training.lora import attach_lora

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")


def test_full_model_trains_the_whole_language_model_only(
    make_gemma3: Callable[[], Any],
) -> None:
    """Train decoder, norms, embeddings, and tied head; freeze vision; add no adapters."""
    model = make_gemma3()
    report = prepare_full_model(model)
    language = model.model.language_model
    assert all(parameter.requires_grad for parameter in language.parameters())
    assert model.lm_head.weight is language.embed_tokens.weight
    assert not any(
        parameter.requires_grad
        for module in (model.model.vision_tower, model.model.multi_modal_projector)
        for parameter in module.parameters()
    )
    assert not any("lora_" in name for name, _ in model.named_parameters())
    unique = {id(parameter): parameter for parameter in model.parameters()}
    assert report.total_parameters == sum(p.numel() for p in unique.values())
    assert report.trainable_parameters == sum(
        p.numel() for p in unique.values() if p.requires_grad
    )
    assert report.language_parameters == report.trainable_language_parameters
    assert report.language_parameters == sum(p.numel() for p in language.parameters())
    assert report.trainable_non_language_parameters == 0
    assert report.frozen_parameters == report.non_language_parameters > 0
    assert report.decoder_prefix == "model.language_model"
    assert report.frozen_modules == (
        "model.vision_tower",
        "model.multi_modal_projector",
    )
    assert report.tied_parameters == {
        "lm_head.weight": "model.language_model.embed_tokens.weight"
    }


def test_unexpected_full_trainability_is_rejected(
    make_gemma3: Callable[[], Any],
) -> None:
    """Fail on frozen language weights, trainable vision weights, or attached adapters."""
    model = make_gemma3()
    prepare_full_model(model)
    model.model.language_model.layers[1].mlp.down_proj.weight.requires_grad = False
    with pytest.raises(ValueError, match="layers.1.mlp.down_proj"):
        inspect_full_model(model)
    model = make_gemma3()
    prepare_full_model(model)
    model.model.multi_modal_projector.mm_input_projection_weight.requires_grad = True
    with pytest.raises(ValueError, match="multi_modal_projector"):
        inspect_full_model(model)
    adapted, _ = attach_lora(make_gemma3(), AdapterConfig(r=2))
    with pytest.raises(ValueError, match="PEFT"):
        inspect_full_model(adapted)
