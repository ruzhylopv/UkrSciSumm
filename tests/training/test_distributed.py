import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ukrscisumm.training.trainer import (
    describe_distribution,
    verify_distributed_strategy,
)

accelerate = pytest.importorskip("accelerate")
launch = pytest.importorskip("accelerate.commands.launch")
pytest.importorskip("transformers")

FSDP_CONFIG = Path("config/accelerate_fsdp2.yaml")


@pytest.fixture
def fsdp_plugin(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Translate the launcher file with Accelerate's own launch code into a plugin."""
    arguments = launch.launch_command_parser().parse_args(
        ["--config_file", str(FSDP_CONFIG), "scripts/train_sft.py"]
    )
    arguments = launch._validate_launch_command(arguments)[0]
    assert arguments.num_processes == 4
    for name, value in accelerate.utils.prepare_multi_gpu_env(arguments).items():
        if name.startswith(("ACCELERATE_", "FSDP_")):
            monkeypatch.setenv(name, value)
    return accelerate.utils.FullyShardedDataParallelPlugin()


def test_launcher_configures_fsdp2_for_gemma3(
    fsdp_plugin: Any, make_gemma3: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shard Gemma 3 layers with FSDP2 and explicit classes the default policy lacks."""
    assert fsdp_plugin.fsdp_version == 2
    assert fsdp_plugin.reshard_after_forward is True
    assert fsdp_plugin.cpu_ram_efficient_loading is True
    assert fsdp_plugin.activation_checkpointing is False
    assert "SHARDED_STATE_DICT" in str(fsdp_plugin.state_dict_type)
    model = make_gemma3()
    fsdp_plugin.set_auto_wrap_policy(model)
    assert fsdp_plugin.transformer_cls_names_to_wrap == [
        "Gemma3DecoderLayer",
        "SiglipEncoderLayer",
    ]
    monkeypatch.delenv("FSDP_TRANSFORMER_CLS_TO_WRAP")
    default = accelerate.utils.FullyShardedDataParallelPlugin()
    with pytest.raises(ValueError, match="SiglipTextEmbeddings"):
        default.set_auto_wrap_policy(model)


def test_unsupported_parallelism_is_rejected(fsdp_plugin: Any) -> None:
    """Require FSDP2 for multi-process full SFT and keep LoRA on DDP or one process."""

    def trainer(plugin: Any, world_size: int) -> SimpleNamespace:
        state = SimpleNamespace(fsdp_plugin=plugin)
        distributed_type = accelerate.utils.DistributedType.FSDP
        return SimpleNamespace(
            accelerator=SimpleNamespace(state=state, distributed_type=distributed_type),
            args=SimpleNamespace(world_size=world_size),
        )

    verify_distributed_strategy(trainer(None, 1), "full")
    verify_distributed_strategy(trainer(None, 4), "lora")
    verify_distributed_strategy(trainer(fsdp_plugin, 4), "full")
    with pytest.raises(RuntimeError, match="requires FSDP2"):
        verify_distributed_strategy(trainer(None, 4), "full")
    with pytest.raises(RuntimeError, match="torchrun"):
        verify_distributed_strategy(trainer(fsdp_plugin, 4), "lora")
    with pytest.raises(RuntimeError, match="FSDP1"):
        verify_distributed_strategy(trainer(SimpleNamespace(fsdp_version=1), 4), "full")
    description = describe_distribution(trainer(fsdp_plugin, 4))
    assert description["distributed_type"] == "FSDP"
    assert json.loads(json.dumps(description))["fsdp"]["version"] == 2
