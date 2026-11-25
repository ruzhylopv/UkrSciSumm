import json
from pathlib import Path

from ukrscisumm.training.artifacts import list_checkpoints, write_json


def test_metadata_is_utf8_and_checkpoints_are_ordered(tmp_path: Path) -> None:
    """Write readable JSON records and list resumable checkpoints by step."""
    path = tmp_path / "run.json"
    write_json(path, {"status": "running"})
    write_json(path, {"status": "completed", "note": "Науковий виклад"})
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "completed"
    assert "Науковий" in path.read_text(encoding="utf-8")
    for name in ("checkpoint-100", "checkpoint-20", "checkpoint-final", "adapter"):
        (tmp_path / name).mkdir()
    assert list_checkpoints(tmp_path) == [
        str(tmp_path / "checkpoint-20"),
        str(tmp_path / "checkpoint-100"),
    ]
    assert list_checkpoints(tmp_path / "missing") == []
