import socket

import pytest


@pytest.fixture(autouse=True)
def reject_network_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail ordinary tests if any code attempts an outbound network connection."""

    def reject_connection(*arguments: object, **options: object) -> None:
        raise AssertionError(
            "Unit tests must not access the network or download model artifacts"
        )

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket, "create_connection", reject_connection)
