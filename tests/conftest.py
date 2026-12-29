from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture(autouse=True)
def no_real_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("A test tried to reach the network")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
