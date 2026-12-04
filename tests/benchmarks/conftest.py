from importlib import import_module

import pytest


@pytest.fixture(autouse=True)
def set_worker_dimension(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    dimension = getattr(request.module, "NDIM_TEST", None)
    if dimension is not None:
        worker = import_module("_benchmark_worker")
        monkeypatch.setattr(worker, "NDIM", dimension)
