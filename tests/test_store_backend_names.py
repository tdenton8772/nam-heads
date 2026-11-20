"""Each head's session store answers to the neutral backend name "kv"."""
from __future__ import annotations

import importlib

import pytest

FACTORIES = {
    "entity": ("nam_heads.impls.entity.default.storage.factory", "create_entity_store"),
    "attribute": ("nam_heads.impls.attribute.default.storage.factory", "_make_store"),
    "affordance": ("nam_heads.impls.affordance.default.storage.factory", "_make_store"),
    "context": ("nam_heads.impls.context.default.storage.factory", "_make_store"),
}


class _KV:
    """Stands in for the session client the factories fetch from the registry."""


@pytest.fixture
def registry(monkeypatch):
    kv_registry = pytest.importorskip("src.storage.backends.kv_registry")
    seen = []

    def get_or_create(name, **_kw):
        seen.append(name)
        return _KV()

    monkeypatch.setattr(kv_registry.KVRegistry, "get_or_create", staticmethod(get_or_create))
    return seen


@pytest.mark.parametrize("slot", sorted(FACTORIES))
def test_kv_selects_the_session_store(slot, registry):
    module, fn = FACTORIES[slot]
    make = getattr(importlib.import_module(module), fn)
    store = make("kv", None)
    assert registry == ["ingest-session"]
    assert "Memory" not in type(store).__name__


@pytest.mark.parametrize("slot", sorted(FACTORIES))
def test_memory_does_not_touch_the_session_client(slot, registry):
    module, fn = FACTORIES[slot]
    make = getattr(importlib.import_module(module), fn)
    make("memory", None)
    assert registry == []
