"""Each head's session store answers to the neutral backend name "kv", and is the host's
(``nam_heads.sdk.host.session_kv``): the factories import nothing from a host."""
from __future__ import annotations

import importlib

import pytest

# The default heads' stores use nam_core's caches (nam_core.storage), as they run on any host.
pytest.importorskip("nam_core", reason="the default heads' stores need nam_core")

FACTORIES = {
    "entity": ("nam_heads.impls.entity.default.storage.factory", "create_entity_store"),
    "attribute": ("nam_heads.impls.attribute.default.storage.factory", "_make_store"),
    "affordance": ("nam_heads.impls.affordance.default.storage.factory", "_make_store"),
    "context": ("nam_heads.impls.context.default.storage.factory", "_make_store"),
}


class _KV:
    """Stands in for the session client the host registers."""


@pytest.fixture
def registry():
    """The host's session store (nam_heads.sdk.host.session_kv), faked: records each call."""
    from nam_heads.sdk import host
    seen = []

    def factory():
        seen.append("ingest-session")
        return _KV()

    prev = host._session_kv_factory
    host.set_session_kv_factory(factory)
    try:
        yield seen
    finally:
        host.set_session_kv_factory(prev)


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


CREATE = {
    "entity": ("nam_heads.impls.entity.default.storage.factory", "create_entity_store"),
    "attribute": ("nam_heads.impls.attribute.default.storage.factory", "create_category_store"),
    "affordance": ("nam_heads.impls.affordance.default.storage.factory", "create_category_store"),
    "context": ("nam_heads.impls.context.default.storage.factory", "create_context_store"),
}


@pytest.mark.parametrize("slot", sorted(CREATE))
def test_with_no_host_kv_is_refused_not_silently_memory(slot, caplog):
    """No session store registered: with no fallback the factory raises; with the memory fallback it
    says so in a warning. It never quietly keeps head state in process memory."""
    from nam_heads.sdk import host
    module, fn = CREATE[slot]
    create = getattr(importlib.import_module(module), fn)
    prev = host._session_kv_factory
    host.set_session_kv_factory(None)
    try:
        with pytest.raises(host.HostUnavailable):
            create("kv", fallback=None)
        caplog.clear()
        with caplog.at_level("WARNING"):
            store = create("kv", fallback="memory")
        assert "Memory" in type(store).__name__
        assert any("no session store registered" in r.getMessage() for r in caplog.records)
    finally:
        host.set_session_kv_factory(prev)
