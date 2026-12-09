"""What a head borrows from the host that runs it.

The heads in this package run inside NAM, which owns the parser, the axis
encoders and the CPU budget. They reach those through the hooks here, never
by importing NAM, so the package installs and tests on its own:

- ``parser()``: the NLP backend whose parse a head reads from
  ``context["spacy_doc"]``. Heads never parse at encode time; training,
  calibration and the codebook's parser fingerprint do. NAM registers its
  rule backend. Without a host, ``parser()`` raises ``HostUnavailable`` and
  the tests that need it skip.
- ``axis_encoder(slot)``: the host's built-in encoder for an axis slot
  (None for anchor and facet slots, and without a host).
- ``ort_session_options(max_threads)``: onnxruntime options sized for this
  process. The host's version reads the container's CPU limit; the fallback
  uses ``os.cpu_count()``.
- ``export(slot, name, default)``: an export (``nam_heads.sdk.exports``) of the
  implementation the host selected for ``slot``, and ``impl_key(slot)``, a stable
  identity of that implementation. NAM registers its head-slot selection; the
  fallback reads the installed ``nam.heads`` entry points (``nlp.rule`` for the
  parser slot, ``<slot>.default`` for every other slot).
- ``session_kv()``: the host's client for the session bucket, which the default
  heads' production stores (``impls/*/default/storage``, backend "kv") keep
  their state in. NAM registers its data-service client; nam-lite registers its
  local store. Without a host it raises ``HostUnavailable``: a store that
  silently lived in process memory would lose every write, so there is no
  fallback here (a factory's own ``memory`` backend is the explicit choice).
- ``open_store(spec, slot, impl, mode)``: a head store handle
  (``nam_heads.sdk.store``). The host's backs it with its session bucket and
  node caches; the fallback is an in-memory store, shared by scope within the
  process, writable unless ``mode`` is "query".
- ``head_file(path)``: where a head reads one of its own files (``path``, inside its package: a lexicon, an
  ONNX model, a directory of them). A head never opens its package files directly; it asks here. With a
  models root set (``set_models_root``: nam-lite's ``<store>/models``, fetched from the published download)
  and that implementation's files there, complete (``<root>/<slot>.<name>@<version>/model.json``), the
  answer is the same relative path under that directory; otherwise ``path`` itself, so the cluster and every
  install that carries its heads' files read them from the package as before. This is what lets a binary
  carry the heads' code only (nam docs/design-nam-lite.md section 5).
"""

import importlib
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


class HostUnavailable(RuntimeError):
    """A hook was called that no host has registered."""


_parser_factory: Optional[Callable[[], Any]] = None
_parser: Any = None
_axis_encoder_factory: Optional[Callable[[str], Any]] = None
_ort_options: Optional[Callable[..., Any]] = None


def set_parser_factory(factory: Optional[Callable[[], Any]]) -> None:
    """``factory()`` returns an object with ``parse(text) -> doc``; ``doc.sents``
    yields token spans with ``.ents``. Built once, on first use."""
    global _parser_factory, _parser
    _parser_factory, _parser = factory, None


def has_parser() -> bool:
    return _parser_factory is not None


def parser():
    global _parser
    if _parser_factory is None:
        raise HostUnavailable(
            "no parser registered: run inside NAM, or call "
            "nam_heads.sdk.host.set_parser_factory(...) first")
    if _parser is None:
        _parser = _parser_factory()
    return _parser


def set_axis_encoder_factory(factory: Optional[Callable[[str], Any]]) -> None:
    global _axis_encoder_factory
    _axis_encoder_factory = factory


def axis_encoder(slot: str):
    return _axis_encoder_factory(slot) if _axis_encoder_factory is not None else None


def set_ort_session_options(fn: Optional[Callable[..., Any]]) -> None:
    global _ort_options
    _ort_options = fn


def ort_session_options(max_threads: Optional[int] = None):
    """onnxruntime SessionOptions: intra-op threads capped at ``max_threads``,
    inter-op 1."""
    if _ort_options is not None:
        return _ort_options(max_threads=max_threads)
    import onnxruntime as ort

    n = os.cpu_count() or 1
    if max_threads is not None:
        n = max(1, min(n, int(max_threads)))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n
    opts.inter_op_num_threads = 1
    return opts


_session_kv_factory: Optional[Callable[[], Any]] = None


def set_session_kv_factory(factory: Optional[Callable[[], Any]]) -> None:
    """``factory()`` returns the session-bucket client. It is called on every
    ``session_kv()``, so a host that wants one client per process returns the
    same object each time."""
    global _session_kv_factory
    _session_kv_factory = factory


def has_session_kv() -> bool:
    return _session_kv_factory is not None


def session_kv():
    """The session-bucket client the host registered (``set_session_kv_factory``)."""
    if _session_kv_factory is None:
        raise HostUnavailable(
            "no session store registered: run inside a host, or call "
            "nam_heads.sdk.host.set_session_kv_factory(...) first")
    return _session_kv_factory()


_store_factory: Optional[Callable[..., Any]] = None
_memory_stores: dict = {}


def set_store_factory(factory: Optional[Callable[..., Any]]) -> None:
    """``factory(spec, slot, impl, mode) -> HeadStore``."""
    global _store_factory
    _store_factory = factory


def open_store(spec, slot: str, impl: str, mode: str = "ingest"):
    """A handle on one declared store for an implementation of ``slot``."""
    if _store_factory is not None:
        return _store_factory(spec, slot, impl, mode)
    from .store import MemoryStore

    key = (slot, spec.name) if spec.scope == "slot" else (slot, impl, spec.name)
    data = _memory_stores.setdefault(key, {})
    return MemoryStore(spec, writable=(mode != "query"), shared=data)


def reset_memory_stores() -> None:
    """Drop the fallback stores (tests)."""
    _memory_stores.clear()


# ---------------------------------------------------------------- exports

MISSING = object()


class ExportUnavailable(LookupError):
    """No implementation could be resolved for the slot, or it does not provide the export."""


class ExportResolver:
    """What a host registers with ``set_export_resolver``."""

    def export(self, slot: str, name: str, default: Any = MISSING) -> Any:
        raise NotImplementedError

    def impl_key(self, slot: str) -> str:
        raise NotImplementedError


_resolver: Optional[ExportResolver] = None
_resolver_lock = threading.Lock()


def set_export_resolver(resolver: Optional[ExportResolver]) -> None:
    """The host's slot selection (None restores the installed-defaults fallback)."""
    global _resolver
    with _resolver_lock:
        _resolver = resolver


def _current_resolver() -> ExportResolver:
    global _resolver
    r = _resolver
    if r is None:
        with _resolver_lock:
            if _resolver is None:
                _resolver = InstalledDefaults()
            r = _resolver
    return r


def export(slot: str, name: str, default: Any = MISSING) -> Any:
    """Export ``name`` of the implementation selected for ``slot``: ``default`` when it does not
    provide one, ``ExportUnavailable`` when there is no default."""
    return _current_resolver().export(slot, name, default)


def impl_key(slot: str) -> str:
    """A stable identity of the implementation selected for ``slot``."""
    return _current_resolver().impl_key(slot)


class InstalledDefaults(ExportResolver):
    """Selects from the installed ``nam.heads`` entry points: ``selection`` maps slot -> name;
    ``nlp`` defaults to ``rule``, every other slot to ``default``."""

    def __init__(self, selection: Optional[Dict[str, str]] = None):
        self._selection = dict({"nlp": "rule"}, **(selection or {}))
        self._lock = threading.RLock()
        self._impls: Optional[Dict[Tuple[str, str], Any]] = None
        self._provides: Dict[str, Dict[str, Any]] = {}
        self._values: Dict[Tuple[str, str], Any] = {}

    def _impl(self, slot: str):
        from .impl_meta import installed
        if self._impls is None:
            self._impls = {(i.slot, i.name): i for i in installed()}
        name = self._selection.get(slot, "default")
        impl = self._impls.get((slot, name))
        if impl is None:
            raise ExportUnavailable(f"no installed implementation {slot}.{name}")
        return impl

    def impl_key(self, slot: str) -> str:
        with self._lock:
            return self._impl(slot).package

    def export(self, slot: str, name: str, default: Any = MISSING) -> Any:
        from .exports import load_export, parse_provides
        from .impl_meta import read_impl_meta
        with self._lock:
            impl = self._impl(slot)
            provides = self._provides.get(impl.package)
            if provides is None:
                meta, _problems = read_impl_meta(impl.head)
                meta = meta or {}
                provides = parse_provides(meta.get("provides"), meta.get("contract", ""))
                self._provides[impl.package] = provides
            ref = provides.get(name)
            if ref is None:
                if default is MISSING:
                    raise ExportUnavailable(f"{slot}.{impl.name} does not provide {name!r}")
                return default
            key = (impl.package, name)
            if key not in self._values:
                self._values[key] = load_export(impl.package, ref)
            return self._values[key]

    def parser(self):
        """A new instance of the selected ``nlp`` implementation's ``Parser`` (the one subclass its
        ``head.py`` defines). A host without its own parser registers it:
        ``set_parser_factory(InstalledDefaults().parser)``."""
        from .parser import Parser
        with self._lock:
            module = self._impl("nlp").module
        mod = importlib.import_module(module)
        classes = [v for v in vars(mod).values()
                   if isinstance(v, type) and issubclass(v, Parser) and v is not Parser
                   and v.__module__ == mod.__name__]
        if len(classes) != 1:
            raise ExportUnavailable(f"{module} defines {len(classes)} Parser subclasses, not 1")
        return classes[0]()


# ---- a head's own files -----------------------------------------------------------------------

MODEL_JSON = "model.json"      # written last into a published or fetched model directory: it is complete
_models_root: Optional[Path] = None
_head_packages: Dict[Path, Optional[Tuple[Path, str]]] = {}
_head_lock = threading.Lock()


def set_models_root(path) -> None:
    """The directory holding the heads' published files, one ``<slot>.<name>@<version>/`` each (None: none)."""
    global _models_root
    _models_root = Path(path) if path is not None else None


def models_root() -> Optional[Path]:
    return _models_root


def _package_of(d: Path) -> Optional[Tuple[Path, str]]:
    """(package directory, "<slot>.<name>@<version>") of the head package ``d`` is in, or None."""
    with _head_lock:
        if d in _head_packages:
            return _head_packages[d]
    found = None
    for cand in (d, *d.parents):
        head = cand / "head.py"
        if head.is_file():
            from .impl_meta import read_module_literal
            try:
                meta = read_module_literal(head, ("IMPL_META",)).get("IMPL_META") or {}
            except Exception:  # noqa: BLE001 -- not a head package's head.py
                meta = {}
            if all(isinstance(meta.get(k), str) and meta.get(k) for k in ("slot", "name", "version")):
                found = (cand, f"{meta['slot']}.{meta['name']}@{meta['version']}")
            break
    with _head_lock:
        _head_packages[d] = found
    return found


def head_package(path) -> Optional[Tuple[Path, str]]:
    """(package directory, implementation id) of the head package holding ``path``, or None."""
    p = Path(path).resolve()
    return _package_of(p if p.is_dir() else p.parent)


def head_files_dir(impl_id: str) -> Optional[Path]:
    """The complete published files of ``impl_id`` under the models root, or None."""
    root = _models_root
    if root is None:
        return None
    d = root / impl_id
    return d if (d / MODEL_JSON).is_file() else None


def head_file(path) -> Path:
    """Where to read ``path``, a file or directory inside a head's package (module docstring)."""
    p = Path(path)
    if _models_root is None:
        return p
    hp = head_package(p)
    if hp is None:
        return p
    pkg, impl_id = hp
    d = head_files_dir(impl_id)
    if d is None:
        return p
    return d.joinpath(*p.resolve().relative_to(pkg).parts)
