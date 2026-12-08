"""The merge rules a head store's values follow, shared by every process.

A store's key families each declare one of these (``IMPL_META["stores"]``).
The host applies the same function wherever a value meets an older one: the
head's in-process cache on ``put``, the node cache's writer, and the session
bucket's batched compare-and-set. So a merge runs on any implementation's data
in host processes, and that is why the set is closed: a new rule is a change to
this module, reviewed like the rest of the SDK.

Every function is ``merge(old: bytes | None, new: bytes) -> bytes``. ``old`` is
None when the key has no value yet.

- ``lww``           last writer wins (the new value)
- ``first_writer``  keep the existing value
- ``append_set``    a JSON list; the union of both, in first-seen order
- ``vote_set``      ``{"canonical_value": <json {kind: {"votes": {v: [w]}}}>,
                    "confidence"}``: per value, the union of witnesses (at most
                    8); confidence is the weakest kind's top share
- ``g_counter``     JSON doc with ``"_g": {field: {witness: n}}`` and
                    ``"_go": {ontology: {witness: n}}``: per witness, the max;
                    totals recomputed; descriptive fields from the seed doc

``vote_set`` and ``g_counter`` reproduce, byte for byte, NAM's context and
affordance store merges (tests/test_store.py checks this against NAM when
NAM_SRC is set). A value of another shape passes through as ``lww``, as there.

One rule of the closed set is parameterized by an implementation export
(``PARAMETERIZED``): it needs a function only the implementation has, so the
host resolves that export for the slot and binds it (``bind``). A rule whose
export cannot be resolved is not applied: the host keeps its plain behaviour
and never guesses.

- ``attribute_row`` (export ``category_for(row) -> str``): an attribute store
  row, ``json.dumps(row, sort_keys=True)``. Set fields are unioned (kinds,
  ontologies, classes), support lists are bounded min-sets (person_support,
  kind_support: the ROLE_SUPPORT / KIND_SUPPORT smallest), and the seed flags
  stay (role_source "seed", kind False from the seed); role and kind are learned
  once a support list is full. A curated row (confidence >= 1.0) keeps its
  category; otherwise the category is ``category_for(merged row)`` at
  confidence 0.5. It is ``learning.merge(row, observation)`` of the default
  attribute implementation, lifted to two rows: commutative and idempotent.
  Both values must be JSON objects, else the new value passes through.

Session push (design-nam-lite 12.7 item 3) applies a key's rule in both orders:
if they agree, the pair merged and the result is written; if not, the rule let
one side pass through, and the cluster's value stands.
"""

from __future__ import annotations

import json
from typing import Callable, Dict, Optional, Tuple

Merge = Callable[[Optional[bytes], bytes], bytes]

MAX_WITNESSES = 8
COUNTER_FIELDS = ("count", "bare", "inflected")


def lww(old: Optional[bytes], new: bytes) -> bytes:
    return new


def first_writer(old: Optional[bytes], new: bytes) -> bytes:
    return new if old is None else old


def append_set(old: Optional[bytes], new: bytes) -> bytes:
    try:
        a = json.loads(old) if old else []
        b = json.loads(new)
    except ValueError:
        return new
    if not isinstance(a, list) or not isinstance(b, list):
        return new
    out, seen = [], set()
    for item in a + b:
        k = json.dumps(item, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(item)
    return json.dumps(out, separators=(",", ":")).encode()


# ---- vote_set (context store) ---------------------------------------------------

def _votes_doc(payload: Optional[bytes]) -> Optional[dict]:
    if not payload:
        return None
    try:
        outer = json.loads(payload.decode("utf-8") if isinstance(payload, bytes) else payload)
        doc = json.loads(outer["canonical_value"])
    except Exception:
        return None
    if not isinstance(doc, dict) or not doc:
        return None
    for v in doc.values():
        if not isinstance(v, dict) or not isinstance(v.get("votes"), dict):
            return None
    return doc


def vote_set(old: Optional[bytes], new: bytes) -> bytes:
    a, b = _votes_doc(old), _votes_doc(new)
    if a is None or b is None:
        return new
    out = {}
    for kind in sorted(set(a) | set(b)):
        votes: Dict[str, set] = {}
        for src in (a.get(kind, {}).get("votes", {}), b.get(kind, {}).get("votes", {})):
            for value, ws in src.items():
                votes.setdefault(value, set()).update(ws)
        out[kind] = {"votes": {v: sorted(w)[:MAX_WITNESSES] for v, w in sorted(votes.items())}}
    shares = [max(len(w) for w in e["votes"].values()) / max(1, sum(len(w) for w in e["votes"].values()))
              for e in out.values() if e["votes"]]
    return json.dumps({"canonical_value": json.dumps(out, sort_keys=True, separators=(",", ":")),
                       "confidence": round(min(shares), 3) if shares else 0.0}).encode("utf-8")


# ---- g_counter (affordance predicate lexicon) -------------------------------------

def _load(payload) -> Optional[dict]:
    if payload is None:
        return None
    if isinstance(payload, dict):
        return payload
    try:
        return json.loads(payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload)
    except Exception:
        return None


def _counters(d) -> bool:
    return isinstance(d, dict) and ("_g" in d or "_go" in d)


def _totals(doc: dict) -> dict:
    g = doc.get("_g") or {}
    for f in COUNTER_FIELDS:
        if f in g:
            doc[f] = sum(g[f].values())
    go = doc.get("_go") or {}
    if go:
        doc["by_ontology"] = {o: sum(w.values()) for o, w in sorted(go.items())}
    return doc


def _seed_rank(d: dict):
    return (1 if d.get("kind") == "seed" else 0, str(d.get("seed_version", "")))


def _merge_docs(a: Optional[dict], b: Optional[dict]) -> dict:
    if not a:
        return _totals(dict(b or {}))
    if not b:
        return _totals(dict(a))
    hi, lo = (a, b) if _seed_rank(a) >= _seed_rank(b) else (b, a)
    out = {k: v for k, v in lo.items() if k not in ("_g", "_go")}
    out.update({k: v for k, v in hi.items() if k not in ("_g", "_go")})
    for key in ("_g", "_go"):
        m: Dict[str, Dict[str, int]] = {}
        for src in (a.get(key) or {}, b.get(key) or {}):
            for f, ws in src.items():
                dst = m.setdefault(f, {})
                for w, n in ws.items():
                    dst[w] = max(dst.get(w, 0), int(n))
        if m:
            out[key] = {f: dict(sorted(ws.items())) for f, ws in sorted(m.items())}
    return _totals(out)


def g_counter(old: Optional[bytes], new: bytes) -> bytes:
    a, b = _load(old), _load(new)
    if not _counters(b) and not _counters(a):
        return new if isinstance(new, (bytes, bytearray)) else json.dumps(b or {}).encode()
    if a is None or b is None:
        return new
    return json.dumps(_merge_docs(a, b), sort_keys=True, separators=(",", ":")).encode("utf-8")


MERGES: Dict[str, Merge] = {
    "lww": lww,
    "first_writer": first_writer,
    "append_set": append_set,
    "vote_set": vote_set,
    "g_counter": g_counter,
}


# attribute_row: the default attribute implementation's support bounds and learned confidence
# (impls/attribute/default/learning.py ROLE_SUPPORT, KIND_SUPPORT, LEARNED_CONFIDENCE)
ROW_ROLE_SUPPORT = 3
ROW_KIND_SUPPORT = 3
ROW_LEARNED_CONFIDENCE = 0.5


def _row(raw: Optional[bytes]) -> Optional[dict]:
    try:
        d = json.loads(raw) if raw else None
    except (ValueError, TypeError):
        return None
    return d if isinstance(d, dict) else None


def _pick(a, b):
    """The same one of two different values whatever their order."""
    return max((a, b), key=lambda v: json.dumps(v, sort_keys=True))


def attribute_row(old: Optional[bytes], new: bytes, category_for: Callable[[dict], str]) -> bytes:
    if old is None:
        return new
    a, b = _row(old), _row(new)
    if a is None or b is None:
        return new
    out: Dict = {}
    for k in sorted(set(a) | set(b)):                     # fields this rule does not know: kept
        if k in a and k in b and a[k] != b[k]:
            out[k] = _pick(a[k], b[k])
        else:
            out[k] = a[k] if k in a else b[k]
    for f in ("kinds", "ontologies", "classes"):
        if f in a or f in b:
            out[f] = sorted(set(a.get(f, [])) | set(b.get(f, [])))
    support = sorted(set(a.get("person_support", [])) | set(b.get("person_support", [])))[:ROW_ROLE_SUPPORT]
    if support:
        out["person_support"] = support
    seed_role = [d for d in (a, b) if d.get("role_source") == "seed"]
    if seed_role:                                          # a seed's role is never relearned
        r = seed_role[0] if len(seed_role) == 1 else max(seed_role, key=lambda d: json.dumps(d.get("role")))
        out["role"], out["role_source"] = r.get("role"), "seed"
        if "role" not in r:
            del out["role"]
    elif len(support) >= ROW_ROLE_SUPPORT:
        out["role"], out["role_source"] = True, "learned"
    ksupport = sorted(set(a.get("kind_support", [])) | set(b.get("kind_support", [])))[:ROW_KIND_SUPPORT]
    if ksupport:
        out["kind_support"] = ksupport
    true_kind = [d for d in (a, b) if d.get("kind") is True]
    if true_kind:                                          # a kind once learned stays
        src = sorted(d.get("kind_source") for d in true_kind if "kind_source" in d)
        out["kind"] = True
        if src:
            out["kind_source"] = src[-1]
    elif len(ksupport) >= ROW_KIND_SUPPORT:
        out["kind"], out["kind_source"] = True, "learned"
    curated = [d for d in (a, b) if float(d.get("confidence", 0)) >= 1.0]
    if curated:
        c = curated[0] if len(curated) == 1 else _pick(*curated)
        for f in ("category", "confidence"):
            if f in c:
                out[f] = c[f]
    else:
        out["category"] = category_for(out)
        out["confidence"] = ROW_LEARNED_CONFIDENCE
    return json.dumps(out, sort_keys=True).encode("utf-8")


# rule -> the implementation export it needs (see the module docstring)
PARAMETERIZED: Dict[str, Tuple[str, Callable]] = {
    "attribute_row": ("category_for", attribute_row),
}


def bind(name: str, export: Callable) -> Merge:
    """A parameterized rule with its implementation export."""
    _need, rule = PARAMETERIZED[name]
    return lambda old, new: rule(old, new, export)


def needs(name: str) -> Optional[str]:
    """The export a rule needs, or None for a plain rule."""
    hit = PARAMETERIZED.get(name)
    return hit[0] if hit else None


def known(name: str) -> bool:
    return name in MERGES or name in PARAMETERIZED


def get(name: str) -> Merge:
    """A plain rule. A parameterized one is ``bind``-ed with its export instead."""
    if name in PARAMETERIZED:
        raise KeyError(f"merge {name!r} needs the implementation export {PARAMETERIZED[name][0]!r}: bind() it")
    try:
        return MERGES[name]
    except KeyError:
        raise KeyError(f"unknown merge {name!r}; known: {sorted(MERGES)}") from None
