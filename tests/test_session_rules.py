"""The session store rules the default heads declare (IMPL_META "stores"), which session push applies
(design-nam-lite 12.7 item 3) and the SDK documents (nam_heads.sdk.merge):

- attribute ``acat::`` is ``attribute_row``: learning.merge lifted to two rows, byte for byte, with
  the category from the implementation's ``category_for`` export; commutative and idempotent;
- context ``ctx::`` is ``vote_set``, byte for byte the merge its concurrent writers use today;
- entity ``ent::`` is lww and ``surf::`` first_writer, as its store writes them.
"""
from __future__ import annotations

import json
import random

import pytest

from nam_heads.sdk import merge as M
from nam_heads.sdk.impl_meta import installed, read_impl_meta
from nam_heads.sdk.store import MemoryStore, parse_specs
from nam_heads.impls.attribute.default import learning as L
from nam_heads.impls.attribute.default import exports as AX
from nam_heads.impls.attribute.default.definitions import ONTOLOGY_CATEGORY_OVERRIDES, ONTOLOGY_RELEVANCE
from nam_heads.impls.attribute.default.learning import LEARNED_CONFIDENCE
from nam_heads.impls.attribute.default.predication import abstract_nouns, person_nouns
from nam_heads.impls.attribute.default.storage.seeding import merge_seed
from nam_heads.impls.context.default.storage import merge as CM

ROW = M.bind("attribute_row", AX.category_for)


def dumps(row) -> bytes:
    return json.dumps(row, sort_keys=True).encode("utf-8")       # as the store writes a row (put_doc)


def _labels():
    labels = sorted(set(ONTOLOGY_RELEVANCE) | set(ONTOLOGY_CATEGORY_OVERRIDES))
    return labels + ["cco:NoSuchLabel", "bfo:Unbound", "zzz:last"]


def observation(rng, labels):
    o = L.Observation()
    o.kinds = set(rng.sample(["norp", "noun", "adj", "noun_mod"], rng.randint(0, 3)))
    o.ontologies = set(rng.sample(labels, rng.randint(0, 3)))
    o.classes = {f"cco:C{rng.randint(0, 9)}" for _ in range(rng.randint(0, 2))}
    o.support = {L.fingerprint(f"r{rng.randint(0, 9)}") for _ in range(rng.randint(0, 3))}
    o.kind_support = {L.fingerprint(f"k{rng.randint(0, 9)}") for _ in range(rng.randint(0, 3))}
    return o


def seed_rows():
    """The rows the attribute seed writes: curated categories, ontology overrides, role nouns
    (role_source seed) and abstract nouns (kind False from the seed), merged as the seeding does."""
    rows = {}
    for key, raw in AX.seed():
        rows[key] = json.loads(raw)
    for noun in sorted(person_nouns())[:300]:
        k = f"acat::{noun}"
        rows[k] = merge_seed(rows.get(k), "role", 1.0, {"role": True, "role_source": "seed"})
    for noun in sorted(abstract_nouns())[:300]:
        k = f"acat::{noun}"
        rows[k] = merge_seed(rows.get(k), "uncategorized", LEARNED_CONFIDENCE, {"kind": False, "kind_source": "seed"})
    return rows


def corpus(n=3000, seed=7):
    """Seed rows, and learned rows grown from them and from nothing by observations, as the head grows
    its store (learning.merge)."""
    rng, labels = random.Random(seed), _labels()
    base = list(seed_rows().values())
    rows = list(base)
    for _ in range(n):
        row = rng.choice(base + [None]) if rng.random() < 0.5 else (rng.choice(rows) if rows else None)
        for _ in range(rng.randint(1, 4)):
            row = L.merge(row, observation(rng, labels))
        rows.append(row)
    return rows, rng, labels


def test_attribute_row_is_learning_merge_byte_for_byte():
    rows, rng, labels = corpus()
    checked = 0
    for row in rows:
        o = observation(rng, labels)
        want = dumps(L.merge(row, o))
        assert ROW(dumps(row), dumps(L.merge(None, o))) == want, row
        checked += 1
    assert checked > 3000


def test_attribute_row_is_commutative_and_idempotent():
    rows, rng, _labels_ = corpus(seed=11)
    for _ in range(4000):
        a, b = dumps(rng.choice(rows)), dumps(rng.choice(rows))
        assert ROW(a, b) == ROW(b, a)
        ab = ROW(a, b)
        assert ROW(ab, ab) == ab                                   # a merged row is a fixpoint
        assert ROW(ab, a) == ab and ROW(ab, b) == ab               # merging a part in again changes nothing


def test_the_first_categorized_label_may_come_from_either_side():
    cats = [lab for lab in _labels() if AX.category_for({"ontologies": [lab]}) not in ("uncategorized",)]
    uncat = [lab for lab in _labels() if AX.category_for({"ontologies": [lab]}) == "uncategorized"]
    assert cats and uncat
    lo, hi = sorted(cats)[0], sorted(cats)[-1]
    first = sorted(uncat)[0]
    a = L.merge(None, _obs(ontologies={first, hi}))
    b = L.merge(None, _obs(ontologies={lo}))
    got = json.loads(ROW(dumps(a), dumps(b)))
    assert got == json.loads(ROW(dumps(b), dumps(a)))
    assert got["category"] == AX.category_for({"ontologies": sorted({first, hi, lo})})
    assert got["ontologies"] == sorted({first, hi, lo})


def _obs(**kw):
    o = L.Observation()
    for k, v in kw.items():
        setattr(o, k, set(v))
    return o


def test_the_seed_flags_stay():
    role = merge_seed(None, "role", 1.0, {"role": True, "role_source": "seed"})
    abstract = merge_seed(None, "uncategorized", LEARNED_CONFIDENCE, {"kind": False, "kind_source": "seed"})
    learned = L.merge(None, _obs(support={"f1", "f2", "f3"}, kind_support={"k1"}, ontologies={"cco:NoSuchLabel"}))
    assert learned["role"] is True and learned["role_source"] == "learned"
    for x, y in ((role, learned), (learned, role)):
        got = json.loads(ROW(dumps(x), dumps(y)))
        assert got["role_source"] == "seed" and got["category"] == "role" and got["confidence"] == 1.0
    for x, y in ((abstract, learned), (learned, abstract)):
        got = json.loads(ROW(dumps(x), dumps(y)))
        assert got["kind"] is False and got["kind_source"] == "seed"           # one kind witness: stays
    full = L.merge(None, _obs(kind_support={"k1", "k2", "k3"}))
    got = json.loads(ROW(dumps(abstract), dumps(full)))
    assert got["kind"] is True and got["kind_source"] == "learned"              # three: learned, as learning.merge


def test_a_rule_without_its_export_is_never_applied():
    with pytest.raises(KeyError):
        M.get("attribute_row")
    spec = parse_specs([{"name": "categories", "families": [{"prefix": "acat::", "merge": "attribute_row"}]}])[0]
    with pytest.raises(KeyError):
        spec.merge_for("acat::x")
    st = MemoryStore(spec)                                    # unbound: the plain write, as today
    st.put("acat::x", b'{"a": 1}')
    st.put("acat::x", b'{"b": 2}')
    assert st.get("acat::x") == b'{"b": 2}'
    bound = MemoryStore(spec, exports={"category_for": AX.category_for})
    bound.put("acat::x", dumps({"kinds": ["adj"], "confidence": 0.5, "category": "x"}))
    bound.put("acat::x", dumps({"kinds": ["noun"], "confidence": 0.5, "category": "x"}))
    assert json.loads(bound.get("acat::x"))["kinds"] == ["adj", "noun"]


def test_a_non_object_passes_through():
    assert ROW(b"not json", b'{"a": 1}') == b'{"a": 1}'
    assert ROW(b'{"a": 1}', b"[1]") == b"[1]"


def _ctx(votes):
    return json.dumps({"canonical_value": json.dumps(votes, sort_keys=True, separators=(",", ":")),
                       "confidence": 1.0}).encode()


def test_vote_set_is_the_context_store_merge_byte_for_byte():
    rng = random.Random(3)
    vals = ["paris", "london", "1990s", "physics", "ny"]
    samples = [None, b"plain", json.dumps({"canonical_value": "plain", "confidence": 0.4}).encode()]
    for _ in range(300):
        votes = {}
        for kind in rng.sample(["time", "place", "field", "institution"], rng.randint(1, 3)):
            votes[kind] = {"votes": {v: sorted({f"w{rng.randint(0, 20)}" for _ in range(rng.randint(1, 10))})
                                     for v in rng.sample(vals, rng.randint(1, 3))}}
        samples.append(_ctx(votes))
    for _ in range(3000):
        old, new = rng.choice(samples), rng.choice(samples[1:])
        assert M.vote_set(old, new) == CM.merge_payloads(old, new)


def test_the_default_heads_declare_their_session_rules():
    specs = {}
    for impl in installed():
        if impl.name == "default" and impl.slot in ("entity", "attribute", "context"):
            meta, probs = read_impl_meta(impl.head)
            assert not probs, probs
            assert meta["version"] == "1.0.2"                       # no stored byte changes: no bump
            specs[impl.slot] = parse_specs(meta["stores"])[0]
    assert specs["entity"].name == "index" and specs["entity"].rule_for("ent::e1") == "lww"
    assert specs["entity"].rule_for("surf::paris") == "first_writer"
    assert specs["attribute"].name == "categories" and specs["attribute"].rule_for("acat::red") == "attribute_row"
    assert specs["context"].name == "lexicon" and specs["context"].rule_for("ctx::x") == "vote_set"
