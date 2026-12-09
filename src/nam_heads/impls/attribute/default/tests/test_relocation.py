"""The attribute head works copied anywhere and imported under another package name, as the plugin
factory loads it (docs/design-head-plugins.md section 5), and declares a static IMPL_META."""

import pytest

from nam_heads.impls._testing.relocation import (
    code_only_head,
    addresses, assert_located_inside, check_impl_meta, head_class, package_name, relocated_head,
)

SLOT = "attribute"
CONFIG = {"category_store_backend": "memory"}
SENTENCES = (
    "The red ball is heavy.",
    "Abraham Lincoln was a tall lawyer from Kentucky.",
    "The ancient city was famous for its beautiful gardens and wealthy merchants.",
)
QUERY = "Which famous lawyer was tall?"


@pytest.fixture(scope="module")
def nlp():
    from nam_heads.impls.nlp.rule import RuleNLPService
    return RuleNLPService()


@pytest.fixture
def relocated(tmp_path, monkeypatch):
    yield from relocated_head(SLOT, tmp_path, monkeypatch)


def _run(cls, nlp):
    head = cls(head_type=SLOT, config=dict(CONFIG))
    out = [addresses(head.encode(t, {"spacy_doc": nlp.parse(t)})) for t in SENTENCES]
    out.append(addresses(head.encode_query(QUERY, {"spacy_doc": nlp.parse(QUERY)})))
    return out


def test_relocated_head_encodes_like_the_in_tree_head(relocated, nlp, tmp_path):
    from nam_heads.impls.attribute.default.head import AttributeEncoder

    cls = head_class(relocated)
    assert cls is not AttributeEncoder and cls.__module__ == f"{package_name(SLOT)}.head"
    got = _run(cls, nlp)
    assert got == _run(AttributeEncoder, nlp)
    assert all(got[:len(SENTENCES)]), "every sentence asserts an attribute"
    # person_nouns.txt / abstract_nouns.txt load from the copy.
    assert_located_inside(package_name(SLOT), tmp_path / "pkgs" / package_name(SLOT), SLOT)


def test_impl_meta_reads_statically():
    meta = check_impl_meta(SLOT, "attribute-values-v1")
    assert meta["resources"] == {"cpu": 1.0, "memory_mb": 1024, "workers": 2}


# ---- the head's files from a models directory (nam docs/design-nam-lite.md section 5) ---------------

@pytest.fixture
def code_only(tmp_path, monkeypatch):
    yield from code_only_head(SLOT, tmp_path, monkeypatch)


def test_code_only_head_with_its_files_in_a_models_dir_encodes_byte_identically(code_only, nlp):
    """The head as a binary carries it: its code, its files served by the host from a models directory.
    Every read goes through host.head_file (the copy holds no data files), and the output is the same."""
    from nam_heads.impls.attribute.default.head import AttributeEncoder

    from nam_heads.sdk import host
    root = host.models_root()
    host.set_models_root(None)
    want = _run(AttributeEncoder, nlp)
    host.set_models_root(root)
    got = _run(head_class(code_only), nlp)
    assert got == want and any(got)


def test_code_only_axis_encoder_reads_its_model_from_the_models_dir(code_only):
    import importlib
    from nam_heads.impls.attribute.default import exports as here
    there = importlib.import_module(code_only.__name__.rsplit(".", 1)[0] + ".exports")
    values = ["run", "build", "red", "Paris", "glimfraz", "acquire"]
    a, b = here.axis_encoder(), there.axis_encoder()
    assert b.encode_values(values) == a.encode_values(values)
    assert [b.nearest_coarse_codes(c) for c in range(8)] == [a.nearest_coarse_codes(c) for c in range(8)]


def test_without_the_models_dir_the_code_only_head_does_not_encode_the_same(code_only, nlp):
    """The counter-check: the copy holds no data files, so with no models root it fails or encodes
    differently -- the identical output above came from the served files."""
    from nam_heads.impls.attribute.default.head import AttributeEncoder
    from nam_heads.sdk import host
    host.set_models_root(None)
    want = _run(AttributeEncoder, nlp)
    try:
        got = _run(head_class(code_only), nlp)
    except Exception:  # noqa: BLE001 -- a file it needs is not there
        return
    assert got != want
