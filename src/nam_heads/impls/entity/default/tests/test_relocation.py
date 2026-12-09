"""The entity head works copied anywhere and imported under another package name, as the plugin
factory loads it (docs/design-head-plugins.md section 5), and declares a static IMPL_META."""

import pytest

from nam_heads.impls._testing.relocation import (
    code_only_head,
    addresses, assert_located_inside, check_impl_meta, head_class, package_name, relocated_head,
)

SLOT = "entity"
CONFIG = {"db_backend": "memory", "db_fallback": "memory"}
SENTENCES = (
    "Abraham Lincoln was born in Kentucky in 1809.",
    "The Illinois Central Railroad hired Lincoln as a lawyer in Springfield.",
    "Marie Curie won the Nobel Prize in Physics with Pierre Curie in Paris.",
)
QUERY = "Who was Abraham Lincoln?"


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
    from nam_heads.impls.entity.default.head import EntityEncoder

    cls = head_class(relocated)
    assert cls is not EntityEncoder and cls.__module__ == f"{package_name(SLOT)}.head"
    got = _run(cls, nlp)
    assert got == _run(EntityEncoder, nlp)
    assert all(got[:len(SENTENCES)]), "every sentence names an entity"
    # The codebook, concept lexicon and generic nouns load from the copy.
    assert_located_inside(package_name(SLOT), tmp_path / "pkgs" / package_name(SLOT), SLOT)


def test_impl_meta_reads_statically():
    meta = check_impl_meta(SLOT, "entity-ids-v1")
    assert meta["resources"] == {"cpu": 1.0, "memory_mb": 1024, "workers": 2}


# ---- the head's files from a models directory (nam docs/design-nam-lite.md section 5) ---------------

@pytest.fixture
def code_only(tmp_path, monkeypatch):
    yield from code_only_head(SLOT, tmp_path, monkeypatch)


def test_code_only_head_with_its_files_in_a_models_dir_encodes_byte_identically(code_only, nlp):
    """The head as a binary carries it: its code, its files served by the host from a models directory.
    Every read goes through host.head_file (the copy holds no data files), and the output is the same."""
    from nam_heads.impls.entity.default.head import EntityEncoder

    from nam_heads.sdk import host
    root = host.models_root()
    host.set_models_root(None)
    want = _run(EntityEncoder, nlp)
    host.set_models_root(root)
    got = _run(head_class(code_only), nlp)
    assert got == want and any(got)


def test_without_the_models_dir_the_code_only_head_does_not_encode_the_same(code_only, nlp):
    """The counter-check: the copy holds no data files, so with no models root it fails or encodes
    differently -- the identical output above came from the served files."""
    from nam_heads.impls.entity.default.head import EntityEncoder
    from nam_heads.sdk import host
    host.set_models_root(None)
    want = _run(EntityEncoder, nlp)
    try:
        got = _run(head_class(code_only), nlp)
    except Exception:  # noqa: BLE001 -- a file it needs is not there
        return
    assert got != want
