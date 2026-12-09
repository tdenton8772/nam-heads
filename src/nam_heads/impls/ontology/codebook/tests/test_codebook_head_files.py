"""The ontology codebook head reads its artifacts through the host (nam_heads.sdk.host.head_file): copied as
code only, with its files served from a models directory, it encodes byte-identically (nam
docs/design-nam-lite.md section 5)."""
import pytest

from nam_heads.impls._testing.relocation import addresses, code_only_head, head_class

TEXTS = ("Lincoln signed the proclamation and delivered a speech at Gettysburg.",
         "The company acquired a startup and launched a new product.",
         "Researchers measured the temperature of the ocean.")


@pytest.fixture(scope="module")
def nlp():
    from nam_heads.impls.nlp.rule import RuleNLPService
    return RuleNLPService()


@pytest.fixture
def code_only(tmp_path, monkeypatch):
    yield from code_only_head("ontology", tmp_path, monkeypatch, name="codebook")


def _run(cls, nlp):
    head = cls(head_type="ontology", config={})
    return [addresses(head.encode(t, {"spacy_doc": nlp.parse(t)})) for t in TEXTS]


def test_code_only_codebook_head_with_its_files_in_a_models_dir_encodes_byte_identically(code_only, nlp):
    from nam_heads.impls.ontology.codebook.head import OntologyEncoder
    from nam_heads.sdk import host
    root = host.models_root()
    host.set_models_root(None)
    want = _run(OntologyEncoder, nlp)
    host.set_models_root(root)
    cls = head_class(code_only)
    assert cls is not OntologyEncoder
    got = _run(cls, nlp)
    assert got == want and any(got)


def test_without_the_models_dir_the_code_only_codebook_head_does_not_load(code_only, nlp):
    from nam_heads.sdk import host
    host.set_models_root(None)
    with pytest.raises(Exception):
        _run(head_class(code_only), nlp)
