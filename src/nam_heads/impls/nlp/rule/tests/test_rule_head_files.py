"""The rule parser reads its files through the host (nam_heads.sdk.host.head_file): copied as code only, with
its data served from a models directory, it parses byte-identically (nam docs/design-nam-lite.md section 5)."""
import importlib
import json

import pytest

from nam_heads.impls._testing.relocation import code_only_head

TEXTS = ("Lincoln signed the proclamation and delivered a speech at Gettysburg in Pennsylvania.",
         "The company acquired a startup in Berlin; Maria Schmidt became its chief executive.",
         "Researchers measured the temperature of the ocean and published their results.")


@pytest.fixture
def code_only(tmp_path, monkeypatch):
    yield from code_only_head("nlp", tmp_path, monkeypatch, name="rule")


def _parses(svc):
    return [json.dumps(svc.parse(x).to_dict(), sort_keys=True, default=str) for x in TEXTS]


def test_code_only_parser_with_its_files_in_a_models_dir_parses_byte_identically(code_only):
    from nam_heads.impls.nlp.rule import RuleNLPService
    from nam_heads.sdk import host
    root = host.models_root()
    host.set_models_root(None)
    want = _parses(RuleNLPService())
    host.set_models_root(root)
    pkg = importlib.import_module(code_only.__name__.rsplit(".", 1)[0])
    assert pkg.RuleNLPService is not RuleNLPService
    assert _parses(pkg.RuleNLPService()) == want
    exports = importlib.import_module(pkg.__name__ + ".exports")
    from nam_heads.impls.nlp.rule import exports as here
    for name in [n for n in dir(here) if not n.startswith("_") and callable(getattr(here, n))
                 and getattr(getattr(here, n), "__module__", "") == here.__name__]:
        try:
            a = getattr(here, name)()
        except TypeError:
            continue                                  # takes arguments: not a plain table export
        assert getattr(exports, name)() == a, name


def test_without_the_models_dir_the_code_only_parser_does_not_parse_the_same(code_only):
    """The counter-check: its loaders skip a missing file, so without the served files the copy parses
    differently -- the identical parse above came from them."""
    from nam_heads.impls.nlp.rule import RuleNLPService
    from nam_heads.sdk import host
    host.set_models_root(None)
    pkg = importlib.import_module(code_only.__name__.rsplit(".", 1)[0])
    assert _parses(pkg.RuleNLPService()) != _parses(RuleNLPService())
