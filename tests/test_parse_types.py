"""The parse and sketch data types live in the SDK and import with no host:
a head (and any host) gets them from nam_heads.sdk, never from NAM."""
from __future__ import annotations

import subprocess
import sys

from nam_heads.sdk import parse, sketch_model, wire_field


def test_sdk_type_modules_import_nothing_from_a_host():
    code = ("import sys; import nam_heads.sdk.parse, nam_heads.sdk.sketch_model, "
            "nam_heads.sdk.wire_field; "
            "bad = [m for m in sys.modules if m == 'src' or m.startswith('src.')]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_parsed_document_is_built_from_tokens():
    toks = [parse.Token("Frank", "Frank", "PROPN", "nsubj", "", "O", head_idx=1, idx=0, tag="NNP"),
            parse.Token("founded", "found", "VERB", "ROOT", "", "O", head_idx=1, idx=6, tag="VBD")]
    doc = parse.ParsedDocument(text="Frank founded", tokens=toks, entities=[],
                               sentences=[parse.Sentence(0, 2, "Frank founded")])
    assert [t.text for t in doc] == ["Frank", "founded"]
    assert doc[0].head.text == "founded"
    assert [s.text for s in doc.sents] == ["Frank founded"]


def test_sketch_contracts_are_the_stage_names():
    assert sketch_model.SKELETON_CONTRACT == "sketch-skeleton-v1"
    assert sketch_model.RESOLVED_CONTRACT == "sketch-resolved-v1"


def test_wire_field_decodes_once_on_first_read():
    calls = []

    class Doc:
        sketch = wire_field.WireField("sketch")

    d = Doc()
    wire_field.set_wire(d, "sketch", "msg", lambda m, obj: calls.append(m) or m.upper())
    assert wire_field.wire_of(d, "sketch") == "msg"
    assert d.sketch == "MSG" and d.sketch == "MSG"
    assert calls == ["msg"] and wire_field.wire_of(d, "sketch") is None
