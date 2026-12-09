"""What host stages read from the attribute head besides the head itself (IMPL_META "provides"; the
contract's exports are listed in nam_heads.sdk.exports)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from nam_heads.sdk.host import head_file


def seed() -> List[Tuple[str, bytes]]:
    """The category store's seed: ``acat::<lemma>`` and ``acat::<lemma>::<ontology>``."""
    from .definitions import ATTRIBUTE_CATEGORIES, ONTOLOGY_CATEGORY_OVERRIDES
    out = []
    for category, lemmas in ATTRIBUTE_CATEGORIES.items():
        for lemma in lemmas:
            out.append((f"acat::{lemma}", json.dumps({"category": category, "confidence": 1.0}).encode("utf-8")))
    for ontology_type, overrides in ONTOLOGY_CATEGORY_OVERRIDES.items():
        for lemma, category in overrides.items():
            out.append((f"acat::{lemma}::{ontology_type}",
                        json.dumps({"category": category, "confidence": 1.0}).encode("utf-8")))
    return out


def category_for(row: dict) -> str:
    """A learned row's category, as ``learning.merge`` sets it: the ``attribute_row`` merge's export."""
    from .learning import _category_for
    return _category_for(row)


def axis_encoder():
    """This head's own encoder, from its own package (``encoder/charcnn``)."""
    from nam_core.axis_encoder import package_axis_encoder
    return package_axis_encoder("attribute", head_file(Path(__file__).resolve().parent / "encoder" / "charcnn"))
