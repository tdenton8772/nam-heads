"""A document field decoded from the wire on first read.

A pipeline stage that only passes a sentence sketch on (NLP1's skeleton past
the ontology stage and the axis heads, NLP2's resolved sketch past the
accumulator and the context head) should not pay to decode it into Python
objects and to encode it again. A ``WireField`` holds the field's wire form --
a protobuf sub-message and the function that decodes it -- until something
reads the field; serialization copies the wire form back untouched
(``wire_of``). Readers see the decoded value exactly as before.

The decoded value replaces the wire form at the first read, so it is decoded
at most once. Setting the field drops any wire form. Works on classes with a
``__dict__`` and on ``__slots__`` classes that declare ``_<name>`` and
``_<name>_wire``.
"""
from __future__ import annotations

from typing import Any, Callable, Optional


class WireField:
    """The descriptor: ``Doc.sketch = WireField("sketch")``."""

    __slots__ = ("value_attr", "wire_attr")

    def __init__(self, name: str):
        self.value_attr = "_" + name
        self.wire_attr = "_" + name + "_wire"

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        wire = getattr(obj, self.wire_attr, None)
        if wire is not None:
            msg, decode = wire
            setattr(obj, self.wire_attr, None)
            setattr(obj, self.value_attr, decode(msg, obj))
        return getattr(obj, self.value_attr, None)

    def __set__(self, obj, value) -> None:
        setattr(obj, self.wire_attr, None)
        setattr(obj, self.value_attr, value)


def _field(obj, name: str) -> WireField:
    f = getattr(type(obj), name, None)
    if not isinstance(f, WireField):
        raise TypeError(f"{type(obj).__name__}.{name} is not a WireField")
    return f


def set_wire(obj, name: str, msg: Any, decode: Callable[[Any, Any], Any]) -> None:
    """Put field ``name`` of ``obj`` in its wire form: ``decode(msg, obj)``
    runs at the first read. ``msg`` must stay unchanged until then."""
    f = _field(obj, name)
    setattr(obj, f.value_attr, None)
    setattr(obj, f.wire_attr, (msg, decode))


def wire_of(obj, name: str) -> Optional[Any]:
    """The undecoded wire message of field ``name``, or None when the field
    was set directly or has been read (decoded) since."""
    f = getattr(type(obj), name, None)
    if not isinstance(f, WireField):
        return None
    wire = getattr(obj, f.wire_attr, None)
    return wire[0] if wire is not None else None
