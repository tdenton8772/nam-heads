"""Every text file a head or the SDK opens at runtime names its encoding (UTF-8): with none, Python uses
the locale's, and under an ASCII locale a head fails on its own data (UnicodeDecodeError). Training,
tools and scripts directories are not runtime code and are not checked."""
import ast
from pathlib import Path

import nam_heads

ROOT = Path(nam_heads.__file__).resolve().parent
NOT_RUNTIME = {"tests", "__pycache__", "training", "tools", "scripts"}
BINARY_OPENERS = {"os", "lmdb", "gzip", "tarfile", "zipfile", "webbrowser", "Image", "np", "io"}


def _mode(call: ast.Call, pos: int):
    for k in call.keywords:
        if k.arg == "mode":
            return k.value.value if isinstance(k.value, ast.Constant) else None
    if len(call.args) > pos and isinstance(call.args[pos], ast.Constant):
        return call.args[pos].value
    return "r"


def unspecified(src: str):
    """Line numbers of text opens (open, Path.open, read_text, write_text) with no encoding."""
    for n in ast.walk(ast.parse(src)):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name not in ("open", "read_text", "write_text"):
            continue
        if any(k.arg in ("encoding", None) for k in n.keywords):     # named, or passed through **kwargs
            continue
        if name == "open":
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in BINARY_OPENERS:
                continue
            mode = _mode(n, 1 if isinstance(f, ast.Name) else 0)
            if mode is None or "b" in mode:
                continue
        yield n.lineno


def test_the_checker_finds_an_open_with_no_encoding():
    assert list(unspecified("open(p)\nopen(p, 'w')\nP.read_text()\nq.open()\n")) == [1, 2, 3, 4]
    assert list(unspecified("open(p, 'rb')\nopen(p, encoding='utf-8')\nP.write_text(s, encoding='utf-8')\n"
                            "os.open(p, 0)\nq.open('rb')\n")) == []


def test_every_runtime_text_open_names_its_encoding():
    bad = []
    for p in sorted(ROOT.rglob("*.py")):
        if NOT_RUNTIME & set(p.relative_to(ROOT).parts):
            continue
        bad += [f"{p.relative_to(ROOT)}:{line}" for line in unspecified(p.read_text(encoding="utf-8"))]
    assert bad == [], "open with encoding=\"utf-8\": " + ", ".join(bad)
