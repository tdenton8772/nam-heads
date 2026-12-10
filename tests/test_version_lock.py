"""A head implementation's version names one code (versions.lock.json). On 2026-12-10 the cluster ran
packs of 1.0.2 built from efb2c98 while this repo's 1.0.2 had other code, and per-version matching could
not tell them apart. Changing a head's code now needs a new version, recorded with `nam-heads lock`."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from nam_heads.sdk import package as P

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / P.LOCK


def test_every_implementation_s_code_is_what_its_version_was_recorded_with():
    assert LOCK.is_file()
    assert P.lock_problems(P.read_lock(LOCK), P.current_versions()) == []


def test_the_versions_on_the_cluster_before_the_bump_stay_recorded():
    lock = P.read_lock(LOCK)
    for pid in ("entity.default@1.0.2", "attribute.default@1.0.2", "context.default@1.0.2",
                "affordance.default@1.0.2", "nlp.rule@1.0.2", "ontology.codebook@1.0.1"):
        assert pid in lock                                   # going back to one with today's code fails


def _impls_copy(tmp_path):
    root = tmp_path / "impls"
    shutil.copytree(REPO / "src" / "nam_heads" / "impls" / "nlp", root / "nlp",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    return root


def test_a_code_change_without_a_version_bump_is_caught(tmp_path):
    root = _impls_copy(tmp_path)
    lock = P.current_versions(root)
    (pid,) = lock
    f = root / "nlp" / "rule" / "head.py"
    f.write_text(f.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    probs = P.lock_problems(lock, P.current_versions(root))
    assert probs and probs[0].startswith(f"{pid}: its code changed but its version did not")
    lock_file = tmp_path / P.LOCK
    P.update_lock(lock_file, lock)
    with pytest.raises(P.PackageError):
        P.update_lock(lock_file, P.current_versions(root))  # a recorded version is never rewritten
    assert P.read_lock(lock_file) == lock


def test_a_bumped_version_is_new_until_locked(tmp_path):
    root = _impls_copy(tmp_path)
    lock_file = tmp_path / P.LOCK
    P.update_lock(lock_file, P.current_versions(root))
    f = root / "nlp" / "rule" / "head.py"
    text = f.read_text(encoding="utf-8")
    old = P.read_module_literal(f, ("IMPL_META",))["IMPL_META"]["version"]
    f.write_text(text.replace(f'"version": "{old}"', '"version": "9.9.9"', 1) + "\n# changed\n", encoding="utf-8")
    cur = P.current_versions(root)
    assert P.lock_problems(P.read_lock(lock_file), cur) == ["nlp.rule@9.9.9: not in versions.lock.json; "
                                                            "add it with `nam-heads lock`"]
    assert P.update_lock(lock_file, cur) == ["nlp.rule@9.9.9"]
    assert P.lock_problems(P.read_lock(lock_file), cur) == []


def test_the_digest_is_what_pack_puts_under_pkg(tmp_path):
    root = _impls_copy(tmp_path)
    d = root / "nlp" / "rule"
    files = P.read_manifest(P.pack(d, tmp_path / "out"))["files"]
    pkg = {n[len("pkg/"):]: h for n, h in files.items() if n.startswith("pkg/")}
    import hashlib
    import json
    assert P.content_digest(d) == hashlib.sha256(json.dumps(pkg, sort_keys=True).encode()).hexdigest()
