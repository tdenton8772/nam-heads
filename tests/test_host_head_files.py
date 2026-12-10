"""nam_heads.sdk.host.head_file: where a head reads its own files (nam docs/design-nam-lite.md section 5)."""
import json
from pathlib import Path

import pytest

from nam_heads.sdk import host
from nam_heads.sdk.package import head_data_files

IMPLS = Path(host.__file__).resolve().parent.parent / "impls"
SEED = IMPLS / "affordance" / "default" / "data" / "sense_seed.json"
ENCODER = IMPLS / "affordance" / "default" / "encoder" / "charcnn"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "_models_root", None)
    return tmp_path / "models"


def _publish(root, impl_id, names=("data/sense_seed.json",)):
    d = root / impl_id
    for n in names:
        (d / n).parent.mkdir(parents=True, exist_ok=True)
        (d / n).write_text("x")
    (d / host.MODEL_JSON).write_text(json.dumps({"files": {}}))
    return d


def test_without_a_models_root_a_head_reads_its_package(root):
    assert host.head_file(SEED) == SEED
    assert host.head_package(SEED) == (IMPLS / "affordance" / "default", "affordance.default@1.0.3")
    assert host.head_package(IMPLS / "nlp" / "rule" / "data")[1] == "nlp.rule@1.0.3"


def test_a_published_implementation_s_files_come_from_the_models_root(root):
    host.set_models_root(root)
    assert host.head_file(SEED) == SEED                                  # not fetched: the package
    d = _publish(root, "affordance.default@1.0.3")
    assert host.head_file(SEED) == d / "data" / "sense_seed.json"
    assert host.head_file(ENCODER) == d / "encoder" / "charcnn"          # a directory too
    assert host.head_file(str(SEED)) == d / "data" / "sense_seed.json"


def test_an_incomplete_directory_and_another_version_are_not_used(root):
    host.set_models_root(root)
    d = _publish(root, "affordance.default@1.0.1")                       # another version
    assert host.head_file(SEED) == SEED
    (root / "affordance.default@1.0.3" / "data").mkdir(parents=True)     # no model.json: not complete
    assert host.head_file(SEED) == SEED
    assert d.exists()


def test_a_path_outside_any_head_package_is_left_alone(root, tmp_path):
    host.set_models_root(root)
    p = tmp_path / "elsewhere" / "words.txt"
    assert host.head_file(p) == p


def test_a_head_s_data_files_are_its_package_less_its_code():
    names = [rel for rel, _p in head_data_files(IMPLS / "affordance" / "default")]
    assert "data/sense_seed.json" in names and "encoder/charcnn/model.onnx" in names
    assert not any(n.endswith(".py") or n.startswith("tests/") or "__pycache__" in n for n in names)
