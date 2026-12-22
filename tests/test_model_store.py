"""The models folder: pinned files are checked, and fetch_models.py fills the folder from a store or HuggingFace."""
import hashlib
import io
import shutil
import sys

import pytest

import fetch_models
from sidewalk_ai_api import model_map, model_store


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A store with a small stand-in for each kind of model, MODEL_MAP pinned to it, and an empty models folder.
    The validator is one only we hold: its revision is its manifest's hash."""
    root = tmp_path / "store"

    def add(entry, files, own=False):
        folder = root / "new"
        for name, data in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
        entry["manifest_sha256"] = model_store.write_manifest(folder)
        entry["revision"] = entry["manifest_sha256"] if own else "a" * 40
        folder.rename((root / model_store.model_name(entry)).mkdir() or root / model_store.model_name(entry) / entry["revision"])
        return entry

    depth = add({"model_id": "depth", "hub_org": "someone", "repo": "Depth"}, {"depth.pth": b"depth"})
    tagger = add({"model_id": "tags", "repo": "tagger"}, {"tags.pth": b"tagger"})
    validator = add({"model_id": "validator", "accuracy_map_sha256": "0" * 64},
                    {"preprocessor_config.json": b"{}", "fold0/config.json": b"{}", "fold0/model.safetensors": b"w0"}, own=True)
    monkeypatch.setattr(model_store, "MODEL_MAP", {"depth_model": depth, "tagger_models": {"curbramp": tagger},
                                                   "validator_models": {"nosidewalk": validator}})
    monkeypatch.setenv("SIDEWALK_MODELS_DIR", str(tmp_path / "served"))
    return root


def validator_folder():
    return model_store.model_folder(model_store.MODEL_MAP["validator_models"]["nosidewalk"])


def test_fetch_from_a_store_then_verify(store, monkeypatch, capsys):
    """docker_build.sh's form: every model is copied and checked, a second run only checks, and no network is used."""
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("used the network"))
    monkeypatch.setenv("SIDEWALK_MODEL_STORE", str(store))
    monkeypatch.setattr(sys, "argv", ["fetch_models.py"])
    assert fetch_models.main() == 0
    assert capsys.readouterr().out.count("fetching") == 3
    model_store.verify_models()
    assert (validator_folder() / "fold0" / "model.safetensors").read_bytes() == b"w0"
    assert fetch_models.main() == 0
    assert "fetching" not in capsys.readouterr().out


@pytest.mark.parametrize("damage, message", [
    (lambda f: (f / "fold0" / "model.safetensors").write_bytes(b"w1"), "model.safetensors has sha256"),
    (lambda f: (f / "fold0" / "config.json").write_bytes(b"{ }"), "config.json has sha256"),
    (lambda f: (f / "fold0" / "config.json").unlink(), "should hold"),
    (lambda f: (f / "fold0" / "extra.bin").write_bytes(b""), "should hold"),
    (lambda f: (f / "SHA256SUMS").unlink(), "missing or has no SHA256SUMS"),
    (lambda f: shutil.rmtree(f), "missing or has no SHA256SUMS"),
    # changed weights with a manifest rewritten to match: the pin in MODEL_MAP still refuses it
    (lambda f: ((f / "fold0" / "model.safetensors").write_bytes(b"w1"), model_store.write_manifest(f)), "not MODEL_MAP's manifest_sha256"),
])
def test_a_changed_or_missing_file_is_refused_by_name(store, damage, message):
    fetch_models.fetch(str(store))
    damage(validator_folder())
    with pytest.raises(RuntimeError, match=f"^validator nosidewalk: .*{message}"):
        model_store.verify_models()


def test_hidden_files_are_ignored(store):
    """macOS drops .DS_Store files into folders it shows."""
    fetch_models.fetch(str(store))
    (validator_folder() / ".DS_Store").write_bytes(b"x")
    model_store.verify_models()


def test_nothing_is_fetched_without_a_source(store, monkeypatch, capsys):
    """HuggingFace is never a silent fallback."""
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("used the network"))
    monkeypatch.setattr(sys, "argv", ["fetch_models.py"])
    assert fetch_models.main() == 1
    assert "SIDEWALK_MODEL_STORE" in capsys.readouterr().err


def test_a_damaged_store_leaves_nothing_behind(store):
    """A copy that fails its check is never moved into place, so a later run cannot mistake it for the model."""
    bad = store / "Depth" / ("a" * 40) / "depth.pth"
    bad.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="depth model: .*depth.pth has sha256"):
        fetch_models.fetch(str(store))
    assert [p.name for p in model_store.models_dir().rglob("*")] == ["Depth"]


def test_fetch_from_huggingface(store, monkeypatch):
    """The published models come from their pinned commit; one with no copy there is refused, not skipped."""
    urls = []

    def urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO({"depth.pth": b"depth", "tags.pth": b"tagger"}[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="validator nosidewalk: .*only in our own storage"):
        fetch_models.fetch(from_huggingface=True)
    assert urls == [f"https://huggingface.co/someone/Depth/resolve/{'a' * 40}/depth.pth",
                    f"https://huggingface.co/projectsidewalk/tagger/resolve/{'a' * 40}/tags.pth"]


def test_old_versions_are_reported(store):
    fetch_models.fetch(str(store))
    old = model_store.models_dir() / "tagger" / ("b" * 40)
    old.mkdir()
    assert fetch_models.unpinned_folders() == [old]


def test_a_manifest_hash_revision_must_be_the_pinned_manifest():
    good = {"model_id": "m", "revision": "c" * 64, "manifest_sha256": "c" * 64}
    assert model_map.pinned_revision(good) == "c" * 64
    with pytest.raises(RuntimeError, match="the two must be the same"):
        model_map.pinned_revision(dict(good, manifest_sha256="d" * 64))


def test_manifest_is_what_sha256sum_writes(tmp_path):
    (tmp_path / "b.txt").write_bytes(b"b")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_bytes(b"x")
    pin = model_store.write_manifest(tmp_path)
    text = (tmp_path / "SHA256SUMS").read_text()
    assert text == (f"{hashlib.sha256(b'x').hexdigest()}  a/x.txt\n{hashlib.sha256(b'b').hexdigest()}  b.txt\n")
    assert pin == hashlib.sha256(text.encode()).hexdigest()
