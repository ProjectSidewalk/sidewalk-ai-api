"""The models folder: pinned files are checked, and fetch_models.py fills the folder from a store or HuggingFace."""
import hashlib
import importlib
import io
import os
import re
import shutil
import subprocess
import sys
import types

import pytest

import fetch_models
import main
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


def test_a_manifest_line_that_cannot_be_read_is_refused(tmp_path):
    """Even in a manifest that is the pinned one: a file it fails to name would go unchecked."""
    (tmp_path / "a.pth").write_bytes(b"a")
    model_store.write_manifest(tmp_path)
    data = (tmp_path / "SHA256SUMS").read_bytes() + b"nonsense\n"
    (tmp_path / "SHA256SUMS").write_bytes(data)
    with pytest.raises(RuntimeError, match="a line that is not"):
        model_store.verify_folder(tmp_path, hashlib.sha256(data).hexdigest())


def test_the_default_folder_is_the_one_the_image_and_git_know(monkeypatch):
    """The Dockerfile copies models/ and .gitignore keeps it out of git."""
    monkeypatch.delenv("SIDEWALK_MODELS_DIR")
    assert str(model_store.models_dir()) == "models"
    assert "COPY models ./models\n" in open("Dockerfile").read() and "/models/\n" in open(".gitignore").read()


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
    # nor is it asked for what a store lacks
    shutil.rmtree(store / "Depth")
    monkeypatch.setenv("SIDEWALK_MODEL_STORE", str(store))
    assert fetch_models.main() == 1
    assert "depth model: the store has no" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--check"], ["--from-huggingface"]])
def test_a_damaged_model_already_there_is_refused(store, monkeypatch, capsys, argv):
    """docker_build.sh and the image build see it, not only startup."""
    fetch_models.fetch(str(store))
    (validator_folder() / "fold0" / "model.safetensors").write_bytes(b"w1")
    monkeypatch.setattr(sys, "argv", ["fetch_models.py", *argv])
    assert fetch_models.main() == 1
    assert "validator nosidewalk: " in capsys.readouterr().err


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


def test_a_validators_files():
    """What the API loads, and the map that must match accuracy_mappings/."""
    for entry in model_map.MODEL_MAP["validator_models"].values():
        assert model_map.model_files(entry) == ["config.json", "preprocessor_config.json", "model.safetensors",
                                                "confidence_precision_map.json"]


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


def test_the_api_does_not_start_on_a_damaged_model(store, monkeypatch):
    """/health answers once create_app() returns, so a changed file must stop create_app() itself."""
    monkeypatch.setenv("SIDEWALK_ALLOW_CPU", "1")
    monkeypatch.setattr(main, "check_accuracy_maps", lambda: pytest.fail("went on with a damaged model"))
    fetch_models.fetch(str(store))
    (validator_folder() / "fold0" / "model.safetensors").write_bytes(b"w1")
    with pytest.raises(RuntimeError, match="^validator nosidewalk: .*model.safetensors has sha256"):
        main.create_app()


class Net:
    """Stands in for a network: takes any weights."""
    def load_state_dict(self, state):
        self.state = state

    def to(self, device):
        return self

    def eval(self):
        return self


def test_tagger_and_depth_load_their_pinned_files(monkeypatch, fake_hub):
    """Each asks torch.load for the file in its own pinned folder, and HuggingFace for nothing."""
    loaded = []
    stand_ins = {"torchvision": types.SimpleNamespace(transforms=types.SimpleNamespace(
                     **{name: lambda *a: None for name in ("Compose", "ToTensor", "Normalize")})),
                 "dinov2.models.vision_transformer": types.SimpleNamespace(vit_base=None),
                 "depth_anything_v2": types.ModuleType("depth_anything_v2"),
                 "depth_anything_v2.dpt": types.SimpleNamespace(DepthAnythingV2=lambda **config: Net())}
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))                  # depthanything.py adds the submodule's folder
    for name in ("tagger", "depthanything"):
        monkeypatch.delitem(sys.modules, f"sidewalk_ai_api.{name}", raising=False)
    tagger = importlib.import_module("sidewalk_ai_api.tagger")
    depth = importlib.import_module("sidewalk_ai_api.depthanything")
    monkeypatch.setattr(tagger, "DinoVisionTransformerClassifier", lambda *a: Net())
    monkeypatch.setattr(main.torch, "load", lambda path, map_location: loaded.append(path) or {"weights": 1})
    try:
        for label_type in main.TAGGER_LABEL_TYPES:
            tagger.ImageTagger(label_type)
        depth.DepthAnythingPredictor()
    finally:                                                         # built on stand-ins, so no other test may get them
        for name in ("tagger", "depthanything"):
            sys.modules.pop(f"sidewalk_ai_api.{name}", None)

    entries = [model_map.MODEL_MAP["tagger_models"][t] for t in main.TAGGER_LABEL_TYPES] + [model_map.MODEL_MAP["depth_model"]]
    assert loaded == [model_store.models_dir() / e["repo"] / e["revision"] / f"{e['model_id']}.pth" for e in entries]
    assert fake_hub.calls == []


@pytest.mark.parametrize("fetched", [True, False])
def test_docker_build_needs_the_models_first(tmp_path, fetched):
    """Without its models an image can't start, so docker_build.sh stops before building one, and says it failed:
    `./docker_build.sh && ./docker_start.sh` then leaves production alone."""
    log = tmp_path / "log"
    for name, body in {"python3": f"exit {0 if fetched else 1}", "docker": "exit 0", "git": "echo abc1234"}.items():
        (tmp_path / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "{log}"\n{body}\n')
        (tmp_path / name).chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    r = subprocess.run(["bash", "docker_build.sh"], env=env, capture_output=True, text=True)
    calls = [c for c in log.read_text().splitlines() if not c.startswith("git ")]
    assert calls[0] == "python3 fetch_models.py"
    assert [c.split()[1] for c in calls[1:]] == (["build"] if fetched else [])
    assert (r.returncode == 0) == fetched


def test_the_image_has_every_file_the_api_reads():
    """The Dockerfile lists what it copies, so a new file is easy to forget: it would be missing only in the image."""
    text = open("Dockerfile").read()
    copies = [line.split()[1:] for line in text.splitlines() if line.startswith("COPY ")]
    copied = {source.removeprefix("./").rstrip("/") for *sources, _ in copies for source in sources}
    assert "." not in copied                                         # it would add a second copy of models/

    code = ["main.py", "fetch_models.py"] + [f"sidewalk_ai_api/{f}" for f in os.listdir("sidewalk_ai_api") if f.endswith(".py")]
    needed = {"ignition.sh", "Depth-Anything-V2", "dinov2", "models", *code}
    for path in code:                                                # e.g. open('mappings.json'), f"accuracy_mappings/{t}.json"
        needed.update(re.findall(r"""open\(f?["']([\w./-]+)""", open(path).read()))
    assert {"mappings.json", "tag_thresholds.json", "API_VERSION", "accuracy_mappings/"} <= needed
    missing = {n for n in needed if n not in copied and n.split("/")[0] not in copied}
    assert missing == set()
    # the build's own check runs once the models and the code are both there
    assert text.index("fetch_models.py --check") > max(text.index("COPY models"), text.index("COPY sidewalk_ai_api"))
