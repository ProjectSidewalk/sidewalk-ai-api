"""The models folder: pinned files are checked, and fetch_models.py fills the folder from a store or HuggingFace."""
import hashlib
import http.client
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
    validator = add({"model_id": "validator", "accuracy_map_sha256": hashlib.sha256(b"map").hexdigest()},
                    {"confidence_precision_map.json": b"map", "preprocessor_config.json": b"{}", "fold0/config.json": b"{}", "fold0/model.safetensors": b"w0"}, own=True)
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
    (lambda f: (f / "fold0" / "config.json").unlink(), "should hold .*delete that folder"),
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


def test_a_change_far_into_a_file_is_seen(tmp_path):
    """The weights are over 1 GB and are read in 1 MiB pieces; every other test file is a few bytes."""
    data = bytearray(3 * 2**20 + 5)
    (tmp_path / "big.pth").write_bytes(data)
    pin = model_store.write_manifest(tmp_path)
    assert model_store.file_sha256(tmp_path / "big.pth") == hashlib.sha256(data).hexdigest()
    for place in (2**20, 2**21 + 7, len(data) - 1):
        changed = bytearray(data)
        changed[place] = 1
        (tmp_path / "big.pth").write_bytes(changed)
        with pytest.raises(RuntimeError, match="big.pth has sha256"):
            model_store.verify_folder(tmp_path, pin)


@pytest.mark.parametrize("argv, already_there", [([], False), ([], True), (["--check"], True)])
def test_a_map_the_weights_were_not_published_with_is_refused(store, monkeypatch, capsys, argv, already_there):
    """Before an image is built, not only when it starts. Every manifest is right here; the pinned map is another."""
    monkeypatch.setenv("SIDEWALK_MODEL_STORE", str(store))
    if already_there:
        fetch_models.fetch(str(store))
    monkeypatch.setitem(model_store.MODEL_MAP["validator_models"]["nosidewalk"], "accuracy_map_sha256", "0" * 64)
    monkeypatch.setattr(sys, "argv", ["fetch_models.py", *argv])
    assert fetch_models.main() == 1
    assert re.search("validator nosidewalk .*not MODEL_MAP's accuracy_map_sha256", capsys.readouterr().err)


def test_a_read_only_store(store):
    """The natural way to keep a store from being edited; the copy must not be read-only or private in turn."""
    folders = [p for p in store.rglob("*") if p.is_dir()]
    for p in store.rglob("*.*"):
        p.chmod(0o400)
    for p in folders:
        p.chmod(0o500)
    try:
        fetch_models.fetch(str(store))
    finally:
        for p in folders:
            p.chmod(0o755)
    model_store.verify_models()
    plain = model_store.models_dir() / "plain"
    plain.mkdir()                                                    # what this account's folders normally get
    for p in model_store.models_dir().glob("*/*/"):
        assert p.stat().st_mode == plain.stat().st_mode, p
    (plain / "file").write_bytes(b"")
    for p in model_store.models_dir().rglob("*.*"):
        assert p.stat().st_mode == (plain / "file").stat().st_mode, p


@pytest.mark.parametrize("make_link", [
    lambda f: (f / "fold0" / "config.json", f.parent.parent / "elsewhere"),
    lambda f: (f / "fold0", f.parent.parent / "elsewhere"),
    lambda f: (f, f.parent.parent / "elsewhere"),
    lambda f: (f.parent, f.parent.parent / "elsewhere"),
], ids=["file", "subfolder", "revision", "name"])
def test_links_are_refused(store, make_link):
    """Docker copies a link as a link, so the image would hold nothing."""
    fetch_models.fetch(str(store))
    path, elsewhere = make_link(validator_folder())
    path.rename(elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(RuntimeError, match="is a link"):
        model_store.verify_models()


@pytest.mark.parametrize("which", ["name", "models folder"])
def test_a_link_is_refused_before_anything_is_fetched(store, tmp_path, which):
    path = validator_folder().parent if which == "name" else model_store.models_dir()   # the validator is fetched last
    path.parent.mkdir(exist_ok=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    path.symlink_to(elsewhere)
    with pytest.raises(RuntimeError, match="is a link"):
        fetch_models.fetch(str(store))
    assert list(elsewhere.iterdir()) == [] and list(model_store.models_dir().iterdir()) in ([], [path])
    if which == "models folder":
        with pytest.raises(RuntimeError, match="is a link"):
            model_store.verify_models()


def test_a_broken_link_is_not_an_absent_model(store):
    folder = validator_folder()
    folder.parent.mkdir(parents=True)
    folder.symlink_to("nowhere")
    with pytest.raises(RuntimeError, match="is a link"):
        fetch_models.fetch(str(store))


def test_two_sources_are_refused(store, monkeypatch, capsys):
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("used the network"))
    monkeypatch.setenv("SIDEWALK_MODEL_STORE", str(store))
    monkeypatch.setattr(sys, "argv", ["fetch_models.py", "--from-huggingface"])
    assert fetch_models.main() == 1
    assert "unset one of them" in capsys.readouterr().err
    assert not model_store.models_dir().exists()


@pytest.mark.parametrize("key, value, message", [
    ("revision", model_map.PLACEHOLDER_REVISION, "revision is not pinned"), ("manifest_sha256", "", "no manifest_sha256"),
    ("manifest_sha256", None, "no manifest_sha256")])
def test_every_pin_is_checked_before_anything_is_fetched(store, monkeypatch, key, value, message):
    entry = model_store.MODEL_MAP["validator_models"]["nosidewalk"]  # the last one fetched
    monkeypatch.setitem(entry, "revision", "a" * 40)
    monkeypatch.setitem(entry, key, value)
    with pytest.raises(RuntimeError, match=message):
        fetch_models.fetch(str(store))
    assert not model_store.models_dir().exists()


def test_a_dropped_download_is_one_line(store, monkeypatch, capsys):
    def urlopen(url, timeout):
        raise http.client.IncompleteRead(b"")
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sys, "argv", ["fetch_models.py", "--from-huggingface"])
    assert fetch_models.main() == 1
    assert capsys.readouterr().err.startswith("ERROR: ")


def test_an_empty_folder_gets_no_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="no files"):
        model_store.write_manifest(tmp_path)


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
    served = model_store.models_dir()
    assert fetch_models.unpinned_paths() == []
    old = served / "tagger" / ("b" * 40)
    old.mkdir()
    (served / "old").mkdir()
    for name in ("notes.txt", ".hidden", ".DS_Store", "tagger/stray.pth"):
        (served / name).write_bytes(b"")
    assert fetch_models.unpinned_paths() == sorted([old, served / "old", served / "notes.txt", served / ".hidden",
                                                    served / "tagger" / "stray.pth"])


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
    for name, body in {"python3": f'[ "$1" = -c ] || exit {0 if fetched else 1}', "docker": "exit 0", "git": "echo abc1234"}.items():
        (tmp_path / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "{log}"\n{body}\n')
        (tmp_path / name).chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    r = subprocess.run(["bash", "docker_build.sh"], env=env, capture_output=True, text=True)
    calls = [c for c in log.read_text().splitlines() if not c.startswith(("git ", "python3 -c"))]
    assert calls[0] == "python3 fetch_models.py"
    assert [c.split()[1] for c in calls[1:]] == (["build"] if fetched else [])
    assert (r.returncode == 0) == fetched


@pytest.mark.parametrize("version, ok", [((3, 8, 20), False), ((3, 9, 0), True), ((3, 12, 3), True), (None, False)])
def test_docker_build_checks_python_first(tmp_path, version, ok):
    """None: there is no python3. The script's own check runs, on a sys.version_info of our choosing."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (tmp_path / "API_VERSION").write_text("1\n")
    shutil.copy("docker_build.sh", tmp_path)
    fakes = {"docker": 'echo "docker $*"', "git": "echo abc1234", "cat": "echo 1", "date": "echo now"}
    if version:
        fakes["python3"] = (f"""[ "$1" = -c ] || {{ echo "python3 $*"; exit 0; }}\n"""
                            f"""exec "{sys.executable}" -c "import sys; sys.version_info = {version}; exec(sys.argv[1])" "$2" """)
    for name, body in fakes.items():
        (folder / name).write_text(f"#!/bin/bash\n{body}\n")
        (folder / name).chmod(0o755)
    r = subprocess.run(["/bin/bash", "docker_build.sh"], cwd=tmp_path, env={"PATH": str(folder)}, capture_output=True, text=True)
    assert (r.returncode == 0) == ok
    assert ("docker build" in r.stdout) == ok and ("python3 fetch_models.py" in r.stdout) == ok
    assert ok or "needs python3 3.9 or newer" in r.stderr


def test_docker_build_checks_the_folder_the_image_gets(tmp_path):
    """./models itself, whatever SIDEWALK_MODELS_DIR says, and not a link, which Docker would copy as a link."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (tmp_path / "API_VERSION").write_text("1\n")
    shutil.copy("docker_build.sh", tmp_path)
    fakes = {"docker": "", "git": "echo abc1234", "python3": 'echo "python3 $1 ${SIDEWALK_MODELS_DIR-unset}"'}
    for name, body in fakes.items():
        (folder / name).write_text(f"#!/bin/bash\n{body}\n")
        (folder / name).chmod(0o755)

    def build():
        return subprocess.run(["bash", "docker_build.sh"], cwd=tmp_path, capture_output=True, text=True,
                              env={"PATH": f"{folder}:/usr/bin:/bin", "SIDEWALK_MODELS_DIR": "/elsewhere"})
    assert "python3 fetch_models.py unset" in build().stdout
    (tmp_path / "models").symlink_to("elsewhere")
    r = build()
    assert r.returncode == 1 and "models is a link" in r.stderr and "fetch_models.py" not in r.stdout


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


def test_the_build_ends_by_starting_up_offline():
    """The image build does what startup does, once everything is in place and with HuggingFace off, so an image that
    can't start never gets the tag docker_start.sh uses. With no GPU in sight: production may be using it. The load is
    a stage of its own on top of `app`, which CI builds alone, and docker_build.sh must not stop before it."""
    lines = [line for line in open("Dockerfile").read().splitlines() if line and not line.startswith("#")]
    load = 'RUN CUDA_VISIBLE_DEVICES= SIDEWALK_ALLOW_CPU=1 python3 -c "import main; main.load_models()"'
    assert lines[-2:] == ["FROM app", load]
    assert lines[0].startswith("FROM ") and lines[0].endswith(" AS app")
    assert sum(line.startswith("FROM") for line in lines) == 2        # so the setting below is in `app`
    assert "ENV HF_HUB_OFFLINE=1" in lines
    assert "--target" not in open("docker_build.sh").read()


def test_what_stays_out_of_the_build():
    ignored = open(".dockerignore").read().splitlines()
    assert "models/*/.fetch-*" in ignored and "checkpoints/" in ignored
    assert "/checkpoints/" in open(".gitignore").read().splitlines()
    assert "models" not in ignored and "models/" not in ignored
