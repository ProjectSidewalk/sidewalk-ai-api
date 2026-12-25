"""Finds and checks the model files the API serves, in a folder we control. Nothing here contacts HuggingFace.

Every model in MODEL_MAP is one folder, ``<models dir>/<name>/<revision>/``, that holds the files it loads and a
``SHA256SUMS`` listing each of them (the format ``sha256sum -c`` reads). MODEL_MAP pins the SHA-256 of that list as
``manifest_sha256``, so one hash fixes the weights, the configs and, for a validator, the accuracy map fitted for them.
A folder is never edited in place: other files are another revision, in another folder.

The models dir is ``models/`` in the checkout (``/app/models`` in the container), or SIDEWALK_MODELS_DIR.
fetch_models.py fills it. Standard library only, and Python 3.9, because that script also runs on the server itself.
"""
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sidewalk_ai_api.model_map import MODEL_ACCURACY_MAP, MODEL_MAP, check_model_accuracy_map, pinned_revision

MANIFEST = "SHA256SUMS"


def models_dir():
    """The folder the models are served from."""
    return Path(os.environ.get("SIDEWALK_MODELS_DIR") or "models")


def model_entries():
    """Yields ``(what, entry)`` for every model in MODEL_MAP, e.g. ``("validator curbramp", {...})``."""
    yield "depth model", MODEL_MAP["depth_model"]
    for label_type, entry in MODEL_MAP["tagger_models"].items():
        yield f"tagger {label_type}", entry
    for label_type, entry in MODEL_MAP["validator_models"].items():
        yield f"validator {label_type}", entry


def model_name(entry):
    """The model's folder name: its repo's name where that differs from ``model_id`` (the taggers and depth)."""
    return entry.get("repo", entry["model_id"])


def model_folder(entry, what="model", root=None):
    """``<root>/<name>/<revision>``; RuntimeError if the entry is not pinned. It does not check that the folder exists."""
    return Path(root or models_dir()) / model_name(entry) / pinned_revision(entry, what)


def file_sha256(path):
    """SHA-256 hex digest of a file, read in pieces (the weights are over 1 GB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_in(folder):
    """Relative paths of the files under ``folder``, sorted; hidden ones (.DS_Store) and the manifest are left out."""
    paths = (p.relative_to(folder) for p in Path(folder).rglob("*") if not p.is_dir())
    return sorted(p.as_posix() for p in paths if p.as_posix() != MANIFEST and not any(x.startswith(".") for x in p.parts))


def manifest_bytes(hashes):
    """The SHA256SUMS of ``{file: sha256}``, e.g. ``{"a.pth": "ab..."}`` -> ``b"ab...  a.pth\\n"``."""
    return "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()


def write_manifest(folder):
    """Writes ``folder``'s SHA256SUMS from the files in it and returns the SHA-256 to pin as ``manifest_sha256``."""
    names = files_in(folder)
    if not names:
        raise RuntimeError(f"{folder} is missing or has no files")
    data = manifest_bytes({name: file_sha256(Path(folder) / name) for name in names})
    (Path(folder) / MANIFEST).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def refuse_links(what, *paths):
    """RuntimeError naming ``what`` if any of ``paths`` is a link."""
    for path in paths:
        if path.is_symlink():
            raise RuntimeError(f"{what}: {path} is a link; Docker would copy the link, not what it points to. Put the "
                               "files themselves there")


def verify_folder(folder, manifest_sha256, what="model"):
    """RuntimeError naming ``what`` unless ``folder`` holds exactly the files its pinned manifest lists, unchanged."""
    folder = Path(folder)
    refuse_links(what, folder.parent, folder)            # before rglob, which would walk everything a link points to
    refuse_links(what, *folder.rglob("*"))
    if not (folder / MANIFEST).is_file():
        raise RuntimeError(f"{what}: {folder} is missing or has no {MANIFEST}; fill the models folder with "
                           "fetch_models.py (in the container: rebuild the image)")
    data = (folder / MANIFEST).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != manifest_sha256:
        raise RuntimeError(f"{what}: {folder / MANIFEST} has sha256 {got}, not MODEL_MAP's manifest_sha256 {manifest_sha256}")
    listed = {}
    for line in data.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise RuntimeError(f"{what}: {folder / MANIFEST} has a line that is not '<sha256>  <file>': {line!r}")
        listed[match.group(2)] = match.group(1)
    present = files_in(folder)
    if sorted(listed) != present:
        raise RuntimeError(f"{what}: {folder} should hold {sorted(listed)} but holds {present}; delete "
                           "that folder and run fetch_models.py again")
    for name, want in listed.items():
        got = file_sha256(folder / name)
        if got != want:
            raise RuntimeError(f"{what}: {folder / name} has sha256 {got}, but {MANIFEST} says {want}")


def verify_model(folder, entry, what):
    """verify_folder(), and for a validator also that its accuracy map is the one MODEL_MAP binds to it."""
    verify_folder(folder, entry.get("manifest_sha256"), what)
    if "accuracy_map_sha256" in entry:
        check_model_accuracy_map(Path(folder) / MODEL_ACCURACY_MAP, entry, what)


def verify_models(root=None):
    """Checks every model in MODEL_MAP (about 8 GB read); RuntimeError on the first that is missing or changed."""
    refuse_links("models folder", Path(root or models_dir()))
    # Threads: hashing releases the GIL, so this takes as long as the disk needs rather than one core.
    with ThreadPoolExecutor(4) as pool:
        checks = [pool.submit(verify_model, model_folder(entry, what, root), entry, what)
                  for what, entry in model_entries()]
        for check in checks:
            check.result()
