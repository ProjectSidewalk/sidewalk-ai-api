"""Fills the models folder with exactly the models MODEL_MAP pins, checking every file. docker_build.sh runs it.

    SIDEWALK_MODEL_STORE=/path/to/store python3 fetch_models.py   # copy from our own storage
    python3 fetch_models.py --from-huggingface                    # download the published models instead
    python3 fetch_models.py --check                               # only check what is there
    python3 fetch_models.py --manifest <folder>                   # a new model: write its SHA256SUMS, print the pin

A store has the same layout as the models folder: <name>/<revision>/ (see sidewalk_ai_api/model_store.py). A model
that is already there is checked, not fetched again. HuggingFace is used only when asked for, never as a fallback, and
a model with no copy there (its revision is a 64-hex manifest hash, not a commit) has to come from a store.

Standard library only (Python 3.9+), so it runs on the server without installing anything.
"""
import argparse
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from sidewalk_ai_api import model_store
from sidewalk_ai_api.model_map import model_files


def copy_from_store(store, entry, what, dest):
    """Copies one model's folder from ``store`` into ``dest``."""
    source = model_store.model_folder(entry, what, store)
    if not source.is_dir():
        raise RuntimeError(f"{what}: the store has no {source}")
    shutil.copytree(source, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*"))


def download_from_huggingface(entry, what, dest):
    """Downloads one model's files at its pinned commit into ``dest`` and writes their manifest."""
    revision = entry["revision"]
    if len(revision) != 40:
        raise RuntimeError(f"{what}: revision {revision} is not a HuggingFace commit, so this model is only in our "
                           "own storage; set SIDEWALK_MODEL_STORE")
    repo = f"{entry.get('hub_org', 'projectsidewalk')}/{model_store.model_name(entry)}"
    for name in model_files(entry):
        path = Path(dest) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
    model_store.write_manifest(dest)


def fetch(store=None, from_huggingface=False):
    """Makes the models folder hold every pinned model. A model is moved into place only once all its files check out."""
    for what, entry in model_store.model_entries():
        folder, pin = model_store.model_folder(entry, what), entry.get("manifest_sha256")
        if not folder.exists():
            if not store and not from_huggingface:
                raise RuntimeError(f"{what}: {folder} is not there yet. Set SIDEWALK_MODEL_STORE to the folder that "
                                   "holds our models, or pass --from-huggingface to download the published ones")
            folder.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".fetch-", dir=folder.parent) as scratch:
                partial = Path(scratch) / "model"
                partial.mkdir()                          # not the scratch folder itself, which only its owner can read
                print(f"fetching {what} ...", flush=True)
                if from_huggingface:
                    download_from_huggingface(entry, what, partial)
                else:
                    copy_from_store(store, entry, what, partial)
                model_store.verify_folder(partial, pin, what)
                partial.rename(folder)
        else:
            model_store.verify_folder(folder, pin, what)
        print(f"ok  {what:25} {folder}", flush=True)


def unpinned_folders():
    """Folders in the models folder that no MODEL_MAP entry names, e.g. a version served before."""
    pinned = {model_store.model_folder(entry, what) for what, entry in model_store.model_entries()}
    return sorted(p for p in model_store.models_dir().glob("*/*") if p.is_dir() and p not in pinned)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--from-huggingface", action="store_true", help="download what is missing from HuggingFace")
    action.add_argument("--check", action="store_true", help="check the models folder without fetching")
    action.add_argument("--manifest", metavar="FOLDER", help="write FOLDER/SHA256SUMS and print its sha256")
    args = parser.parse_args()
    try:
        if args.manifest:
            print(model_store.write_manifest(args.manifest))
            return 0
        if args.check:
            model_store.verify_models()
        else:
            fetch(os.environ.get("SIDEWALK_MODEL_STORE"), args.from_huggingface)
    except (RuntimeError, OSError) as e:                 # OSError covers failed downloads and copies
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    # The image would carry these too, at over 1 GB each.
    for folder in unpinned_folders():
        print(f"WARNING: {folder} is not a pinned model; delete it to keep it out of the image", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
