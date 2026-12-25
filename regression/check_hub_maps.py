"""
Live-hub check, in two parts, both against what HuggingFace serves now at each pinned commit:

- **Every model:** the hashes of its files must give MODEL_MAP's ``manifest_sha256``. HuggingFace lists the SHA-256 of
  the weights, so none are downloaded.
- **Each validator:** its confidence_precision_map.json must have the sha256 that MODEL_MAP, accuracy_mappings/<type>.json
  and tests/hub_accuracy_maps.json all record for it.

The unit tests compare those in-repo records against each other only (their stand-in hub serves them back), so an edit
that changes all of them consistently passes the tests. fetch_models.py, the image build and startup would refuse it, and
this catches it before any of them. A model only we hold (a 64-hex revision) has no hub copy and is skipped. Run it from
the repo root after any change to MODEL_MAP, the maps or the records, and before a deploy (about 15 small files into a
temporary cache, no weights, no token):

    python3 regression/check_hub_maps.py

Needs huggingface_hub (requirements.txt). Exits 0 if everything agrees, 1 naming each model that does not.
"""
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from sidewalk_ai_api.model_map import (MODEL_ACCURACY_MAP, MODEL_MAP, accuracy_map_sha256, model_files,  # noqa: E402
                                       pinned_revision)
from sidewalk_ai_api.model_store import file_sha256, manifest_bytes, model_entries, model_name  # noqa: E402

HUB_RECORD = "tests/hub_accuracy_maps.json"


def hub_manifest_sha256(repo, entry, revision, cache):
    """The manifest_sha256 of a model's files as the hub holds them at ``revision``; a file it lacks changes it too."""
    hashes = {}
    for info in HfApi().get_paths_info(repo, model_files(entry), revision=revision):
        # Weights are stored by their SHA-256; the hub gives none for a small file, so that is downloaded and hashed.
        hashes[info.path] = info.lfs.sha256 if info.lfs else file_sha256(
            hf_hub_download(repo, info.path, revision=revision, cache_dir=cache))
    return hashlib.sha256(manifest_bytes(hashes)).hexdigest()


def main():
    with open(HUB_RECORD) as f:
        record = json.load(f)["maps"]
    failures = [] if MODEL_MAP["validator_models"] else ["MODEL_MAP has no validators, so nothing was checked"]
    # A fresh cache, so the hashes are what the hub serves now rather than an earlier download.
    with tempfile.TemporaryDirectory() as cache:
        for what, entry in model_entries():
            repo, revision = f"{entry.get('hub_org', 'projectsidewalk')}/{model_name(entry)}", pinned_revision(entry, what)
            if len(revision) == 64:
                print(f"skip {what}: not on HuggingFace")
                continue
            try:
                hub = hub_manifest_sha256(repo, entry, revision, cache)
            except Exception as e:
                failures.append(f"{what}: cannot get its file hashes at {revision} ({type(e).__name__}: {e})")
                continue
            if hub != entry.get("manifest_sha256"):
                failures.append(f"{what} @ {revision}: the hub's files give manifest_sha256 {hub}, MODEL_MAP has "
                                f"{entry.get('manifest_sha256')}")
            else:
                print(f"ok  {what:25} {revision[:8]}  files {hub[:12]}")
        for label_type, entry in MODEL_MAP["validator_models"].items():
            repo, revision = f"projectsidewalk/{entry['model_id']}", pinned_revision(entry, f"validator {label_type}")
            if len(revision) == 64:
                continue
            try:
                hub = accuracy_map_sha256(hf_hub_download(repo, MODEL_ACCURACY_MAP, revision=revision, cache_dir=cache))
            except Exception as e:
                failures.append(f"{label_type}: cannot get {MODEL_ACCURACY_MAP} at {revision} ({type(e).__name__}: {e})")
                continue
            local = accuracy_map_sha256(f"accuracy_mappings/{label_type}.json")
            recorded = record.get(repo, {}).get(revision)
            if not hub == entry["accuracy_map_sha256"] == local == recorded:
                failures.append(f"{label_type} @ {revision}: hub {hub}, MODEL_MAP {entry['accuracy_map_sha256']}, "
                                f"accuracy_mappings {local}, {HUB_RECORD} {recorded}")
            else:
                print(f"ok  {label_type:15} {revision[:8]}  map {hub[:12]}")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
