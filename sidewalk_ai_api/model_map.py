"""Which model weights the API serves: one pinned folder of files per model (see model_store.py for the layout).

``revision`` names a model's exact files; the API returns it and the website stores it. For a model published on
HuggingFace it is the 40-hex commit. For one that only we hold it is the 64-hex SHA-256 of its SHA256SUMS, the same
value as ``manifest_sha256``. ``manifest_sha256`` is what is checked, for both kinds, when the image is built and at
startup.

The validator entries are for the October 2026 retrain (sidewalk-validator-ai round 3: panorama-grouped split,
tilt-corrected label-centred crops, ViT-B depth sizing, q95 WebP crops), each pinned to its 2026-10-26 HuggingFace
upload (publish_to_hf.py in sidewalk-validator-ai). ``pinned_revision()`` refuses an entry whose ``revision`` is
PLACEHOLDER_REVISION or neither kind of hash: a build with an unpinned model fails at image build
(fetch_models.py) or at startup.

Their accuracy maps ship with the ``incorrect`` verdict held back (capped at HOLD_BACK_CAP, so a Disagree never
reaches the website's 0.92 gate): the deployment prior the maps were fitted under is under review
(sidewalk-validator-ai#56) and the revision has no production outcomes yet.
"""
import hashlib
import os
import re

REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")

# Marker for a model whose files are not final yet; pinned_revision() refuses it. A new validator gets this until then
# (and accuracy_mappings/provenance.json must name the same revision).
PLACEHOLDER_REVISION = "TODO(jon): pin revision after publish"

# Every validator entry also carries ``accuracy_map_sha256``: the SHA-256 of ``accuracy_mappings/<label_type>.json``
# it is calibrated for. A map is only meaningful for the weights it was fitted on, so the two are bound here and
# checked at startup (main.check_accuracy_maps) and by the tests. A new model version or a refitted map changes both.
# The authority for that hash is the validator's own folder, which holds the map it was published with as
# MODEL_ACCURACY_MAP, under the same manifest as the weights. Startup requires the two to match, so a map can only be
# served with the weights whose folder carries it, however consistently the in-repo files are edited.
MODEL_ACCURACY_MAP = "confidence_precision_map.json"


# The value a held-back verdict's map is capped at (sidewalk-validator-ai calibration/_isotonic_map.HOLD_BACK_CAP):
# just under the website's 0.92 gate, so the verdict is served with its accuracy but never becomes a vote.
HOLD_BACK_CAP = 0.9199


def accuracy_map_sha256(path):
    """SHA-256 hex digest of a map file, as recorded in MODEL_MAP's ``accuracy_map_sha256``."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_model_accuracy_map(path, entry, what="validator"):
    """RuntimeError unless the MODEL_ACCURACY_MAP at ``path`` (in the validator's own folder) has the
    entry's ``accuracy_map_sha256``: the map the weights were published with is the one MODEL_MAP binds to them."""
    if not os.path.isfile(path):
        raise RuntimeError(f"{what} ({entry.get('model_id')}): revision {entry.get('revision')} has no {MODEL_ACCURACY_MAP}")
    got = accuracy_map_sha256(path)
    if got != entry.get("accuracy_map_sha256"):
        raise RuntimeError(f"{what} ({entry.get('model_id')}): {MODEL_ACCURACY_MAP} at revision {entry.get('revision')} "
                           f"has sha256 {got}, not MODEL_MAP's accuracy_map_sha256 {entry.get('accuracy_map_sha256')}; "
                           "the pinned weights were published with another map (refit, or pin the right revision)")


def pinned_revision(entry, what="model"):
    """The revision of a MODEL_MAP entry; RuntimeError naming the entry if it is a placeholder or malformed.

    Example: pinned_revision(MODEL_MAP["validator_models"]["curbramp"], "validator curbramp") -> "6791a641..."
    """
    revision = str(entry.get("revision", ""))
    if revision == PLACEHOLDER_REVISION or not REVISION.fullmatch(revision):
        raise RuntimeError(f"{what} ({entry.get('model_id')}): revision is not pinned ({revision!r}); "
                           "set the HuggingFace commit, or the manifest's sha256 for a model only we hold, in "
                           "sidewalk_ai_api/model_map.py")
    if len(revision) == 64 and revision != entry.get("manifest_sha256"):
        raise RuntimeError(f"{what} ({entry.get('model_id')}): revision {revision} is a manifest hash but "
                           f"manifest_sha256 is {entry.get('manifest_sha256')}; the two must be the same")
    return revision


def model_files(entry):
    """The files a model's folder holds, besides its SHA256SUMS.

    >>> model_files(MODEL_MAP["tagger_models"]["crosswalk"])
    ['validated-dino-cls-b-crosswalk-tags-best.pth']
    """
    if "accuracy_map_sha256" in entry:                   # a validator
        return ["config.json", "preprocessor_config.json", "model.safetensors", MODEL_ACCURACY_MAP]
    return [f"{entry['model_id']}.pth"]


MODEL_MAP = {
    "depth_model": {
        "model_id": "depth_anything_v2_metric_vkitti_vitb",
        "hub_org": "depth-anything",
        "repo": "Depth-Anything-V2-Metric-VKITTI-Base",
        "revision": "e96fd0c8cedf1825a55b9c61309f754982948df0",
        "manifest_sha256": "3192b39d2d119c65c2143250a76fcf5f5d30af1f406e91c9282c55eefe34c18a"
    },
    "tagger_models": {
        "crosswalk": {
            "model_id": "validated-dino-cls-b-crosswalk-tags-best",
            "training_date": "12-03-2024",
            "repo": "sidewalk-tagger-ai-crosswalk",
            "revision": "7788eb8d836b28df5417fc77970bc7382a9105cf",
            "manifest_sha256": "23326dc16c78c64c535ad3765d63ed0fce4f75297665469107994bbf98152244"
        },
        "curbramp": {
            "model_id": "validated-dino-cls-b-curbramp-tags-best",
            "training_date": "12-03-2024",
            "repo": "sidewalk-tagger-ai-curbramp",
            "revision": "cbd3a9632fc594a6f62de850757ae199761d0c4a",
            "manifest_sha256": "2522c6f16253cdd184157eff3471d196a938288de80d9a7db4fd02ff4a6b1a09"
        },
        "obstacle": {
            "model_id": "validated-dino-cls-b-obstacle-tags-best",
            "training_date": "12-03-2024",
            "repo": "sidewalk-tagger-ai-obstacle",
            "revision": "27fb9470678725e976fadbdd30ce41ddbbcddf10",
            "manifest_sha256": "05fbd75328378b238dbbc514cb5f68f8b5f8e7e96a494e465ac9b28bf83f001d"
        },
        "surfaceproblem": {
            "model_id": "validated-dino-cls-b-surfaceproblem-tags-best",
            "training_date": "12-03-2024",
            "repo": "sidewalk-tagger-ai-surfaceproblem",
            "revision": "9b8f1053a64577c9041a68b0fe3f58fccb930543",
            "manifest_sha256": "c8ed895fbfb466e93128bb9974ba7c3d4cb26b44d0c5f1a822899364ce524b0b"
        }
    },
    "validator_models": {
        "crosswalk": {
            "model_id": "sidewalk-validator-ai-crosswalk",
            "training_date": "10-21-2026",
            "revision": "b8498b82ebeb6a4b69bfa1c2a1193a868fc97810",
            "manifest_sha256": "255bee387dacadf0301fa2cf64c8145dba08f9fcd195e5aa22d819b1913dc0d1",
            "accuracy_map_sha256": "8375e72eaffca87a2b7479c42b29e08df45fec020fa6688e1424447197e5febb"
        },
        "curbramp": {
            "model_id": "sidewalk-validator-ai-curbramp",
            "training_date": "10-21-2026",
            "revision": "6791a64185caa5e99c8b65a9bd5f05a73961d919",
            "manifest_sha256": "498190166fa65f3997d55312794e4124d0c8c663a13b9fe72b516bfd16b58cdf",
            "accuracy_map_sha256": "e097f568a71aae6be073629843031028c6d39b9342c396b4ab81827af0ca2ece"
        },
        "obstacle": {
            "model_id": "sidewalk-validator-ai-obstacle",
            "training_date": "10-21-2026",
            "revision": "64b082c06cb7bef1943e35d707381e777793ad98",
            "manifest_sha256": "fb72d3ae9442a85c657dd530ec54fe894ae6b5e8af8ba2df8d0c62fb3cc0e60e",
            "accuracy_map_sha256": "b76b567a9d83b8ba03478403e53c9f64556fa86f455d703288756a2fa9e1644f"
        },
        "surfaceproblem": {
            "model_id": "sidewalk-validator-ai-surfaceproblem",
            "training_date": "10-21-2026",
            "revision": "b5497b7111e5216b97697fda410d3f62d933a748",
            "manifest_sha256": "de1a187d0c442c6f00045fdf0204e2253d5d49152f046c9818d35da0a450d342",
            "accuracy_map_sha256": "fa4eeec29dbcd164b1d08b43dcb877ef9b86ae19822f9b7bcf8971412742c49e"
        },
        "nocurbramp": {
            "model_id": "sidewalk-validator-ai-nocurbramp",
            "training_date": "10-21-2026",
            "revision": "ca7167d9ae145e10db9eaef64b425f2abad40d8a",
            "manifest_sha256": "d37c460fef98638954d7d6441cc95bfd077bab7d559215c347e7c319c46d9427",
            "accuracy_map_sha256": "8dc1f8309df13041bb6e027b720d41a2e0baa9491fb4e123c5e45c584dafbf26"
        }
    }
}
