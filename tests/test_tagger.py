"""ImageTagger: which tags it suggests, from a crop to the thresholds. The real class runs with a stand-in backbone (no
86M-parameter network) and a checkpoint made here, so each tag gets the logit the test chose. Nothing here depends on
the threshold values that ship, only on how they are used and on the two JSON files fitting together."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import main
from sidewalk_ai_api import tagger as tagger_module
from sidewalk_ai_api.model_map import MODEL_MAP

with open("mappings.json") as f:
    NAMES = json.load(f)
with open("tag_thresholds.json") as f:
    THRESHOLDS = json.load(f)


class Backbone(nn.Module):
    """Answers any image with ones, which its norm doubles, and keeps the images."""
    def __init__(self):
        super().__init__()
        self.images = []
        self.norm = nn.Module()
        self.norm.forward = lambda x: 2 * x

    def forward(self, x):
        self.images.append(x)
        return torch.ones(len(x), 768)


@pytest.fixture
def make_tagger(monkeypatch, tmp_path):
    """make(label_type, logits, wrapped) -> the real ImageTagger, its checkpoint giving class i ``logits[i]``, or
    with nothing in it (None). The checkpoint path it asked for is in ``make.paths``, the HuggingFace revisions in ``make.revisions``."""
    def vit_base(**kwargs):   # the network the weights were trained in; other numbers would not fit them
        assert kwargs == {"patch_size": 14, "img_size": 526, "init_values": 1.0, "num_register_tokens": 4, "block_chunks": 0}
        return Backbone()
    monkeypatch.setattr(tagger_module, "vit_base", vit_base)
    paths, revisions = [], []

    def hub(repo, filename, revision=None, **kwargs):
        revisions.append(revision)
        return str(tmp_path / repo / filename)
    # Whichever way the module finds its files: the HuggingFace cache, or a folder of our own (model_store.py).
    monkeypatch.setattr(tagger_module, "hf_hub_download", hub, raising=False)
    monkeypatch.setattr(tagger_module, "model_folder", lambda entry, *a: Path(tmp_path) / entry["repo"], raising=False)

    def make(label_type, logits, wrapped=False):
        weights = {}
        if logits is not None:
            logits = torch.as_tensor(logits, dtype=torch.float32)
            weights = {"classifier.0.weight": torch.zeros(256, 768), "classifier.0.bias": torch.zeros(256),
                       "classifier.2.weight": torch.zeros(len(logits), 256), "classifier.2.bias": torch.zeros(len(logits))}
            weights["classifier.0.weight"][0, 0] = 1       # 2 when the norm was applied once
            weights["classifier.2.weight"][:, 0] = logits / 2

        def load(path, **kwargs):
            paths.append(str(path))
            return {"model_state_dict": weights, "epoch": 3} if wrapped else weights
        monkeypatch.setattr(tagger_module.torch, "load", load)
        return tagger_module.ImageTagger(label_type)
    make.paths, make.revisions = paths, revisions
    return make


CROP = Image.fromarray(np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8))


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("label_type", main.TAGGER_LABEL_TYPES)
def test_each_score_goes_to_its_own_tag(make_tagger, label_type, wrapped):
    """The network's outputs are named by their place in mappings.json; NULL places have no tag."""
    logits = np.linspace(-9, 9, len(NAMES[label_type]))
    tagger = make_tagger(label_type, logits, wrapped)
    assert not tagger.classifier.training
    entry = MODEL_MAP["tagger_models"][label_type]
    assert make_tagger.paths[0].endswith(f"{entry['repo']}/{entry['model_id']}.pth")
    assert make_tagger.revisions in ([], [entry["revision"]])
    _, _, scores = tagger.inference(CROP)
    expected = {name: 1 / (1 + math.exp(-x)) for name, x in zip(NAMES[label_type], logits) if name != "NULL"}
    assert scores == pytest.approx(expected, abs=1e-6)


def test_weights_of_another_network_are_refused(make_tagger):
    """Rather than serving the random numbers a layer starts with: here a checkpoint for 9 classes, and an empty one."""
    with pytest.raises(RuntimeError, match="size mismatch"):
        make_tagger("curbramp", [0.0] * 9)
    for wrapped in (False, True):
        with pytest.raises(RuntimeError, match="Missing key"):
            make_tagger("curbramp", None, wrapped)


def test_thresholds_are_inclusive_and_either_side_can_be_off(make_tagger):
    tagger = make_tagger("curbramp", np.linspace(-3, 3, 10))
    p = tagger.inference(CROP)[2]["steep"]
    above, below = math.nextafter(p, 1), math.nextafter(p, 0)
    for present, absent, expected in [
            (p, None, (["steep"], [])), (above, None, ([], [])), (below, None, (["steep"], [])),
            (None, p, ([], ["steep"])), (None, below, ([], [])), (None, above, ([], ["steep"])),
            (above, below, ([], [])), (p, below, (["steep"], [])), (above, p, ([], ["steep"])), (None, None, ([], []))]:
        tagger.tag_thresholds = {"steep": {"present": present, "absent": absent}}
        assert tagger.inference(CROP) == (*expected, {"steep": p}), (present, absent)


@pytest.mark.parametrize("logit, p", [(200, 1.0), (-200, 0.0), (float("nan"), None)])
def test_scores_of_exactly_0_and_1_and_nan(make_tagger, logit, p):
    """A threshold of 0 is a threshold, not a missing one, and a broken score suggests nothing."""
    tagger = make_tagger("curbramp", [logit] * 10)
    tagger.tag_thresholds = {"steep": {"present": 1.0, "absent": 0.0}, "narrow": {"present": 0.0, "absent": None}}
    present, absent, scores = tagger.inference(CROP)
    assert (present, absent) == {1.0: (["steep", "narrow"], []), 0.0: (["narrow"], ["steep"]), None: ([], [])}[p]
    assert p is None or set(scores.values()) == {p}


def test_a_tag_the_network_does_not_have_does_not_stop_the_others(make_tagger):
    tagger = make_tagger("curbramp", [5.0] * 10)
    tagger.tag_thresholds = {"new tag": {"present": 0.5, "absent": None}, "narrow": {"present": None, "absent": None},
                             "steep": {"present": 0.5, "absent": None}}
    present, absent, scores = tagger.inference(CROP)
    assert (present, absent, list(scores)) == (["steep"], [], ["narrow", "steep"])


@pytest.mark.parametrize("size", [(640, 640), (640, 480), (300, 640), (100, 90)])
def test_the_network_sees_the_crop_as_in_training(make_tagger, size):
    """Squeezed to 256 x 256, then 5 px of black on every side (266 = 19 patches of 14), then ImageNet's mean and
    spread, in RGB order."""
    tagger = make_tagger("curbramp", [0.0] * 10)
    crop = CROP.resize(size)
    tagger.inference(crop)
    padded = np.zeros((266, 266, 3), dtype=np.float32)
    padded[5:261, 5:261] = np.asarray(crop.resize((256, 256), Image.BILINEAR)) / 255
    expected = (padded - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    (seen,) = tagger.classifier.transformer.images
    assert seen.shape == (1, 3, 266, 266) and seen.dtype == torch.float32
    np.testing.assert_allclose(seen[0].detach().permute(1, 2, 0).numpy(), expected, atol=1e-5)


def test_the_padding_of_an_odd_remainder():
    """Not reached at 256 px: a size that needs an odd number of columns or rows still ends on whole patches."""
    white = Image.new("RGB", (50, 50), (255,) * 3)
    padded = np.asarray(tagger_module.ResizeAndPad((9, 28), 14)(white))[..., 0]
    assert padded.shape == (14, 28)                      # 9 rows need 5 more: 2 above, 3 below; 28 columns need none
    assert np.flatnonzero(padded[:, 0]).tolist() == list(range(2, 11))


def test_the_tag_files_fit_together():
    """A tag in only one of the two files is never scored or never suggested, and nothing else says so."""
    assert set(NAMES) == set(THRESHOLDS) == set(main.TAGGER_LABEL_TYPES) == set(MODEL_MAP["tagger_models"])
    for label_type, tags in THRESHOLDS.items():
        names = [name for name in NAMES[label_type] if name != "NULL"]
        assert len(set(names)) == len(names) and set(names) == set(tags), label_type
        for tag, limits in tags.items():
            assert set(limits) == {"present", "absent"}, (label_type, tag)
            present, absent = limits["present"], limits["absent"]
            assert all(v is None or 0 < v < 1 for v in (present, absent)), (label_type, tag)
            assert None in (present, absent) or absent < present, (label_type, tag)  # never both suggested and denied


def test_the_places_the_networks_were_trained_with():
    """mappings.json names the outputs of trained weights by their order, so moving a line renames the tags. Pinned
    here: the unused places, and the place of every tag the API can suggest."""
    assert {t: (len(names), [i for i, name in enumerate(names) if name == "NULL"]) for t, names in NAMES.items()} == {
        "crosswalk": (10, [3, 4, 7]), "curbramp": (10, [4, 9]), "obstacle": (20, [2, 6, 13]), "surfaceproblem": (13, [9])}
    places = {"curbramp": {"missing tactile warning": 0},
              "obstacle": {"parked car": 8, "trash/recycling can": 14},
              "surfaceproblem": {"brick/cobblestone": 0, "grass": 4, "height difference": 5}}
    for label_type, tags in places.items():
        assert {tag: NAMES[label_type].index(tag) for tag in tags} == tags
    for label_type, tags in THRESHOLDS.items():
        suggested = {tag for tag, limits in tags.items() if limits["present"] is not None}
        assert suggested <= set(places.get(label_type, {})), label_type
