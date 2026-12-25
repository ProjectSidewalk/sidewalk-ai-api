"""What the 2024 tagger may suggest (tag_thresholds.json): no removals, and only the additions in ADDED."""
import json
import math

import pytest
import torch
from PIL import Image
from torch import nn

import main
from sidewalk_ai_api.tagger import ImageTagger
from test_app import app_with, post  # noqa: F401  (app_with is a fixture)

with open("tag_thresholds.json") as f:
    THRESHOLDS = json.load(f)
with open("mappings.json") as f:
    NAMES = json.load(f)

ADDED = {("curbramp", "missing tactile warning"): 0.999032616615295,
         ("obstacle", "parked car"): 0.99954742193222,
         ("obstacle", "trash/recycling can"): 0.996601343154907,
         ("surfaceproblem", "brick/cobblestone"): 0.460518807172775,
         ("surfaceproblem", "height difference"): 0.990894317626953}


def tagger_scoring(label_type, p):
    """The real ImageTagger with the thresholds file as shipped, whose network gives every tag probability ``p``."""
    tagger = ImageTagger.__new__(ImageTagger)
    tagger.device, tagger.label_type = torch.device("cpu"), label_type
    tagger.tag_names, tagger.tag_thresholds = NAMES[label_type], THRESHOLDS[label_type]
    tagger.data_transforms = lambda img: torch.zeros(3, 14, 14)
    net = nn.Module()
    net.transformer = nn.Identity()
    net.transformer.norm = nn.Identity()
    logits = torch.logit(torch.tensor([[p] * len(tagger.tag_names)], dtype=torch.float64))
    net.classifier = lambda x: logits
    tagger.classifier = net
    return tagger


@pytest.mark.parametrize("p", [1e-9, 1e-5, 0.01, 0.4, 0.9, 0.9995, 1 - 1e-9])
@pytest.mark.parametrize("label_type", main.TAGGER_LABEL_TYPES)
def test_any_score_gives_no_removal_and_only_the_known_additions(label_type, p):
    present, absent, scores = tagger_scoring(label_type, p).inference(Image.new("RGB", (20, 20)))
    assert absent == []
    assert present == [t for t in THRESHOLDS[label_type] if p >= ADDED.get((label_type, t), 2)]
    assert set(scores) == set(NAMES[label_type]) - {"NULL"}  # every tag is still scored


def test_process_still_returns_both_lists_and_the_grass_score(app_with):  # noqa: F811
    client, stubs, _ = app_with
    stubs.tagger.inference = tagger_scoring("surfaceproblem", 0.95).inference
    out = post(client, label_type="surfaceproblem").get_json()
    assert out["tags"] == ["brick/cobblestone"]  # grass (0.878) was suggested here before API 1.2.8
    assert out["tags_not_present"] == []
    assert out["tag_scores"]["grass"] == pytest.approx(0.95)


def test_only_these_tags_can_be_added_at_these_thresholds():
    assert {(ty, tag): c["present"] for ty, tags in THRESHOLDS.items() for tag, c in tags.items()
            if c["present"] is not None} == ADDED


def test_no_tag_has_a_removal_threshold():
    assert [(ty, tag) for ty, tags in THRESHOLDS.items() for tag, c in tags.items() if c["absent"] is not None] == []


def test_inference_still_applies_both_kinds_of_threshold():
    """No shipped tag has an "absent" value, so this is what covers the way back: restoring one in the file."""
    tagger = tagger_scoring("curbramp", 0.3)
    score = tagger.inference(Image.new("RGB", (20, 20)))[2]["narrow"]
    above, below = math.nextafter(score, 1), math.nextafter(score, 0)
    tagger.tag_thresholds = {"narrow": {"present": score, "absent": None},
                             "steep": {"present": above, "absent": None},
                             "surface problem": {"present": None, "absent": score},
                             "points into traffic": {"present": None, "absent": below},
                             "missing tactile warning": {"present": above, "absent": score},
                             "not level with street": {"present": None, "absent": None}}
    present, absent, scores = tagger.inference(Image.new("RGB", (20, 20)))
    assert (present, absent) == (["narrow"], ["surface problem", "missing tactile warning"])
    assert scores == dict.fromkeys(tagger.tag_thresholds, score)
