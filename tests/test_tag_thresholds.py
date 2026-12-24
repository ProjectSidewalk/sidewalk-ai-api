"""The tagger suggests no removals (tag_thresholds.json has no "absent" value) and still suggests the same additions."""
import json

import pytest
import torch
from PIL import Image
from torch import nn

import main
from sidewalk_ai_api.tagger import ImageTagger

with open("tag_thresholds.json") as f:
    THRESHOLDS = json.load(f)
with open("mappings.json") as f:
    NAMES = json.load(f)

ADDED = {("curbramp", "missing tactile warning"): 0.999032616615295,
         ("obstacle", "parked car"): 0.99954742193222,
         ("obstacle", "trash/recycling can"): 0.996601343154907,
         ("surfaceproblem", "brick/cobblestone"): 0.460518807172775,
         ("surfaceproblem", "grass"): 0.878179550170898,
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
def test_no_score_suggests_a_removal(label_type, p):
    present, absent, scores = tagger_scoring(label_type, p).inference(Image.new("RGB", (20, 20)))
    assert absent == []
    assert present == [t for t in THRESHOLDS[label_type] if p >= ADDED.get((label_type, t), 2)]
    assert set(scores) == set(THRESHOLDS[label_type])  # every tag is still scored


def test_the_added_tags_and_their_thresholds_are_unchanged():
    assert {(ty, tag): c["present"] for ty, tags in THRESHOLDS.items() for tag, c in tags.items()
            if c["present"] is not None} == ADDED
