"""The 2026 tagger: same answer shape as the 2024 one, abstaining tags, and its own view of the label."""
import json

import numpy as np
import pytest
import torch

import main
from sidewalk_ai_api.tagger_v2 import INPUT_SIZE, Fold, TaggerEnsemble, TaggerV2
from tests.test_app import AUTH, PANO_H, PANO_W, StubDepth, StubValidator, app_with, centroid, marker_pano, post  # noqa: F401

NEW, OLD = json.load(open("tag_thresholds_v2.json")), json.load(open("tag_thresholds.json"))
TAGS = [f"{t}/{tag}" for t in NEW for tag in NEW[t]]


class FakeEnsemble:
    """Every probability is ``p``; the severity score is ``s``."""
    tags, types, severity_cuts = TAGS, list(NEW), {"surfaceproblem": [-0.6, 1.3]}

    def __init__(self, p=1.0, s=0.0):
        self.p, self.s, self.images = p, s, []

    def predict(self, image):
        self.images.append(image)
        return np.full(len(TAGS), self.p), np.full(len(self.types), self.s)


def test_same_labels_and_tags_as_the_2024_tagger():
    assert {t: set(NEW[t]) for t in NEW} == {t: set(OLD[t]) for t in OLD}


@pytest.mark.parametrize("label_type,tag", [("surfaceproblem", "bumpy"), ("surfaceproblem", "utility panel"),
                                            ("surfaceproblem", "grass"), ("obstacle", "narrow")])
def test_held_out_tags_are_scored_but_never_added(label_type, tag):
    present, _, scores, _ = TaggerV2(FakeEnsemble(1.0), label_type).assess(None)
    assert NEW[label_type][tag]["present"] is None and tag in scores and tag not in present


def test_present_and_absent_never_overlap():
    for label_type in NEW:
        for p in np.linspace(0, 1, 101):
            present, absent, _, _ = TaggerV2(FakeEnsemble(p), label_type).assess(None)
            assert not set(present) & set(absent), (label_type, p)


@pytest.mark.parametrize("score,severity", [(-2, 1), (0, 2), (3, 3)])
def test_severity_is_for_surface_problems_only(score, severity):
    assert TaggerV2(FakeEnsemble(s=score), "surfaceproblem").assess(None)[3] == severity
    assert TaggerV2(FakeEnsemble(s=score), "obstacle").assess(None)[3] is None


def client_with(ensemble, image):
    from sidewalk_ai_api.panorama import Panorama
    models = main.Models(StubDepth(), {t: TaggerV2(ensemble, t) for t in main.TAGGER_LABEL_TYPES},
                         {t: StubValidator() for t in main.VALIDATOR_LABEL_TYPES})

    def pano(pano_id, cached_image_path=None):
        p = Panorama.__new__(Panorama)
        p.pano_id, p.panorama_image, p.image_source, p.zoom = pano_id, image, "cache", None
        return p
    return main.create_app(models).test_client(), pano


def test_process_keeps_its_fields_and_centres_the_label(monkeypatch):
    ensemble = FakeEnsemble(0.5)
    client, pano = client_with(ensemble, marker_pano(int(0.3 * PANO_W), int(0.6 * PANO_H), 6))
    monkeypatch.setattr(main, "Panorama", pano)
    out = post(client, label_type="surfaceproblem").get_json()
    assert {"tags", "tags_not_present", "tag_scores", "tagger_model_id", "tagger_training_date", "tagger_revision"} <= set(out)
    assert out["severity"] == 2 and out["tagger_model_id"] == "tagger-v2-b"
    assert "severity" not in post(client, label_type="curbramp").get_json()
    assert ensemble.images[0].size == (INPUT_SIZE, INPUT_SIZE)
    x, y = centroid(np.asarray(ensemble.images[0]))
    assert abs(x - INPUT_SIZE / 2) < 6 and abs(y - INPUT_SIZE / 2) < 6


def test_ensemble_loads_a_file_and_averages_the_mirror_image(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "w.pth"
    torch.save({"tags": TAGS, "types": list(NEW), "severity_cuts": {}, "folds": [Fold(len(TAGS), 4).state_dict()]}, path)
    ens = TaggerEnsemble(path, "cpu")
    img = main.Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8))
    a, b = ens.predict(img), ens.predict(img.transpose(main.Image.FLIP_LEFT_RIGHT))
    assert a[0].shape == (len(TAGS),) and np.allclose(a[0], b[0], atol=2e-3)
