"""What /process answers, field by field: every label type gets its own models' answer, and nothing that went wrong is
answered with a verdict. The website casts a vote from validation_result and validation_estimated_accuracy (0.92 or
more) and suggests what is in `tags`, so a mix-up between label types or fields here is a wrong vote in a live city.

The models and the panorama are stand-ins, and every model answers something else (test_app.py's stand-ins all agree)."""
import io
import json
import math
import os
import re
import subprocess
import sys
import types

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import main
import sidewalk_ai_api
from sidewalk_ai_api.model_map import MODEL_MAP
from sidewalk_ai_api.panorama import Panorama

AUTH = {"Authorization": "Bearer test-key"}
PANO_W, PANO_H = 1024, 512   # /process renders width // 4 = a 256 px view
VIEW = PANO_W // 4


class Depth:
    """Every pixel this deep, in metres. 50 m gives a crop of 122 px either side of the label."""
    def __init__(self):
        self.metres, self.images = 50.0, []

    def predict_depth(self, image):
        self.images.append(image)
        return np.full(image.shape[:2], self.metres, dtype=np.float32)


class Validator:
    def __init__(self, answer):
        self.answer, self.images = answer, []

    def validate(self, image):
        self.images.append(image)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Tagger(Validator):
    inference = Validator.validate


@pytest.fixture
def api(monkeypatch):
    """The app and its stand-ins: ``api.post(**fields)``, ``api.depth``, ``api.validators``, ``api.taggers``, and
    ``api.pano``, the panorama every request gets."""
    noise = np.random.default_rng(0).integers(0, 256, (PANO_H, PANO_W, 3), dtype=np.uint8)
    api = types.SimpleNamespace(
        depth=Depth(), pano=noise,
        validators={t: Validator((("correct", "incorrect")[i % 2], 0.9 + i / 1000, 0.8 + i / 1000))
                    for i, t in enumerate(main.VALIDATOR_LABEL_TYPES)},
        taggers={t: Tagger(([f"{t} has"], [f"{t} has not"], {f"{t} has": 0.75, f"{t} has not": 0.25}))
                 for t in main.TAGGER_LABEL_TYPES})

    def panorama(pano_id, cached_image_path=None, recorded_size=None):
        pano = Panorama.__new__(Panorama)
        pano.pano_id, pano.panorama_image, pano.image_source, pano.failure = pano_id, api.pano, "cache", None
        return pano
    monkeypatch.setattr(main, "Panorama", panorama)
    client = main.create_app(main.Models(api.depth, api.taggers, api.validators)).test_client()

    def post(headers=AUTH, **fields):
        data = {"label_type": "curbramp", "panorama_id": "testpano", "x": "0.3", "y": "0.6", **fields}
        return client.post("/process", data=data, headers=headers)
    api.post, api.client = post, client
    return api


def looked_up(label_type, verdict, score):
    """The accuracy of the highest threshold at or below ``score``, read from the file itself."""
    with open(f"accuracy_mappings/{label_type}.json") as f:
        rows = [(float(k), v) for k, v in json.load(f)[verdict].items()]
    return max([row for row in rows if row[0] <= score], default=(0, 0))[1]


# --- the right models for the label ---------------------------------------------------------------------------------

@pytest.mark.parametrize("label_type", main.VALIDATOR_LABEL_TYPES)
def test_every_label_type_gets_its_own_models_answer(api, label_type):
    r = api.post(label_type=label_type)
    verdict, score, map_score = api.validators[label_type].answer
    validator = MODEL_MAP["validator_models"][label_type]
    expected = {
        "label_type": label_type, "image_source": "cache", "tilt_applied": False, "tilt_beta": None,
        "coord_frame": "level", "api_version": main.API_VERSION,
        "validation_result": verdict, "validation_score": score, "validation_map_score": map_score,
        "validation_estimated_accuracy": looked_up(label_type, verdict, map_score),
        "validator_model_id": validator["model_id"], "validator_training_date": validator["training_date"],
        "validator_revision": validator["revision"]}
    if label_type in main.TAGGER_LABEL_TYPES:
        tagger = MODEL_MAP["tagger_models"][label_type]
        expected.update({
            "tags": [f"{label_type} has"], "tags_not_present": [f"{label_type} has not"],
            "tag_scores": {f"{label_type} has": 0.75, f"{label_type} has not": 0.25},
            "tagger_model_id": tagger["model_id"], "tagger_training_date": tagger["training_date"],
            "tagger_revision": tagger["revision"]})
    assert r.status_code == 200 and r.get_json() == expected
    asked = [t for models in (api.validators, api.taggers) for t, model in models.items() if model.images]
    assert set(asked) == {label_type}


def test_the_label_types_are_the_ones_with_models():
    """NoCurbRamp has a validator and no tagger; every other type has both."""
    assert set(main.VALIDATOR_LABEL_TYPES) == set(MODEL_MAP["validator_models"])
    assert set(main.TAGGER_LABEL_TYPES) == set(MODEL_MAP["tagger_models"])
    assert "nocurbramp" in main.VALIDATOR_LABEL_TYPES and "nocurbramp" not in main.TAGGER_LABEL_TYPES


@pytest.mark.parametrize("label_type", ["signal", "occlusion", "other", "CurbRamp", "curbramp ", "", "correct"])
def test_other_label_types_are_refused(api, label_type):
    r = api.post(label_type=label_type)
    assert r.status_code == 400 and "Invalid label_type" in r.get_json()["error"]
    assert api.depth.images == []


# --- the accuracy, which decides the vote ---------------------------------------------------------------------------

@pytest.mark.parametrize("verdict", ["correct", "incorrect"])
@pytest.mark.parametrize("label_type", main.VALIDATOR_LABEL_TYPES)
def test_the_accuracy_steps_exactly_at_its_threshold(api, monkeypatch, label_type, verdict):
    """At each threshold where the map changes, and at the last float64 below it, where the row before still holds."""
    monkeypatch.setattr(main, "webp_round_trip", lambda image: image)   # 70 ms a request, and not looked at here
    table = [(float(k), v) for k, v in main.accuracy_mappings[label_type][verdict].items()]
    steps = [(t, before, v) for (_, before), (t, v) in zip(table, table[1:]) if v != before]
    assert len(steps) >= 3
    cases = [(score, accuracy) for t, before, v in steps for score, accuracy in ((t, v), (math.nextafter(t, 0), before))]
    cases += [(1.0, table[-1][1]), (0.5, table[0][1]), (math.nextafter(0.5, 0), 0), (0.0, 0)]
    for score, accuracy in cases:
        api.validators[label_type].answer = verdict, 0.123, score   # the first score must not matter
        assert api.post(label_type=label_type).get_json()["validation_estimated_accuracy"] == accuracy, score


def test_a_score_that_is_not_a_number_has_no_accuracy(api):
    """Weights gone bad give NaN, which must never clear the website's gate."""
    for verdict in ("correct", "incorrect"):
        api.validators["curbramp"].answer = verdict, float("nan"), float("nan")
        assert api.post().get_json()["validation_estimated_accuracy"] == 0


# --- no verdict when something went wrong ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [("LABEL_0", 0.99, 0.99), RuntimeError("out of memory")])
def test_a_validator_failure_is_a_500_without_a_verdict(api, answer):
    """LABEL_0 is what transformers calls a class when a checkpoint comes without its names."""
    api.validators["curbramp"].answer = answer
    r = api.post()
    assert r.status_code == 500 and list(r.get_json()) == ["error"] and "validation error" in r.get_json()["error"]


def test_a_tagger_failure_is_a_500_and_is_logged(api, caplog):
    api.taggers["curbramp"].answer = RuntimeError("out of memory")
    r = api.post()
    assert r.status_code == 500 and r.get_json() == {"error": "Inference error: out of memory"}
    assert "Tagger failed for curbramp label on panorama testpano" in caplog.text and "Traceback" in caplog.text
    assert api.post(label_type="nocurbramp").status_code == 200   # the server goes on


def test_a_depth_failure_is_a_500_and_the_next_label_is_served(api, monkeypatch):
    with monkeypatch.context() as broken:
        broken.setattr(api.depth, "predict_depth", lambda image: 1 / 0)
        assert api.post().status_code == 500
    assert api.validators["curbramp"].images == [] and api.post().status_code == 200


# --- the crop -------------------------------------------------------------------------------------------------------

def rgb_crop(view, half):
    """The middle of the view, ``half`` pixels either side but no further than the view, as the models get it."""
    c = VIEW // 2
    part = view[max(c - half, 0):c + half, max(c - half, 0):c + half]
    return cv2.cvtColor(cv2.resize(part, (640, 640), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("size, used", [(100.001, 100), (100.999, 100), (127.5, 127), (128.5, 128), (129.5, 128),
                                        (300.5, 128), (6100.5, 128)])
def test_the_crop_is_6100_px_over_the_depth_but_stays_in_the_view(api, size, used):
    """In production the view is 2048 px, so every label within 6 m of the camera gets the whole view."""
    api.depth.metres = 6100 / size
    assert api.post().status_code == 200
    (view,) = api.depth.images
    crop, webp = rgb_crop(view, used), io.BytesIO()
    assert np.array_equal(np.asarray(api.taggers["curbramp"].images[0]), crop)
    Image.fromarray(crop).save(webp, "WEBP", quality=95)   # the validators were trained on crops saved like this
    assert np.array_equal(np.asarray(api.validators["curbramp"].images[0]), np.asarray(Image.open(webp).convert("RGB")))


def test_the_depth_is_read_at_the_label_itself(api, monkeypatch):
    """One pixel of another depth at the centre, as for a pole in front of a far wall."""
    def one_near_pixel(image):
        api.depth.images.append(image)
        depth = np.full(image.shape[:2], 80, dtype=np.float32)
        depth[VIEW // 2, VIEW // 2] = 6100 / 100.5
        return depth
    monkeypatch.setattr(api.depth, "predict_depth", one_near_pixel)
    assert api.post().status_code == 200
    assert np.array_equal(np.asarray(api.taggers["curbramp"].images[0]), rgb_crop(api.depth.images[0], 100))


# --- labels at the edges of the panorama ----------------------------------------------------------------------------

@pytest.mark.parametrize("x, y, rows, columns", [
    ("0", "0.6", slice(302, 313), [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]),   # the seam, seen from both its ends
    ("1", "0.6", slice(302, 313), [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]),
    ("1.0", "0.5", slice(251, 261), [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]),
    ("0.3", "0", slice(0, 8), slice(None)),                               # straight up and straight down
    ("0.3", "1", slice(-8, None), slice(None)),
])
def test_a_label_on_an_edge_of_the_panorama_is_in_the_middle_of_its_view(api, x, y, rows, columns):
    api.pano = np.zeros((PANO_H, PANO_W, 3), dtype=np.uint8)
    band = api.pano[rows]
    band[:, columns] = 255
    assert api.post(x=x, y=y).status_code == 200
    white = np.argwhere(api.depth.images[0][..., 0] > 127) + 0.5
    assert len(white) > 50 and np.abs(white.mean(axis=0) - VIEW / 2).max() < 1.5


@pytest.mark.parametrize("field", ["label_type", "panorama_id", "x", "y"])
def test_a_required_field_that_is_missing_is_named(api, field):
    data = {"label_type": "curbramp", "panorama_id": "testpano", "x": "0.3", "y": "0.6"}
    del data[field]
    r = api.client.post("/process", data=data, headers=AUTH)
    assert r.status_code == 400 and r.get_json() == {"error": f"Missing {field} parameter"} and api.depth.images == []


@pytest.mark.parametrize("fields, ok", [
    ({"x": "-0.000001"}, False), ({"x": "1.000001"}, False), ({"y": "-0.000001"}, False), ({"y": "1.000001"}, False),
    ({"y": ""}, False), ({"x": " 0.3 "}, True), ({"x": "3e-1"}, True), ({"x": "0,3"}, False),
    ({"camera_pitch": "30"}, True), ({"camera_pitch": "-30"}, True), ({"camera_pitch": "30.001"}, False),
    ({"camera_pitch": "1", "camera_roll": "30"}, True), ({"camera_roll": "-30.001"}, False),
    ({"tilt_beta": "1.5"}, True), ({"tilt_beta": "1.501"}, False), ({"tilt_beta": "0"}, True),
    ({"pano_width": "65536", "pano_height": "32768"}, True), ({"pano_width": "65537"}, False),
    ({"pano_height": "65537"}, False), ({"pano_width": "1", "pano_height": "1"}, True), ({"pano_width": "0.9"}, False),
    ({"pano_height": "0.9"}, False), ({"pano_width": "inf"}, False),
    ({"coord_frame": " rig "}, True), ({"coord_frame": "Rig"}, False), ({"coord_frame": ""}, True)])
def test_the_bounds_of_the_fields(api, fields, ok):
    r = api.post(**fields)
    assert r.status_code == (200 if ok else 400)
    assert ok or (list(r.get_json()) == ["error"] and api.depth.images == [])


def test_the_pose_reaches_the_view_as_sent(api, monkeypatch):
    """Pitch, roll and beta in that order: swapped, a vote is about a spot next to the label."""
    calls, label_view = [], main.label_view
    monkeypatch.setattr(main, "label_view", lambda *a: calls.append(a) or label_view(*a))
    pose = {"x": "0.25", "y": "0.75", "camera_pitch": "3", "camera_roll": "-2", "tilt_beta": "0.5"}
    assert api.post(**pose).status_code == 200 and api.post(**pose, coord_frame="rig").status_code == 200
    assert calls == [(0.25, 0.75, 90, VIEW, 3.0, -2.0, 0.5), (0.25, 0.75, 90, VIEW)]


# --- the password and the store -------------------------------------------------------------------------------------

@pytest.mark.parametrize("header", ["", "Bearer", "Bearer ", "test-key", "Bearer test-kez", "Bearer test-key2",
                                    "bearer test-key", "Basic test-key", "Bearer test-k\u00e9y"])
def test_a_wrong_password_gets_nothing(api, header):
    r = api.post(headers={"Authorization": header})
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"
    assert r.get_json() == {"error": "Missing or invalid API key"}
    assert "Server-Timing" not in r.headers and api.depth.images == []


def test_a_server_without_a_password_lets_nobody_in(api, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "")
    monkeypatch.setattr(main, "EXPECTED_AUTH_HEADER", "Bearer ")
    for header in ("Bearer ", "Bearer", ""):
        assert api.post(headers={"Authorization": header}).status_code == 401


def test_the_settings_are_read_from_the_variables_docker_start_sets():
    """Under another name the server would have no store, and report the panoramas only the store has as gone."""
    with open("docker_start.sh") as f:
        assert {"SIDEWALK_AI_API_KEY", "SIDEWALK_SCRAPES_DIR"} <= set(re.findall(r"-e (\w+)", f.read()))
    code = "import main; print(main.API_KEY, main.SCRAPES_DIR, sep='|')"
    env = {**os.environ, "SIDEWALK_AI_API_KEY": " k \n", "SIDEWALK_SCRAPES_DIR": "/panos"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.stdout == "k|/panos\n", r.stderr


@pytest.mark.parametrize("pano_id, path", [("abc", "/panos/chicago-il/ab/abc.jpg"), ("ab", "/panos/chicago-il/ab/ab.jpg"),
                                           ("a" * 128, f"/panos/chicago-il/aa/{'a' * 128}.jpg"), ("a", None)])
def test_where_a_panorama_is_looked_up(api, monkeypatch, pano_id, path):
    asked, panorama = [], main.Panorama
    monkeypatch.setattr(main, "SCRAPES_DIR", "/panos")
    monkeypatch.setattr(main, "Panorama", lambda *a, **k: asked.append((a, k["cached_image_path"])) or panorama(*a, **k))
    assert api.post(panorama_id=pano_id, city="chicago-il").status_code == 200
    ((args, asked_path),) = asked
    assert args == (pano_id,) and (asked_path and asked_path.replace(os.sep, "/")) == path


# --- loading the models ---------------------------------------------------------------------------------------------

@pytest.fixture
def model_classes(monkeypatch):
    """Replaces the three model modules; -> the list of what was built."""
    built = []

    def build(kind):
        return lambda label_type=None: built.append((kind, label_type)) or (kind, label_type)
    for module, name in (("tagger", "ImageTagger"), ("validator", "ImageValidator"),
                         ("depthanything", "DepthAnythingPredictor")):
        monkeypatch.setitem(sys.modules, f"sidewalk_ai_api.{module}", types.SimpleNamespace(**{name: build(module)}))
    monkeypatch.setattr(main, "verify_models", lambda *a, **k: None)   # checks files we don't have here
    return built


@pytest.mark.parametrize("gpu, allowed", [(True, None), (False, "1")])
def test_every_label_type_loads_its_own_models(model_classes, monkeypatch, gpu, allowed):
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: gpu)
    monkeypatch.delenv("SIDEWALK_ALLOW_CPU", raising=False)
    if allowed:
        monkeypatch.setenv("SIDEWALK_ALLOW_CPU", allowed)
    models = main.create_app().config["MODELS"]
    assert models.depth == ("depthanything", None)
    assert models.taggers == {t: ("tagger", t) for t in main.TAGGER_LABEL_TYPES}
    assert models.validators == {t: ("validator", t) for t in main.VALIDATOR_LABEL_TYPES}
    assert len(model_classes) == 1 + len(models.taggers) + len(models.validators)


def test_no_model_loads_with_a_wrong_accuracy_map(model_classes, monkeypatch):
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(MODEL_MAP["validator_models"]["nocurbramp"], "accuracy_map_sha256", "0" * 64)
    with pytest.raises(RuntimeError, match="nocurbramp"):
        main.create_app()
    assert model_classes == []


@pytest.mark.parametrize("change, message", [
    ({"correct": {"0.5": 0.0, "0.8": 1.0, "1.0": 1.0}}, None),              # 0 and 1 themselves are accuracies
    ({"correct": {"0.6": 0.1, "1.0": 0.9}}, "must ascend"), ({"correct": {"0.5": 0.1, "0.9": 0.9}}, "must ascend"),
    ({"correct": {"0.5": 0.1, "0.9": 0.2, "0.8": 0.3, "1.0": 0.4}}, "must ascend"),
    ({"correct": {"0.5": 0.1, "0.8": 0.9, "1.0": 0.8}}, "non-decreasing"),
    ({"correct": {"0.5": -0.1, "1.0": 0.8}}, "non-decreasing"), ({"correct": {"0.5": 0.1, "1.0": 1.1}}, "non-decreasing"),
    ({"unsure": {"0.5": 0.1, "1.0": 0.9}}, "expected verdicts")])
def test_a_malformed_accuracy_map_stops_the_server(monkeypatch, change, message):
    """Read through the lookup, any of these serves an accuracy that was never fitted."""
    monkeypatch.setitem(main.accuracy_mappings, "curbramp", {**main.accuracy_mappings["curbramp"], **change})
    if message is None:
        return main.check_accuracy_maps(["curbramp"])
    with pytest.raises(RuntimeError, match=message):
        main.check_accuracy_maps(["curbramp"])


@pytest.mark.parametrize("allowed", ["0", "true", ""])
def test_no_gpu_stops_the_server_and_says_why(model_classes, monkeypatch, capsys, allowed):
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("SIDEWALK_ALLOW_CPU", allowed)
    with pytest.raises(SystemExit) as stop:
        main.create_app()
    assert stop.value.code == 3 and "No GPU found" in capsys.readouterr().err and model_classes == []


def test_one_worker_with_time_for_a_download():
    """A second worker would load every model twice onto the GPU; gunicorn's usual 30 s would cut a download short."""
    with open("ignition.sh") as f:
        command = f' {" ".join(f.read().split("exec gunicorn")[1].replace(chr(92), " ").split())} '
    for part in (" -w 1 ", " -b 0.0.0.0:5000 ", " --timeout 120 ", ' "main:create_app()" '):
        assert part in command


# --- the validator's own class --------------------------------------------------------------------------------------

@pytest.mark.parametrize("gpu, device", [(True, "cuda"), (False, "cpu")])
def test_the_validator_loads_its_pinned_files_and_feeds_them_the_crop(monkeypatch, gpu, device):
    """The processor and the model come from the label type's own folder, with training's settings, and the model
    gets what the processor made of the crop. Both on the GPU: on the CPU by mistake, every label would be slow."""
    loads, seen, devices = [], [], []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    crop = Image.new("RGB", (640, 640), (1, 2, 3))

    class Batch(dict):
        def to(self, device):
            devices.append(("crop", device))
            return self

    class ProcessorPil:
        def __call__(self, image, return_tensors):
            seen.append((image, return_tensors))
            return Batch(pixel_values="the crop's tensor")

    class Model:
        use_kernels = False
        config = types.SimpleNamespace(id2label={0: "correct", 1: "incorrect"})

        def to(self, device):
            devices.append(("model", device))
            return self

        def __call__(self, pixel_values):
            seen.append(pixel_values)
            assert not torch.is_grad_enabled()
            return types.SimpleNamespace(logits=torch.tensor([[-1.0, 2.0]]))

    def loader(thing):
        return types.SimpleNamespace(from_pretrained=lambda repo, **kwargs: loads.append((str(repo), kwargs)) or thing)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoImageProcessor=loader(ProcessorPil()), AutoModelForImageClassification=loader(Model())))
    monkeypatch.delitem(sys.modules, "sidewalk_ai_api.validator", raising=False)
    monkeypatch.delattr(sidewalk_ai_api, "validator", raising=False)
    import sidewalk_ai_api.validator as module
    # Not monkeypatch, whose cleanup would put this module, built on the stand-ins, back for later tests.
    del sys.modules["sidewalk_ai_api.validator"], sidewalk_ai_api.validator

    verdict, score, _ = module.ImageValidator("obstacle").validate(crop)
    assert verdict == "incorrect" and score == pytest.approx(1 / (1 + math.exp(-3)))
    assert seen == [(crop, "pt"), "the crop's tensor"] and devices == [("model", device), ("crop", device)]
    (processor_repo, processor), (model_repo, model) = loads
    entry = MODEL_MAP["validator_models"]["obstacle"]
    assert processor_repo == model_repo and model_repo.replace(os.sep, "/").endswith(f"/{entry['model_id']}/{entry['revision']}")
    assert processor["backend"] == "pil"             # torchvision's resize gives other scores
    assert model["dtype"] is torch.float32
