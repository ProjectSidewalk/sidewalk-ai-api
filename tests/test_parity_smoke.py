"""regression/parity_smoke.py's checks, without a server: the response parser, the lookup, the preflight."""

import csv
import importlib
import io
import json
import os
import shutil
import struct
import sys
import urllib.parse

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "regression"))
ps = importlib.import_module("parity_smoke")
be = importlib.import_module("build_expected")
from sidewalk_ai_api import model_map  # noqa: E402

# sidewalk-panorama-tools samples/sample_pano.jpg, the panorama the server must have in its cache
PANO_SHA256 = "3a85e22b22b994986560f45e923c6ad42ec3e62e95a0131da278dc0b69b69706"
# Pinned here so that a change to the committed rows or to the judging rule shows up as a changed test.
ROWS, JUDGED, JUDGED_IF = 330, 224, {"max_spread": 0.002, "min_crop_margin": 0.1}

MAPS = {t: json.load(open(os.path.join(REPO_ROOT, "accuracy_mappings", f"{t}.json")))
        for t in ("crosswalk", "curbramp", "nocurbramp", "obstacle", "surfaceproblem")}


def good_response(label_type="curbramp", score=0.99995, result="correct", map_score=None):
    """A sound response. ``map_score`` defaults to ``score``, or to 1.0 where the float32 softmax saturates."""
    if map_score is None:
        map_score = 1.0 if 1 - score <= 2**-24 else score
    resp = {"label_type": label_type, "api_version": "1.2.0", "image_source": "cache", "tilt_applied": False,
            "coord_frame": "level", "validation_result": result, "validation_score": score,
            "validation_map_score": map_score,
            "validation_estimated_accuracy": ps.lookup_accuracy(MAPS[label_type][result], map_score),
            "validator_model_id": f"sidewalk-validator-ai-{label_type}", "validator_training_date": "10-21-2026",
            "validator_revision": model_map.MODEL_MAP["validator_models"][label_type]["revision"]}
    if label_type in ps.TAGGER_LABEL_TYPES:
        resp.update(tags=[], tags_not_present=[], tag_scores={"a": 0.1}, tagger_model_id="x",
                    tagger_training_date="12-03-2024",
                    tagger_revision=model_map.MODEL_MAP["tagger_models"][label_type]["revision"])
    return resp


def test_good_responses_pass():
    assert ps.check_response(good_response(), "curbramp", MAPS) == []
    assert ps.check_response(good_response("nocurbramp", 0.7, "incorrect"), "nocurbramp", MAPS) == []


@pytest.mark.parametrize("field, value, what", [
    ("validator_training_date", "2026-10-21", "not MM-dd-yyyy"),       # ISO, which the website cannot parse
    ("validator_training_date", "13-01-2026", "not MM-dd-yyyy"),       # month 13
    ("tagger_training_date", "10/21/2026", "not MM-dd-yyyy"),
    ("image_source", "disk", "not in the website's enum"),
    ("validator_revision", "0" * 40, "not the pinned one"),
    ("tagger_revision", "0" * 40, "not the pinned one"),
    ("coord_frame", "gravity", "coord_frame ="),
    ("validation_result", "unsure", "validation_result ="),
    ("validation_score", 1.5, "validation_score ="),
    ("validation_score", True, "is bool"),
    ("validation_score", 1e39, "validation_score ="),                  # beyond float32: reported, not a crash
    pytest.param("validation_score", 10**400, "validation_score =", id="an-integer-beyond-float64"),
    ("validation_map_score", 1e39, "validation_map_score ="),
    ("validation_map_score", float("nan"), "validation_map_score ="),
    ("validation_map_score", "0.99995", "validation_map_score is str"),
    ("validation_map_score", 0.9999, "not the float32 softmax"),
    ("label_type", "crosswalk", "expected curbramp"),
])
def test_bad_fields_are_reported(field, value, what):
    resp = good_response()
    resp[field] = value
    problems = ps.check_response(resp, "curbramp", MAPS)
    assert any(what in p for p in problems), problems


def test_a_model_only_we_hold_passes(monkeypatch):
    """Its revision is a manifest hash, 64 characters instead of a HuggingFace commit's 40."""
    for kind in ("validator_models", "tagger_models"):
        monkeypatch.setitem(model_map.MODEL_MAP[kind]["curbramp"], "revision", "c" * 64)
    assert ps.check_response(good_response(), "curbramp", MAPS) == []


def test_missing_fields_are_reported():
    resp = good_response()
    del resp["tags"]
    del resp["validation_estimated_accuracy"]
    del resp["validation_map_score"]                                 # as an instance older than API 1.2.3 answers
    problems = ps.check_response(resp, "curbramp", MAPS)
    assert "missing validation_map_score" in problems
    assert "missing tags" in problems and "missing validation_estimated_accuracy" in problems


def test_lookup_is_the_floor_not_the_ceiling():
    """The API keeps the highest threshold <= confidence; a ceiling lookup would serve the next grid point's value."""
    table = {"0.5": 0.0, "0.6": 0.5, "0.7": 0.9, "1.0": 0.95}
    assert ps.lookup_accuracy(table, 0.65) == 0.5
    assert ps.lookup_accuracy(table, 0.7) == 0.9
    assert ps.lookup_accuracy(table, 0.49) == 0
    assert ps.lookup_accuracy(table, 1.0) == 0.95
    resp = good_response(score=0.65)
    resp["validation_estimated_accuracy"] = 0.9                      # the ceiling's value
    maps = dict(MAPS)
    maps["curbramp"] = {"correct": table, "incorrect": table}
    problems = ps.check_response(resp, "curbramp", maps)
    assert any("this checkout's map gives 0.5" in p for p in problems), problems


BELOW_ONE = 1 - 2**-24                                                 # the float32 value just under 1.0


@pytest.mark.parametrize("score", [0.9999999586006244, 0.99999999, 1.0])   # the first is a logit margin of 17
def test_a_saturated_score_reads_only_the_maps_last_row(score):
    """The float32 softmax of these is exactly 1.0. An instance that looks up the float64 score, or that score rounded
    to float32 (0.99999994 for the first), serves the row below, which costs an Obstacle "correct" its vote."""
    top, below = (MAPS["obstacle"]["correct"][k] for k in ("1.0", "0.999999"))
    assert top >= 0.92 > below
    assert ps.check_response(good_response("obstacle", score, map_score=1.0), "obstacle", MAPS) == []
    wrong_row = good_response("obstacle", score, map_score=1.0)
    wrong_row["validation_estimated_accuracy"] = below
    assert any(f"map gives {top}" in p for p in ps.check_response(wrong_row, "obstacle", MAPS))
    rounded = good_response("obstacle", score, map_score=BELOW_ONE)    # consistent with itself, but not float32 softmax
    assert rounded["validation_estimated_accuracy"] == below
    problems = ps.check_response(rounded, "obstacle", MAPS)
    assert len(problems) == 1 and "not the float32 softmax" in problems[0]


def test_the_two_scores_may_differ_by_two_float32_steps_and_no_more():
    score = 0.75
    for steps, ok in ((0, True), (2, True), (-2, True), (3, False), (-3, False), (16, False)):
        resp = good_response("obstacle", score, map_score=score + steps * 2**-24)
        assert (ps.check_response(resp, "obstacle", MAPS) == []) == ok, steps
    # Just short of saturation (1 - score is 1.5 float32 steps), 1.0 is close enough but is not what float32 gives.
    score = 1 - 1.5 * 2**-24
    assert ps.check_response(good_response("obstacle", score, map_score=BELOW_ONE), "obstacle", MAPS) == []
    problems = ps.check_response(good_response("obstacle", score, map_score=1.0), "obstacle", MAPS)
    assert len(problems) == 1 and "not the float32 softmax" in problems[0]


@pytest.mark.parametrize("short_of_one, map_score, ok", [
    (1 + 8.4e-7, 1.0, True),                                           # about the most seen in 96 million samples
    (1 + 5e-6, 1.0, True),
    (1 + 2e-5, 1.0, False),
    (1 - 5e-6, BELOW_ONE, True),
    (1 - 2e-5, BELOW_ONE, False),
])
def test_the_switch_to_one_has_room_for_float32_rounding(short_of_one, map_score, ok):
    resp = good_response("obstacle", 1 - short_of_one * 2**-24, map_score=map_score)
    assert (ps.check_response(resp, "obstacle", MAPS) == []) == ok


def test_a_correct_answer_right_at_the_switch_passes():
    """Logits -6.635531902313232 and 10: float32 rounds their difference up, so its softmax is 1.0 a little early."""
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[-6.635531902313232, 10.0]])
    score, map_score = (torch.softmax(x, dim=-1)[0, 1].item() for x in (logits.double(), logits))
    assert map_score == 1.0 and 1 - score > 2**-24
    assert ps.check_response(good_response("obstacle", score, map_score=map_score), "obstacle", MAPS) == []


def test_the_map_check_needs_only_a_sound_lookup_score():
    """It runs without validation_score, and says nothing about the map when the lookup score or accuracy is unusable."""
    resp = good_response()
    resp["validation_estimated_accuracy"] = 0.5
    del resp["validation_score"]
    problems = ps.check_response(resp, "curbramp", MAPS)
    assert len(problems) == 2 and "missing validation_score" in problems
    assert any("this checkout's map gives" in p for p in problems)
    for changes, expected in (({"validation_map_score": float("nan")}, "validation_map_score = nan"),
                              ({"validation_estimated_accuracy": float("nan")}, "validation_estimated_accuracy = nan"),
                              ({"validation_map_score": None}, "validation_map_score is NoneType")):
        problems = ps.check_response({**good_response(), **changes}, "curbramp", MAPS)
        assert len(problems) == 1 and expected in problems[0], problems


def test_the_accuracy_must_be_the_maps_exactly():
    resp = good_response()
    resp["validation_estimated_accuracy"] += 1e-10
    assert any("this checkout's map gives" in p for p in ps.check_response(resp, "curbramp", MAPS))


def rows_for(revision, label_types=("curbramp", "crosswalk")):
    return [{"label_type": t, "validator_revision": revision} for t in label_types]


def test_staleness_check(monkeypatch):
    here = {"generated_on": {"machine": ps.platform.machine()}}
    pinned = {t: "a" * 40 for t in MAPS}
    for t in pinned:
        monkeypatch.setitem(model_map.MODEL_MAP["validator_models"][t], "revision", pinned[t])
    assert ps.preflight(rows_for("a" * 40), here, False) == []
    fatal = ps.preflight(rows_for("b" * 40), here, False)
    assert len(fatal) == 1 and "rows " + "b" * 40 in fatal[0] and "pinned " + "a" * 40 in fatal[0]   # not truncated
    fatal = ps.preflight(rows_for(""), here, False)                  # blank revision is stale, not skipped
    assert len(fatal) == 1 and "(blank)" in fatal[0]
    fatal = ps.preflight([{"label_type": "curbramp"}], here, False)  # no column at all
    assert any("no validator_revision column" in f for f in fatal)
    fatal = ps.preflight(rows_for("a" * 40, ("curbramp", "signal")), here, False)
    assert len(fatal) == 1 and "label_type(s) ['signal']" in fatal[0]
    monkeypatch.setitem(model_map.MODEL_MAP["validator_models"]["curbramp"], "revision", model_map.PLACEHOLDER_REVISION)
    fatal = ps.preflight(rows_for("a" * 40, ("curbramp",)), here, False)
    assert len(fatal) == 1 and model_map.PLACEHOLDER_REVISION in fatal[0]


def test_isa_preflight(monkeypatch, capsys):
    for t in MAPS:
        monkeypatch.setitem(model_map.MODEL_MAP["validator_models"][t], "revision", "a" * 40)
    rows = rows_for("a" * 40)
    monkeypatch.setattr(ps.platform, "machine", lambda: "x86_64")
    prov = {"generated_on": {"machine": "arm64", "date": "d"}}
    fatal = ps.preflight(rows, prov, False)
    assert len(fatal) == 1 and "generated on arm64; this machine is x86_64" in fatal[0]
    assert ps.preflight(rows, prov, True) == [] and "WARNING: expected values were generated on arm64" in capsys.readouterr().out
    monkeypatch.setattr(ps.platform, "machine", lambda: "aarch64")   # Linux arm64 spelling matches macOS arm64
    assert ps.preflight(rows, prov, False) == []
    monkeypatch.setattr(ps.platform, "machine", lambda: "AMD64")     # Windows spelling of x86_64
    assert ps.preflight(rows, {"generated_on": {"machine": "x86_64"}}, False) == []
    for unknown in (None, {}, {"file": "x"}, {"generated_on": {}}, {"generated_on": {"machine": ""}}):
        fatal = ps.preflight(rows, unknown, False)                   # nothing says which CPU made the rows
        assert len(fatal) == 1 and "generated on an unknown CPU" in fatal[0], unknown
        assert ps.preflight(rows, unknown, True) == []


def committed_rows():
    with open(ps.DEFAULT_EXPECTED, newline="") as f:
        return list(csv.DictReader(f))


def confidence(row, p):
    """The winning class's own float32 probability, which the API looks the map up at. For the expected p it is in the
    CSV. For another p it is rebuilt from 1 - p: at most two float32 steps off, and exactly 1.0 where the model's is."""
    if p == expected(row):
        return float(row["expected_confidence"])
    return p if p >= 0.5 else 1.0 if p <= 2**-24 else struct.unpack("f", struct.pack("f", 1 - p))[0]


@pytest.fixture
def smoke(monkeypatch, capsys):
    """smoke(p_of) runs main() on the committed rows against a stand-in server whose p(incorrect) is p_of(row), and
    returns (exit code, FAIL and FATAL lines). `change` edits each response; `argv` holds main()'s arguments."""
    def run(p_of, change=lambda row, resp: resp, argv=()):
        def call(url, key, row, *_):
            p = p_of(row)
            return 200, change(row, good_response(row["label_type"], confidence(row, p), "incorrect" if p >= 0.5 else "correct"))
        monkeypatch.setattr(ps, "call", call)
        monkeypatch.setattr(ps, "load_api_key", lambda: "k")
        monkeypatch.setattr(ps.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(sys, "argv", ["parity_smoke.py", *map(str, argv)])
        code = ps.main()
        out = capsys.readouterr().out.splitlines()
        assert code == 2 or out[-1] == ps.NOT_SEEN   # a pass must not read as more than it is
        return code, [line for line in out if line.startswith(("FAIL", "FATAL"))]
    return run


def expected(row):
    return float(row["expected_p_incorrect"])


def test_correct_servers_pass(smoke):
    """The machine the rows came from, and every other machine they were scored on."""
    assert smoke(expected) == (0, [])
    for i in range(len(committed_rows()[0]["harmless_p_incorrect"].split())):
        assert smoke(lambda row: float(row["harmless_p_incorrect"].split()[i])) == (0, [])


def test_one_judged_row_off_fails_and_an_unjudged_one_does_not(smoke):
    rows = committed_rows()
    for in_smoke, want in (("True", 1), ("False", 0)):
        off = next(r for r in rows if r["in_smoke_set"] == in_smoke and expected(r) > 0.5)
        code, fails = smoke(lambda row: expected(row) - (0.011 if row == off else 0))
        assert (code, len(fails)) == (want, want)


def test_the_response_checks_count(smoke):
    """A wrong revision or accuracy fails the run although every probability is right; so do errors and a downloaded
    image."""
    assert smoke(expected, lambda row, resp: {**resp, "validation_estimated_accuracy": abs(resp["validation_estimated_accuracy"] - 1e-4)})[0] == 1
    assert smoke(expected, lambda row, resp: {"error": "validation error"})[0] == 1
    assert smoke(expected, lambda row, resp: {**resp, "validator_revision": "0" * 40})[0] == 1
    assert smoke(expected, lambda row, resp: {**resp, "image_source": "download"})[0] == 1


def test_a_request_carries_the_whole_row(monkeypatch):
    """The committed pose, tilt and place reach /process; a pose that is unknown is left out, as the website does."""
    sent = []

    class Response(io.BytesIO):
        status = 200

    def urlopen(request, timeout):
        sent.append((dict(urllib.parse.parse_qsl(request.data.decode())), request.headers))
        return Response(b'{"a": 1}')
    monkeypatch.setattr(ps.urllib.request, "urlopen", urlopen)
    rows = {r["pose"]: r for r in committed_rows() if (r["point_id"], r["label_type"]) == ("P02", "obstacle")}
    for pose, angles in (("level", {}), ("pitch3", {"camera_pitch": "3.0"}),
                         ("pitch-5_roll1", {"camera_pitch": "-5.0", "camera_roll": "1.0"})):
        assert ps.call("http://x/process", "k", rows[pose], "parity", "pano", 5) == (200, {"a": 1})
        fields, headers = sent.pop()
        assert fields == {"label_type": "obstacle", "panorama_id": "pano", "city": "parity", "x": "0.25", "y": "0.6",
                          "tilt_beta": "0.95", **angles}
        assert headers["Authorization"] == "Bearer k"


def test_wrong_servers_fail(smoke):
    """What the committed rows must be able to see: a validator that always gives one answer, another type's validator,
    and a server that ignores the pose."""
    rows = committed_rows()
    p = {(r["point_id"], r["pose"], r["label_type"]): expected(r) for r in rows}
    types = sorted({r["label_type"] for r in rows})
    for t in types:
        for constant in (0.0, 0.991, 1.0):
            assert smoke(lambda row: constant if row["label_type"] == t else expected(row))[0] == 1, (t, constant)
        for other in types:
            if other != t:
                served = lambda row: p[(row["point_id"], row["pose"], other if row["label_type"] == t else row["label_type"])]
                assert smoke(served)[0] == 1, (t, other)
    assert smoke(lambda row: p[(row["point_id"], "level", row["label_type"])])[0] == 1


def test_maps_other_than_the_rows_stop_the_run(smoke, monkeypatch, tmp_path):
    """Exit 2 when a map was edited and the rows were not regenerated, even if the server follows the edited map; also
    when a map file or the whole folder is not there. --maps-dir '' skips the check."""
    maps = tmp_path / "maps"
    shutil.copytree(ps.DEFAULT_MAPS_DIR, maps)
    assert smoke(expected, argv=["--maps-dir", maps]) == (0, [])
    edited = {**MAPS["obstacle"], "incorrect": {"0.5": 0.1}}
    (maps / "obstacle.json").write_text(json.dumps(edited))
    monkeypatch.setitem(MAPS, "obstacle", edited)
    code, (fatal,) = smoke(expected, argv=["--maps-dir", maps])
    assert code == 2 and "(obstacle)" in fatal
    assert smoke(expected, argv=["--maps-dir", ""]) == (0, [])
    (maps / "obstacle.json").unlink()
    code, (fatal,) = smoke(expected, argv=["--maps-dir", maps])
    assert code == 2 and "(obstacle)" in fatal
    assert smoke(expected, argv=["--maps-dir", tmp_path / "typo"])[0] == 2


def test_a_sidecar_that_says_too_little_stops_the_run(smoke, tmp_path):
    """The sidecar holds the maps' hashes and the CPU type: without it, or without one hash, those checks can't run."""
    rows, sidecar = tmp_path / "rows.csv", tmp_path / "rows.provenance.json"
    shutil.copy(ps.DEFAULT_EXPECTED, rows)
    assert smoke(expected, argv=["--expected", rows])[0] == 2
    prov = ps.provenance_for(ps.DEFAULT_EXPECTED)
    sidecar.write_text(json.dumps(prov))
    assert smoke(expected, argv=["--expected", rows]) == (0, [])
    del prov["accuracy_mappings_sha256"]["obstacle"]
    sidecar.write_text(json.dumps(prov))
    code, (fatal,) = smoke(expected, argv=["--expected", rows])
    assert code == 2 and "(obstacle)" in fatal


def test_a_file_with_nothing_to_judge_fails(smoke, tmp_path):
    rows = tmp_path / "rows.csv"
    rows.write_text(open(ps.DEFAULT_EXPECTED).read().replace(",True,", ",False,"))
    (tmp_path / "rows.provenance.json").write_text(json.dumps(ps.provenance_for(ps.DEFAULT_EXPECTED)))
    assert smoke(expected, argv=["--expected", rows]) == (1, [])


def test_committed_rows_are_for_the_served_models_and_maps():
    """The parity file can't lag a model change again (issue #23): the committed rows and their sidecar are for exactly
    the revisions model_map.py pins and the maps in accuracy_mappings/, from a machine like the server, and every row is
    judged or not by build_expected.judged. When this fails after a model or map change, run regression/build_expected.py."""
    rows, prov = committed_rows(), ps.provenance_for(ps.DEFAULT_EXPECTED)
    assert ps.preflight(rows, prov, True, ps.DEFAULT_MAPS_DIR) == []   # True: this machine needn't be an x86_64 one
    assert prov["validator_revisions"] == {t: m["revision"] for t, m in model_map.MODEL_MAP["validator_models"].items()}
    assert (prov["generated_on"]["machine"], prov["generated_on"]["device"]) == ("x86_64", "cuda")
    assert prov["judged_if"] == {"max_spread": be.MAX_SPREAD, "min_crop_margin": be.MIN_CROP_MARGIN} == JUDGED_IF
    assert prov["generated_on"]["panorama_sha256"] == PANO_SHA256
    with open(be.POINTS, newline="") as f:
        points = {r["point_id"]: (float(r["x_norm"]), float(r["y_norm"])) for r in csv.DictReader(f)}
    assert {(r["point_id"], float(r["x"]), float(r["y"])) for r in rows} == {(pid, *xy) for pid, xy in points.items()}
    text = lambda angle: "" if angle is None else str(angle)
    cases = {(pid, pose, *map(text, angles), "0.95", t) for pid in points for t in MAPS
             for pose, angles in be.POSES.items() if pose != "roll1_only"}
    assert {(r["point_id"], r["pose"], r["camera_pitch"], r["camera_roll"], r["tilt_beta"], r["label_type"]) for r in rows} == cases
    assert len(rows) == len(cases) == ROWS
    assert sum(r["in_smoke_set"] == "True" for r in rows) == JUDGED
    for r in rows:
        verdict, p = r["expected_validation_result"], expected(r)
        assert verdict == ("incorrect" if p >= 0.5 else "correct")
        assert abs(float(r["expected_confidence"]) - max(p, 1 - p)) <= 2**-23   # two float32 steps
        assert float(r["expected_accuracy"]) == ps.lookup_accuracy(MAPS[r["label_type"]][verdict], float(r["expected_confidence"]))
        harmless = [float(q) for q in r["harmless_p_incorrect"].split()]
        assert len(harmless) == len(prov["runs"])   # the other runs, and the second WebP round trip
        assert r["in_smoke_set"] == str(be.judged(p, harmless, float(r["crop_half_unrounded"])))


def fake_run(device="cuda", p=0.3, webp2=0.3, depth=6100 / 200.5, **changes):
    """A train-worker index.json with one point, for the revisions model_map.py pins."""
    cases = {f"A__{pose}": {"point_id": "A", "pose": pose, "x_norm": 0.1, "y_norm": 0.6, "camera_pitch": pitch,
                            "camera_roll": roll, "depth_centre": depth, "crop_half_px": int(6100 / depth)}
             for pose, (pitch, roll) in be.POSES.items()}
    scores = {"probs_webp": [1 - p, p], "probs_webp2": [1 - webp2, webp2], "probs_raw": [0.6, 0.4]}
    return {"device": device, "pano_sha256": "p", "depth_checkpoint_sha256": "d",
            "versions": {"machine": "Linux x86_64", "torch": "2+cu126"}, "cases": cases,
            "models": {t: {"revision": m["revision"], "cases": {k: scores for k in cases}}
                       for t, m in model_map.MODEL_MAP["validator_models"].items()}, **changes}


def without_a_case(run):
    del run["cases"]["A__level"]
    return run


def other_pitch(run):
    run["cases"]["A__pitch3"]["camera_pitch"] = 4.0
    return run


def without_a_score(run):
    run["models"]["curbramp"]["cases"] = {}
    return run


def build(monkeypatch, tmp_path, runs, points="A,0.1,0.6"):
    """Runs the builder on `runs`, a list of (option, NAME=FOLDER, index.json or None), writing into tmp_path.
    Returns (the rows, the sidecar)."""
    monkeypatch.setattr(ps, "DEFAULT_EXPECTED", str(tmp_path / "rows.csv"))
    monkeypatch.setattr(be, "POINTS", str(tmp_path / "points.csv"))
    (tmp_path / "points.csv").write_text(f"point_id,x_norm,y_norm\n{points}\n")
    argv = ["build_expected.py", "--validator-ai-head", "abc"]
    for option, spec, run in runs:
        name, _, folder = spec.partition("=")
        if run:
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "index.json").write_text(json.dumps(run))
        argv += [option, f"{name}={tmp_path / folder}" if folder else spec]
    monkeypatch.setattr(sys, "argv", argv)
    be.main()
    with open(ps.DEFAULT_EXPECTED, newline="") as f:
        return list(csv.DictReader(f)), ps.provenance_for(ps.DEFAULT_EXPECTED)


def test_builder_writes_the_first_runs_rows(monkeypatch, tmp_path):
    """p comes from the first run's WebP crop, roll1_only is left out, and the other runs are listed in order. A CPU
    build of torch and another CUDA build are the same version."""
    rows, prov = build(monkeypatch, tmp_path, [
        ("--gpu", "A40=a", fake_run(p=0.3, webp2=0.3005)), ("--gpu", "P100=b", fake_run(p=0.301)),
        ("--cpu", "Xeon=c", fake_run("cpu", p=0.299, versions={"torch": "2+cpu", "machine": "Linux x86_64"}))])
    assert [r["pose"] for r in rows[::len(MAPS)]] == ["level", "pitch3", "pitch-5_roll1"]
    for r in rows:
        assert r["tilt_beta"] == "0.95"
        assert r["harmless_p_incorrect"] == "0.301 0.299 0.3005"      # the other runs in order, then the second round trip
        assert (r["expected_p_incorrect"], r["expected_confidence"], r["no_webp_p_incorrect"]) == ("0.3", "0.7", "0.4")
        assert (r["in_smoke_set"], r["crop_half_unrounded"]) == ("True", "200.500")
    assert [(r["name"], r["device"]) for r in prov["runs"]] == [("A40", "cuda"), ("P100", "cuda"), ("Xeon", "cpu")]
    assert (prov["generated_on"]["gpu"], prov["generated_on"]["device"]) == ("A40", "cuda")
    assert ps.preflight(rows, prov, True, ps.DEFAULT_MAPS_DIR) == []


@pytest.mark.parametrize("first, gpu, cpu, judged", [
    ({}, {}, {}, "True"),
    ({"webp2": 0.303}, {}, {}, "False"),              # a second WebP round trip moves p by more than 0.002
    ({}, {"p": 0.303}, {}, "False"),                  # another GPU does
    ({}, {}, {"p": 0.297}, "False"),                  # the CPU does
    ({"depth": 6100 / 200.95}, {}, {}, "False"),      # the crop is about to be one pixel larger
    ({"depth": 6100 / 200.05}, {}, {}, "False"),      # or smaller
    ({"depth": 6100 / 200.1}, {}, {}, "True"),        # exactly at the margin
])
def test_which_rows_the_builder_judges(monkeypatch, tmp_path, first, gpu, cpu, judged):
    rows, _ = build(monkeypatch, tmp_path, [("--gpu", "A=a", fake_run(**first)), ("--gpu", "B=b", fake_run(**gpu)),
                                            ("--cpu", "C=c", fake_run("cpu", **cpu))])
    assert {r["in_smoke_set"] for r in rows} == {judged}


def test_builder_looks_the_map_up_at_the_winning_classs_own_probability():
    """Near 1, 1 - p can be below the map's last step while p(correct) is on it, as float32 rounding does."""
    run, table = fake_run(), {"curbramp": {"correct": {"0.5": 0.1, "1.0": 0.9}}}
    run["models"]["curbramp"]["cases"]["A__level"] = {"probs_webp": [1.0, 2e-8], "probs_webp2": [1.0, 2e-8], "probs_raw": [0.9, 0.1]}
    row = be.expected_rows([run, run], table, {"curbramp": "r"})[0]
    assert (row["expected_p_incorrect"], row["expected_confidence"], row["expected_accuracy"]) == ("2e-08", "1.0", 0.9)


OLD_MODELS = {t: {**m, "revision": "old"} for t, m in fake_run()["models"].items()}


@pytest.mark.parametrize("runs, why", [
    ([("--gpu", "A=a", fake_run()), ("--cpu", "C=c", fake_run("cpu"))], "two GPU models"),
    ([("--gpu", "A=a", fake_run()), ("--gpu", "A=b", fake_run()), ("--cpu", "C=c", fake_run("cpu"))], "own name and folder"),
    ([("--gpu", "A=a", fake_run()), ("--gpu", "B=a", None), ("--cpu", "C=c", fake_run("cpu"))], "own name and folder"),
    ([("--gpu", "A=a", fake_run()), ("--gpu", "B=b", fake_run()), ("--cpu", "A=c", fake_run("cpu"))], "own name and folder"),
    ([("--gpu", "a", None), ("--gpu", "B=b", fake_run()), ("--cpu", "C=c", fake_run("cpu"))], "is not NAME=FOLDER"),
    ([("--gpu", "=a", fake_run()), ("--gpu", "B=b", fake_run()), ("--cpu", "C=c", fake_run("cpu"))], "is not NAME=FOLDER"),
    *[([("--gpu", "A=a", fake_run()), ("--gpu", "B=b", fake_run()), ("--cpu", "C=c", bad)], why) for bad, why in [
        (fake_run("cuda"), "ran on cuda"), (fake_run(None), "ran on None"),
        (fake_run("cpu", models=OLD_MODELS), "used revisions"),
        (fake_run("cpu", pano_sha256="other"), "differs from the first run in pano_sha256"),
        (fake_run("cpu", depth_checkpoint_sha256="e"), "differs from the first run in depth_checkpoint_sha256"),
        (fake_run("cpu", versions={"machine": "Linux x86_64", "torch": "3+cpu"}), "differs from the first run in versions"),
        (fake_run("cpu", versions={"machine": "Darwin arm64", "torch": "2"}), "differs from the first run in versions"),
        (without_a_case(fake_run("cpu")), "did not run"), (other_pitch(fake_run("cpu")), "did not run"),
        (without_a_score(fake_run("cpu")), "did not score")]],
])
def test_builder_refuses_runs_that_do_not_belong_together(monkeypatch, tmp_path, capsys, runs, why):
    """And leaves the files that are there alone."""
    (tmp_path / "rows.csv").write_text("old")
    with pytest.raises(SystemExit) as e:
        build(monkeypatch, tmp_path, runs)
    assert why in f"{e.value} {capsys.readouterr().err}"
    assert (tmp_path / "rows.csv").read_text() == "old" and not (tmp_path / "rows.provenance.json").exists()


def test_builder_refuses_runs_of_other_points(monkeypatch, tmp_path):
    runs = [("--gpu", "A=a", fake_run()), ("--gpu", "B=b", fake_run()), ("--cpu", "C=c", fake_run("cpu"))]
    with pytest.raises(SystemExit, match="did not run"):
        build(monkeypatch, tmp_path, runs, points="A,0.2,0.6")
