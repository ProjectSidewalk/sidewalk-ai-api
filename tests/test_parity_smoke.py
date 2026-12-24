"""regression/parity_smoke.py's checks, without a server: the response parser, the lookup, the preflight."""

import csv
import importlib
import json
import os
import sys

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


def good_response(label_type="curbramp", score=0.99995, result="correct"):
    resp = {"label_type": label_type, "api_version": "1.2.0", "image_source": "cache", "tilt_applied": False,
            "coord_frame": "level", "validation_result": result, "validation_score": score,
            "validation_estimated_accuracy": ps.lookup_accuracy(MAPS[label_type][result], score),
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
    ("label_type", "crosswalk", "expected curbramp"),
])
def test_bad_fields_are_reported(field, value, what):
    resp = good_response()
    resp[field] = value
    problems = ps.check_response(resp, "curbramp", MAPS)
    assert any(what in p for p in problems), problems


def test_missing_fields_are_reported():
    resp = good_response()
    del resp["tags"]
    del resp["validation_estimated_accuracy"]
    problems = ps.check_response(resp, "curbramp", MAPS)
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


def rows_for(revision, label_types=("curbramp", "crosswalk")):
    return [{"label_type": t, "validator_revision": revision} for t in label_types]


def test_staleness_check(monkeypatch, capsys):
    pinned = {t: "a" * 40 for t in MAPS}
    for t in pinned:
        monkeypatch.setitem(model_map.MODEL_MAP["validator_models"][t], "revision", pinned[t])
    assert ps.preflight(rows_for("a" * 40), None, False) == []
    fatal = ps.preflight(rows_for("b" * 40), None, False)
    assert len(fatal) == 1 and "rows " + "b" * 40 in fatal[0] and "pinned " + "a" * 40 in fatal[0]   # not truncated
    fatal = ps.preflight(rows_for(""), None, False)                  # blank revision is stale, not skipped
    assert len(fatal) == 1 and "(blank)" in fatal[0]
    fatal = ps.preflight([{"label_type": "curbramp"}], None, False)  # no column at all
    assert any("no validator_revision column" in f for f in fatal)
    fatal = ps.preflight(rows_for("a" * 40, ("curbramp", "signal")), None, False)
    assert len(fatal) == 1 and "label_type(s) ['signal']" in fatal[0]
    monkeypatch.setitem(model_map.MODEL_MAP["validator_models"]["curbramp"], "revision", model_map.PLACEHOLDER_REVISION)
    fatal = ps.preflight(rows_for("a" * 40, ("curbramp",)), None, False)
    assert len(fatal) == 1 and model_map.PLACEHOLDER_REVISION in fatal[0]
    assert "no parity_expected.provenance.json" in capsys.readouterr().out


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
    assert ps.preflight(rows, {"generated_on": {"machine": ""}}, False) == []
    assert "generated_on.machine is empty" in capsys.readouterr().out
    assert ps.preflight(rows, {"file": "x"}, False) == []
    assert "no generated_on block" in capsys.readouterr().out


def test_edited_maps_stop_the_run(tmp_path):
    """Rows made with other maps than this checkout holds are stale, even when the server follows the edited map."""
    for t in MAPS:
        (tmp_path / f"{t}.json").write_text(json.dumps(MAPS[t]))
    sha = {t: ps.accuracy_map_sha256(tmp_path / f"{t}.json") for t in MAPS}
    rows = committed_rows()
    assert ps.preflight(rows, {"accuracy_mappings_sha256": sha}, False, str(tmp_path)) == []
    (tmp_path / "obstacle.json").write_text("{}")
    fatal = ps.preflight(rows, {"accuracy_mappings_sha256": sha}, False, str(tmp_path))
    assert len(fatal) == 1 and "(obstacle)" in fatal[0]


def committed_rows():
    with open(ps.DEFAULT_EXPECTED, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def smoke(monkeypatch, capsys):
    """smoke(p_of) runs main() on the committed rows against a stand-in server whose p(incorrect) is p_of(row), and
    returns (exit code, FAIL lines). `change` edits each response."""
    def run(p_of, change=lambda row, resp: resp):
        def call(url, key, row, *_):
            p = p_of(row)
            return 200, change(row, good_response(row["label_type"], max(p, 1 - p), "incorrect" if p >= 0.5 else "correct"))
        monkeypatch.setattr(ps, "call", call)
        monkeypatch.setattr(ps, "load_api_key", lambda: "k")
        monkeypatch.setattr(ps.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(sys, "argv", ["parity_smoke.py"])
        code = ps.main()
        out = capsys.readouterr().out.splitlines()
        assert out[-1] == ps.NOT_SEEN   # a pass must not read as more than it is
        return code, [line for line in out if line.startswith("FAIL")]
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
    """A wrong revision fails the run although every probability is right; so do errors and a downloaded image."""
    assert smoke(expected, lambda row, resp: {"error": "validation error"})[0] == 1
    assert smoke(expected, lambda row, resp: {**resp, "validator_revision": "0" * 40})[0] == 1
    assert smoke(expected, lambda row, resp: {**resp, "image_source": "download"})[0] == 1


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


def test_committed_rows_are_for_the_served_models_and_maps():
    """The parity file can't lag a model change again (issue #23): the committed rows and their sidecar are for exactly
    the revisions model_map.py pins and the maps in accuracy_mappings/, from a machine like the server, and every row is
    judged or not by build_expected.judged. When this fails after a model or map change, run regression/build_expected.py."""
    rows, prov = committed_rows(), ps.provenance_for(ps.DEFAULT_EXPECTED)
    assert ps.preflight(rows, {**prov, "generated_on": {}}, False, ps.DEFAULT_MAPS_DIR) == []
    assert (prov["generated_on"]["machine"], prov["generated_on"]["device"]) == ("x86_64", "cuda")
    assert prov["judged_if"] == {"max_spread": be.MAX_SPREAD, "min_crop_margin": be.MIN_CROP_MARGIN} == JUDGED_IF
    assert prov["generated_on"]["panorama_sha256"] == PANO_SHA256
    with open(be.POINTS, newline="") as f:
        points = {r["point_id"]: (float(r["x_norm"]), float(r["y_norm"])) for r in csv.DictReader(f)}
    assert {r["point_id"]: (float(r["x"]), float(r["y"])) for r in rows} == points
    assert len(rows) == len(points) * 3 * len(MAPS) == ROWS
    assert sum(r["in_smoke_set"] == "True" for r in rows) == JUDGED
    for r in rows:
        verdict, p = r["expected_validation_result"], expected(r)
        assert verdict == ("incorrect" if p >= 0.5 else "correct")
        harmless = [float(q) for q in r["harmless_p_incorrect"].split()]
        assert len(harmless) == len(prov["runs"])   # the other runs, and the second WebP round trip
        assert r["in_smoke_set"] == str(be.judged(p, harmless, float(r["expected_crop_half_px"])))


def fake_run(device="cuda", **changes):
    """A train-worker index.json with one point in two poses."""
    scores = {"probs_webp": [0.7, 0.3], "probs_webp2": [0.7, 0.3], "probs_raw": [0.6, 0.4]}
    cases = {f"A__{pose}": {"point_id": "A", "pose": pose, "x_norm": 0.1, "y_norm": 0.6, "camera_pitch": None,
                            "camera_roll": roll, "depth_centre": 6100 / 200.5, "crop_half_px": 200}
             for pose, roll in (("level", None), ("roll1_only", 1.0))}
    return {"device": device, "pano_sha256": "p", "depth_checkpoint_sha256": "d", "versions": {"torch": "2+cu126"},
            "cases": cases, "models": {"curbramp": {"revision": "r", "cases": {k: scores for k in cases}}}, **changes}


def test_builder_rows():
    """p comes from the WebP crop, roll1_only is left out, and the accuracy is looked up at the winning class's own
    probability: here 1 - p is below the map's last step and p(correct) is on it (as float32 rounding does)."""
    run, table = fake_run(), {"curbramp": {"correct": {"0.5": 0.1, "1.0": 0.9}}}
    run["models"]["curbramp"]["cases"]["A__level"] = {"probs_webp": [1.0, 2e-8], "probs_webp2": [1.0, 2e-8], "probs_raw": [0.9, 0.1]}
    (row,) = be.expected_rows([run, run], table, {"curbramp": "r"})
    assert (row["pose"], row["expected_p_incorrect"], row["expected_accuracy"], row["in_smoke_set"]) == ("level", "2e-08", 0.9, True)
    assert row["no_webp_p_incorrect"] == "0.1"


@pytest.mark.parametrize("bad", [fake_run("cuda"), fake_run("cpu", pano_sha256="other"), fake_run(None),
                                 fake_run("cpu", versions={"torch": "3+cpu"}), fake_run("cpu", depth_checkpoint_sha256="e"),
                                 fake_run("cpu", models={"curbramp": {"revision": "old"}})])
def test_builder_refuses_runs_that_do_not_belong_together(bad):
    good, points = fake_run(), {"A": (0.1, 0.6)}
    be.check_runs({"g": ("cuda", good), "c": ("cpu", fake_run("cpu", versions={"torch": "2+cpu"}))}, {"curbramp": "r"}, points)
    with pytest.raises(SystemExit):
        be.check_runs({"g": ("cuda", good), "c": ("cpu", bad)}, {"curbramp": "r"}, points)
    with pytest.raises(SystemExit):
        be.check_runs({"g": ("cuda", good)}, {"curbramp": "r"}, {"A": (0.2, 0.6)})
