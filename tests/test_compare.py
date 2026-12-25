"""regression/compare.py's verdicts, without a server: what passes, and what --expect-tags-off excuses and does not."""
import copy
import importlib
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "regression"))
cmp = importlib.import_module("compare")

OLD = {"api_version": "1.2.6", "image_source": "cache", "label_type": "surfaceproblem",
       "tags": ["brick/cobblestone", "grass"], "tags_not_present": ["height difference"],
       "tag_scores": {"brick/cobblestone": 0.9, "grass": 0.95, "height difference": 0.001},
       "validation_result": "correct", "validation_score": 0.99, "validation_estimated_accuracy": 0.95}
NEW = {**OLD, "api_version": "1.2.8", "tags": ["brick/cobblestone"], "tags_not_present": []}
VALIDATOR_ONLY = {k: v for k, v in OLD.items() if not k.startswith("tag")}


def ok(resp):
    return 200, copy.deepcopy(resp), 1.0, {"tagger": 0.1}


def verdict(a, b, **kwargs):
    return cmp.compare(ok(a), ok(b), 1e-3, **kwargs)[0]


def test_without_the_flag_a_lost_suggestion_fails():
    assert verdict(OLD, OLD) == "same"
    assert verdict(OLD, NEW) == "FAIL"
    assert verdict(OLD, {**OLD, "tags": ["brick/cobblestone"]}) == "FAIL"
    assert verdict(OLD, {**OLD, "tags_not_present": []}) == "FAIL"


def test_without_the_flag_a_moved_score_is_only_drift():
    assert verdict(OLD, {**OLD, "tag_scores": {**OLD["tag_scores"], "grass": 0.94}}) == "DRIFT"


@pytest.mark.parametrize("a, b", [(OLD, NEW), (NEW, NEW), (VALIDATOR_ONLY, VALIDATOR_ONLY),
                                  ({**OLD, "tags": ["grass"]}, {**NEW, "tags": []}),
                                  (OLD, {**NEW, "validation_score": 0.9905})])  # inside the tolerance
def test_the_flag_passes_exactly_the_switch_off(a, b):
    assert verdict(a, b, expect_tags_off=True) == "same"


@pytest.mark.parametrize("change", [
    {"tags": []},                                                     # another tag lost
    {"tags": ["brick/cobblestone", "cracks"]},                        # a tag added
    {"tags": ["brick/cobblestone", "grass"]},                         # grass still suggested
    {"tags_not_present": ["height difference"]},                      # a removal still suggested
    {"tags_not_present": ["cracks"]},                                 # a new removal
    {"tags_not_present": None}, {"tags": None},                       # the field is gone
    {"tag_scores": {**OLD["tag_scores"], "grass": 0.94}},             # a tag score moved
    {"tag_scores": {**OLD["tag_scores"], "grass": float("nan")}},
    {"tag_scores": {"brick/cobblestone": 0.9, "height difference": 0.001}},  # grass is no longer scored
    {"validation_score": 0.98},
    {"validation_result": "incorrect"},
    {"validation_estimated_accuracy": 0.5},
])
def test_the_flag_excuses_nothing_else(change):
    b = {k: v for k, v in {**NEW, **change}.items() if v is not None}
    assert verdict(OLD, b, expect_tags_off=True) == "FAIL"


def test_the_flag_notices_a_field_that_went_missing_from_an_empty_list():
    b = {k: v for k, v in NEW.items() if k != "tags_not_present"}
    assert verdict({**OLD, "tags_not_present": []}, b, expect_tags_off=True) == "FAIL"


def test_the_flag_does_not_excuse_an_error():
    assert cmp.compare(ok(OLD), (500, None, 1.0, {}), 1e-3, expect_tags_off=True)[0] == "FAIL"


def test_compare_leaves_the_responses_alone():
    a, b = ok(OLD), ok(NEW)
    cmp.compare(a, b, 1e-3, expect_tags_off=True)
    assert a[1] == OLD and b[1] == NEW  # --out saves them


@pytest.mark.parametrize("flags, new, code", [([], OLD, 0), ([], NEW, 1), (["--expect-tags-off"], NEW, 0),
                                              (["--expect-tags-off"], {**NEW, "tags": []}, 1)])
def test_exit_status(monkeypatch, capsys, tmp_path, flags, new, code):
    labels = tmp_path / "labels.csv"
    labels.write_text("label_id,label_type,pano_id,city_id,x,y\n1,surfaceproblem,p,c,0.5,0.6\n")
    monkeypatch.setattr(cmp, "load_api_key", lambda: "k")
    monkeypatch.setattr(cmp, "download_check", lambda *a: 0)
    monkeypatch.setattr(cmp, "call", lambda url, *a, **k: ok(OLD if "60654" in url else new))
    monkeypatch.setattr(sys, "argv", ["compare.py", "--labels", str(labels), *flags])
    with pytest.raises(SystemExit) as e:
        cmp.main()
    assert e.value.code == code
    out = capsys.readouterr().out
    assert ("--expect-tags-off drops on 1 label(s)" in out) == (flags != [])
