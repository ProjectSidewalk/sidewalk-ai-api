"""
Deploy smoke test: /process on the parity panorama must reproduce the probabilities training's pipeline produced.

training's own code (sidewalk-validator-ai's analysis/serving_parity.py) scored one panorama (sidewalk-panorama-tools
samples/sample_pano.jpg) at the points of parity_points.csv in three poses, and regression/build_expected.py wrote the
validators' p(incorrect) for every case to parity_expected.csv. This script sends those rows to a running instance and
requires |p(incorrect) - expected_p_incorrect| <= --tolerance for every row with in_smoke_set true. The others are
reported but never fail: on them p moves by more than MAX_SPREAD between machines that are all correct, or the crop is
about to change by a pixel (`judged` in build_expected.py).
Every response is also parsed whole, the way the website's AiService parses it: a missing or mistyped field, a
training date not in MM-dd-yyyy or an image_source outside the website's enum fails the row (the website would log and
cast no vote). The served validator_revision and tagger_revision must be the ones model_map.py pins, and the served
validation_estimated_accuracy must equal this checkout's accuracy_mappings/<type>.json at the served confidence, so an
image built from another checkout fails.

One-time setup on the server: put the sample panorama in the pano cache the instance mounts, under a city named
`parity`, so the instance reads it like any cached pano:

    mkdir -p <SIDEWALK_SCRAPES_DIR>/parity/pa
    cp sidewalk-panorama-tools/samples/sample_pano.jpg <SIDEWALK_SCRAPES_DIR>/parity/pa/parityPano01.jpg

Then, with the dev instance up (`./docker_build.sh dev && ./docker_start.sh dev`):

    python3 regression/parity_smoke.py                       # dev on :60655
    python3 regression/parity_smoke.py --url http://127.0.0.1:60654/process   # prod

The instance must run API 1.2.3 or later: an older one doesn't return validation_map_score, so every row fails.
Uses only the standard library. The API key comes from SIDEWALK_AI_API_KEY or ~/.sidewalk-ai-api.env, as compare.py.

Run it on the server host (an SSH session on the machine that runs the container), not from a laptop: the ISA
preflight below compares the sidecar with the CPU of the machine running this script, and it is the server's CPU
that renders the crops.

The expected values are for the validator revisions and maps the CSV was generated with: parity_expected.provenance.json
beside it says which revisions, which maps, and on what machine and package versions. After a model-map change,
regenerate both with regression/build_expected.py (its docstring has the steps); the unit tests fail until then.
p(incorrect) is `validation_score` when `validation_result` is `incorrect`, else 1 - `validation_score`.

Before any request, three preflight checks can stop the run (exit 2). The CSV's validator_revision column must equal
the revision model_map.py pins for every label type (a stale CSV fails with one line instead of hundreds). The sidecar
parity_expected.provenance.json must hold the hash of this checkout's accuracy_mappings/<type>.json for every label type
in the rows. And it must say the rows were generated on this machine's CPU ISA, because opencv's INTER_CUBIC resize is
not bit-identical between arm64 and x86_64 (one level on 2.5-4.2% of crop values, up to 0.05 in p);
`--allow-other-arch` downgrades that one to a warning. A missing sidecar stops the run too.

What the judged rows can see. Tried on the real server (API 1.2.2, 2026-12-24): a correct one passes on all seven GPU
models tried (largest difference 0.003; 2080 Ti, RTX 6000, A40, A100, L40, L40S, H200). These all fail: a crop one pixel
too large or too small, a crop 5% too large, red and blue swapped in the crop or for the depth model, the pose ignored,
another resize filter for the panorama, WebP quality 80. So do another type's validator, one that always gives the same
answer, and any other revision or map. Another resize filter for the crop fails too, but on one row only (by 0.036).

What they cannot see: a passing run says nothing about these.
- The WebP round trip being skipped: one row notices, by 0.0124 against the limit of 0.01, so don't count on it. The
  scores it moves are the same ones that differ between correct machines. tests/test_app.py checks the step in the code.
- The torchvision image processor in place of the PIL one, or float16 weights: at most 0.003 on judged rows.
- A small loss of quality: nearly all judged rows are saturated (p(incorrect) below 0.01 or above 0.99).
- The taggers' tags and scores: only their revision is checked. regression/compare.py compares those with production.
- Another panorama size, the download from Google, and label types without rows here.

Exit status: 0 when every smoke-set row is within tolerance, every response parses, and no request errored;
1 otherwise; 2 when a preflight check fails.
"""

import argparse
import csv
import json
import os
import platform
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from compare import load_api_key  # noqa: E402
from sidewalk_ai_api.model_map import MODEL_MAP, accuracy_map_sha256  # noqa: E402  (plain data; no model code is imported)

DEFAULT_EXPECTED = os.path.join(HERE, "parity_expected.csv")
NOT_SEEN = ("Not visible to this test, even when it passes: a skipped WebP step, a small loss of quality, and the tags "
            "(only the tagger's revision is checked).")
RESULT_FIELDS = ["point_id", "pose", "label_type", "in_smoke_set", "expected_p_incorrect", "expected_accuracy", "status",
                 "served_p_incorrect", "abs_diff", "served_accuracy", "accuracy_diff", "verdict", "problems"]


def normalized_arch(machine=None):
    """'arm64' for arm64/aarch64, 'x86_64' for x86_64/AMD64, else the string itself (lower case)."""
    m = (platform.machine() if machine is None else machine).lower()
    return {"aarch64": "arm64", "arm64": "arm64", "amd64": "x86_64", "x86_64": "x86_64"}.get(m, m)


def provenance_for(expected_path):
    """The sidecar `<expected>.provenance.json` (how and where the expected values were generated), or None."""
    path = os.path.splitext(expected_path)[0] + ".provenance.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def preflight(rows, prov, allow_other_arch, maps_dir=None):
    """Checks that can fail before a single request is sent. Returns a list of fatal messages (and prints warnings).

    Run this on the server host, not from a laptop: the ISA check compares the sidecar with platform.machine() of
    the machine running this script, and it is the server's CPU that renders the crops.
    """
    fatal = []
    if "validator_revision" not in (rows[0] if rows else {}):
        fatal.append("parity_expected.csv has no validator_revision column: regenerate it (see the docstring)")
    expected_revs = {}
    for r in rows:
        expected_revs.setdefault(r["label_type"], set()).add((r.get("validator_revision") or "").strip())
    unknown = sorted(t for t in expected_revs if t not in MODEL_MAP["validator_models"])
    if unknown:
        fatal.append(f"parity_expected.csv has label_type(s) {unknown} that model_map.py does not serve "
                     f"(known: {sorted(MODEL_MAP['validator_models'])})")
    stale = {}
    for t, revs in sorted(expected_revs.items()):
        if t in unknown:
            continue
        pinned = MODEL_MAP["validator_models"][t]["revision"]
        if revs != {pinned}:   # a blank revision counts as stale: nothing says what the rows are for
            stale[t] = (sorted(r or "(blank)" for r in revs), pinned)
    if stale:
        detail = "; ".join(f"{t}: rows {', '.join(revs)} vs pinned {pinned}" for t, (revs, pinned) in stale.items())
        fatal.append(f"parity_expected.csv is for other validator revisions than model_map.py pins ({detail}): "
                     f"regenerate it for the pinned revisions (see the docstring) before trusting this test")
    prov = prov or {}
    if maps_dir:
        hashes, edited = prov.get("accuracy_mappings_sha256") or {}, []
        for t in sorted(set(expected_revs) - set(unknown)):   # by the rows' types: a hash the sidecar lacks is a mismatch
            path = os.path.join(maps_dir, f"{t}.json")
            if not os.path.isfile(path) or accuracy_map_sha256(path) != hashes.get(t):
                edited.append(t)
        if edited:
            fatal.append(f"nothing shows that the expected rows were made with the accuracy maps in {maps_dir} "
                         f"({', '.join(edited)}): a map was edited or is missing, or parity_expected.provenance.json is "
                         f"missing or lacks its hash. Restore it, or regenerate the rows (see the docstring)")
    gen = prov.get("generated_on") or {}
    versions = gen.get("versions") or {}
    if gen:
        print("expected values generated on: " + ", ".join(
            f"{k}={v}" for k, v in {**gen, **{n: versions.get(n) for n in ("cv2", "PIL")}}.items()
            if v and k in ("date", "platform", "cpu", "device", "gpu", "cv2", "PIL")))
    gen_arch = normalized_arch(gen.get("machine", "")) or "an unknown CPU"
    here = normalized_arch()
    if gen_arch != here:
        msg = (f"expected values were generated on {gen_arch}; this machine is {here}. opencv's INTER_CUBIC resize "
               f"differs across CPU ISAs (up to 0.05 in p), so "
               f"these rows cannot judge an {here} server: regenerate them on the server's ISA "
               f"(provenance 'regenerate' field)")
        if allow_other_arch:
            print("WARNING: " + msg)
        else:
            fatal.append(msg)
    return fatal


# What the website reads from a /process response (AiService.scala): a field missing, of the wrong type, a
# training_date not in MM-dd-yyyy or an image_source outside its enum makes its parse throw, and it then logs and
# casts no vote. So every response is checked whole, not just its probabilities.
WEBSITE_IMAGE_SOURCES = {"cache", "download"}
TAGGER_LABEL_TYPES = {"crosswalk", "curbramp", "obstacle", "surfaceproblem"}
DEFAULT_MAPS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "accuracy_mappings")


def lookup_accuracy(class_map, confidence):
    """The API's lookup: walk ascending thresholds, keep the highest one <= confidence (0 below the first)."""
    accuracy = 0
    for threshold, acc in class_map.items():
        if float(threshold) <= confidence:
            accuracy = acc
    return accuracy


def check_response(resp, label_type, maps=None):
    """Problems with a /process response that would make the website's parse fail or that show the wrong model or
    map is being served. Returns a list of strings, empty when the response is sound."""
    problems = []

    def need(name, types, ok=lambda v: True, why=""):
        """The field's value, or None after reporting that it is missing, of the wrong type or not ``ok``."""
        if name not in resp:
            problems.append(f"missing {name}")
            return None
        v = resp[name]
        if not isinstance(v, types) or isinstance(v, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
            problems.append(f"{name} is {type(v).__name__}, not {types}")
            return None
        if not ok(v):
            problems.append(f"{name} = {v!r}{': ' + why if why else ''}")
            return None
        return v

    def is_date(v):
        try:
            return bool(re.fullmatch(r"\d{2}-\d{2}-\d{4}", v)) and datetime.strptime(v, "%m-%d-%Y") is not None
        except ValueError:
            return False

    need("label_type", str, lambda v: v == label_type, f"expected {label_type}")
    need("api_version", str, lambda v: bool(v.strip()))
    need("image_source", str, lambda v: v in WEBSITE_IMAGE_SOURCES, f"not in the website's enum {sorted(WEBSITE_IMAGE_SOURCES)}")
    need("tilt_applied", bool)
    need("coord_frame", str, lambda v: v in ("level", "rig"))
    result = need("validation_result", str, lambda v: v in ("correct", "incorrect"))
    float64_score = need("validation_score", (int, float), lambda v: 0.0 <= v <= 1.0)
    score = need("validation_map_score", (int, float), lambda v: 0.0 <= v <= 1.0)   # what the API reads the map with
    accuracy = need("validation_estimated_accuracy", (int, float), lambda v: 0.0 <= v <= 1.0)
    # validation_map_score is the float32 softmax and validation_score the float64 one, so they are at most two float32
    # steps apart, and the float32 one is exactly 1.0 from a logit margin of ln(2**24) up. That second test catches a
    # server that rounds the float64 score instead, which reads the row below 1.0 for some of those labels. Its 1e-5
    # allows for float32 rounding the margin itself, which moved the switch by up to 8.5e-7 in 96 million samples.
    if float64_score is not None and score is not None:
        short_of_one = (1 - float64_score) / 2**-24
        if (abs(float64_score - score) > 2**-23 or (score == 1.0 and short_of_one > 1 + 1e-5)
                or (score < 1.0 and short_of_one < 1 - 1e-5)):
            problems.append(f"validation_map_score {score!r} is not the float32 softmax behind "
                            f"validation_score {float64_score!r}")
    need("validator_model_id", str, lambda v: v == f"sidewalk-validator-ai-{label_type}")
    need("validator_training_date", str, is_date, "not MM-dd-yyyy")
    need("validator_revision", str, lambda v: v == MODEL_MAP["validator_models"][label_type]["revision"], "not the pinned one")
    if label_type in TAGGER_LABEL_TYPES:
        need("tags", list)
        need("tags_not_present", list)
        need("tag_scores", dict, lambda v: all(isinstance(x, (int, float)) for x in v.values()), "non-numeric score")
        need("tagger_model_id", str)
        need("tagger_training_date", str, is_date, "not MM-dd-yyyy")
        need("tagger_revision", str, lambda v: v == MODEL_MAP["tagger_models"][label_type]["revision"], "not the pinned one")
    if maps and result in ("correct", "incorrect") and score is not None and accuracy is not None:
        want = lookup_accuracy(maps[label_type][result], score)
        if accuracy != want:
            problems.append(f"validation_estimated_accuracy {accuracy} but this checkout's map gives {want} at "
                            f"validation_map_score {score!r}: the instance serves a different "
                            f"accuracy_mappings/{label_type}.json or looked it up with another score")
    return problems


def p_incorrect(resp):
    """The served probability of the `incorrect` verdict, whichever verdict the model chose."""
    score = float(resp["validation_score"])
    return score if resp["validation_result"] == "incorrect" else 1.0 - score


def call(url, key, row, city, pano_id, timeout):
    """POSTs one expected row's request; returns (status, parsed JSON or None)."""
    fields = {"label_type": row["label_type"], "panorama_id": pano_id, "city": city, "x": row["x"], "y": row["y"],
              "tilt_beta": row["tilt_beta"]}
    for name in ("camera_pitch", "camera_roll"):
        if row.get(name, "") != "":
            fields[name] = row[name]
    req = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode(),
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    except Exception as e:
        return f"error: {e}", None
    try:
        return status, json.loads(body)
    except ValueError:
        return status, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--url", default="http://127.0.0.1:60655/process", help="the instance's /process URL")
    ap.add_argument("--expected", default=DEFAULT_EXPECTED, help="expected rows CSV (default: parity_expected.csv)")
    ap.add_argument("--tolerance", type=float, default=0.01, help="max |p(incorrect) - expected| (default 0.01)")
    ap.add_argument("--city", default="parity", help="cache folder the sample pano was put under (default parity)")
    ap.add_argument("--panorama-id", default="parityPano01")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--maps-dir", default=DEFAULT_MAPS_DIR,
                    help="this checkout's accuracy_mappings/, which the instance must reproduce exactly at the served "
                         "confidence (default: next to this script's repo; '' to skip)")
    ap.add_argument("--out", help="also write every row's served value and difference to this CSV")
    ap.add_argument("--allow-other-arch", action="store_true",
                    help="run even if the expected rows were generated on another CPU ISA (results are then only "
                         "indicative; a FAIL may be the ISA, not the server)")
    args = ap.parse_args()
    key = load_api_key()

    with open(args.expected, newline="") as f:
        rows = list(csv.DictReader(f))
    fatal = preflight(rows, provenance_for(args.expected), args.allow_other_arch, args.maps_dir)
    if fatal:
        for msg in fatal:
            print("FATAL: " + msg)
        return 2
    maps = None
    if args.maps_dir:
        maps = {t: json.load(open(os.path.join(args.maps_dir, f"{t}.json")))
                for t in {r["label_type"] for r in rows}}
    else:
        print("WARNING: no --maps-dir; the served map is not checked against this checkout")

    results, failures, errors, first_source = [], 0, 0, None
    for row in rows:
        in_smoke = row["in_smoke_set"].strip().lower() == "true"
        status, resp = call(args.url, key, row, args.city, args.panorama_id, args.timeout)
        rec = {"point_id": row["point_id"], "pose": row["pose"], "label_type": row["label_type"], "in_smoke_set": in_smoke,
               "expected_p_incorrect": row["expected_p_incorrect"], "expected_accuracy": row.get("expected_accuracy", ""),
               "status": status, "served_p_incorrect": "", "abs_diff": "", "served_accuracy": "", "accuracy_diff": "",
               "verdict": "", "problems": ""}
        tag = f"{row['point_id']} {row['pose']:5s} {row['label_type']:14s}"
        problems = [] if not isinstance(resp, dict) else check_response(resp, row["label_type"], maps)
        if status != 200 or not isinstance(resp, dict) or "validation_score" not in resp:
            errors += 1
            rec["verdict"] = "ERROR"
            detail = resp.get("error") if isinstance(resp, dict) else resp
            print(f"ERROR {tag} status {status}: {detail}")
        else:
            if first_source is None:
                first_source = resp.get("image_source")
            served = p_incorrect(resp)
            diff = abs(served - float(row["expected_p_incorrect"]))
            rec.update(served_p_incorrect=f"{served:.6f}", abs_diff=f"{diff:.6f}")
            acc_text = ""
            if row.get("expected_accuracy", "") != "" and isinstance(resp.get("validation_estimated_accuracy"), (int, float)):
                acc_diff = abs(float(resp["validation_estimated_accuracy"]) - float(row["expected_accuracy"]))
                rec.update(served_accuracy=f"{resp['validation_estimated_accuracy']:.4f}", accuracy_diff=f"{acc_diff:.4f}")
                acc_text = f" accuracy {float(row['expected_accuracy']):.4f} served {resp['validation_estimated_accuracy']:.4f}"
            if (in_smoke and not diff <= args.tolerance) or problems:   # a NaN fails
                failures += 1
                rec["verdict"] = "FAIL"
            else:
                rec["verdict"] = "ok" if in_smoke else "info"
            flag = "FAIL" if rec["verdict"] == "FAIL" else ("    " if in_smoke else "info")
            print(f"{flag} {tag} expected {float(row['expected_p_incorrect']):.4f} served {served:.4f} diff {diff:.4f}{acc_text}")
        for problem in problems:
            print(f"     {tag} {problem}")
        rec["problems"] = "; ".join(problems)
        results.append(rec)

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
            w.writeheader()
            w.writerows(results)

    smoke = [r for r in results if r["in_smoke_set"]]
    diffs = [float(r["abs_diff"]) for r in smoke if r["abs_diff"]]
    print(f"\n{len(smoke)} smoke-set rows of {len(results)}: {failures} failed (p over {args.tolerance}, a wrong revision or "
          f"map, or a response the website could not use), {errors} errors"
          + (f", max |diff| {max(diffs):.4f}" if diffs else ""))
    wrong_source = first_source and first_source != "cache"
    if wrong_source:
        print(f"WARNING: image_source was {first_source!r}, not 'cache': the sample pano is not in the cache under "
              f"city {args.city!r} and pano id {args.panorama_id!r}, so the served pixels are not the parity pano's.")
    print(NOT_SEEN)
    return 1 if failures or errors or not smoke or wrong_source else 0


if __name__ == "__main__":
    sys.exit(main())
