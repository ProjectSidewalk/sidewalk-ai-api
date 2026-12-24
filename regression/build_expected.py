"""
Writes regression/parity_expected.csv and its provenance sidecar from fresh runs of training's own pipeline, so that the
rows, the pinned validator revisions and the accuracy maps can't come from different models (issue #23).

The runs are sidewalk-validator-ai's `analysis/serving_parity.py train-worker`, in training's environment. Its --device
option is new in https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/149: use a checkout that has it. Run it
on x86_64 like the server, on at least two different NVIDIA GPU models and once on the CPU. The more machines, the
better the test knows what a correct server may answer:

    train-worker --pano sample_pano.jpg --depth-checkpoint <vitb.pth> --api-dir <this checkout> --models \\
        --points <this checkout>/regression/parity_points.csv --device cuda --out <folder>
    CUDA_VISIBLE_DEVICES= train-worker ... --device cpu --out <folder>

Then, from this repo's root (standard library only), with each run as "<GPU or CPU name>=<folder>":

    python3 regression/build_expected.py --validator-ai-head <commit> --cpu "Xeon Gold 6330=runs/cpu" \\
        --gpu "Tesla P100=runs/p100" --gpu "NVIDIA A40=runs/a40"

The first --gpu run gives the expected values; the others only say how far a correct machine may be from them.
train-worker scores every model at the revision this checkout's model_map.py pins, and this script refuses runs at
other revisions or with different inputs. `pytest tests/test_parity_smoke.py` then checks the files against model_map.py
and accuracy_mappings/. To try new points, edit parity_points.csv (docs in parity_smoke.py say what the points are for).
"""

import argparse
import csv
import hashlib
import json
import os
from datetime import date

import parity_smoke as ps  # its directory is on sys.path when this file is run as a script

POINTS = os.path.join(ps.HERE, "parity_points.csv")
# The two limits of judged(). Fixed before the correct server that tested the committed rows ran.
MAX_SPREAD = 0.002
MIN_CROP_MARGIN = 0.1


def judged(p, harmless_p, crop_half):
    """Whether the smoke test may hold a server to a row: no correct machine moves its p(incorrect) by more than
    MAX_SPREAD, and its crop is not about to change by a pixel.

    `harmless_p` holds the row's p(incorrect) on the other machines and after a second WebP round trip. Uncertain rows
    are fragile: two GPU models render views that differ by one grey level in 0.1% of the pixels, WebP amplifies that,
    and p moved by up to 0.4. `crop_half` is 6100 / depth before int(): GPUs differ in its second decimal, so a value
    next to a whole number can give another crop.

    >>> judged(0.9, [0.901, 0.899], 250.5), judged(0.9, [0.85], 250.5), judged(0.9, [0.9], 250.98)
    (True, False, False)
    """
    margin = abs(crop_half - round(crop_half))
    return all(abs(q - p) <= MAX_SPREAD for q in harmless_p) and margin >= MIN_CROP_MARGIN


def expected_rows(runs, maps, revisions, tilt_beta=0.95):
    """One row per point, pose and label type: the request, and what training's pipeline scores on the crop it saves
    (`runs[0]`), with what is needed to check `judged` and the test's power again later."""
    rows = []
    for case, c in runs[0]["cases"].items():
        if c["pose"] == "roll1_only":   # a roll with no pitch: the two sides read it differently by design
            continue
        for label_type in revisions:
            scores = [run["models"][label_type]["cases"][case] for run in runs]
            p_correct, p = scores[0]["probs_webp"]
            harmless = [s["probs_webp"][1] for s in scores[1:]] + [scores[0]["probs_webp2"][1]]
            crop_half = 6100 / c["depth_centre"]
            assert int(crop_half) == c["crop_half_px"], case
            verdict = "incorrect" if p >= 0.5 else "correct"
            pose = {k: "" if c[k] is None else c[k] for k in ("camera_pitch", "camera_roll")}
            rows.append({
                "point_id": c["point_id"], "pose": c["pose"], "x": repr(float(c["x_norm"])), "y": repr(float(c["y_norm"])),
                **pose, "tilt_beta": tilt_beta, "label_type": label_type, "expected_crop_half_px": f"{crop_half:.3f}",
                "in_smoke_set": judged(p, harmless, round(crop_half, 3)), "expected_p_incorrect": repr(p),
                "expected_validation_result": verdict,
                # the winning class's own probability, as the server looks it up: 1 - p can be a step lower near 1
                "expected_accuracy": ps.lookup_accuracy(maps[label_type][verdict], max(p_correct, p)),
                "harmless_p_incorrect": " ".join(repr(q) for q in harmless), "no_webp_p_incorrect": repr(scores[0]["probs_raw"][1]),
                "validator_revision": revisions[label_type]})
    return rows


def check_runs(runs, revisions, points):
    """SystemExit unless the runs ({name: (device, index.json)}) differ only in the machine."""
    first = next(iter(runs.values()))[1]
    for name, (device, run) in runs.items():
        ran = {t: m["revision"] for t, m in run["models"].items()}
        if ran != revisions:
            raise SystemExit(f"{name} used revisions {ran}, but model_map.py pins {revisions}")
        if run.get("device") != device:
            raise SystemExit(f"{name} says it ran on {run.get('device')}, not {device}")
        for key in ("pano_sha256", "depth_checkpoint_sha256", "versions"):
            # torch's build may differ (+cpu, +cu126), so compare the versions without it
            a, b = (json.dumps(r[key]).replace("+cpu", "").replace("+cu126", "") for r in (first, run))
            if a != b:
                raise SystemExit(f"{name} differs from the first run in {key}: {b}, not {a}")
        got = {c["point_id"]: (c["x_norm"], c["y_norm"]) for c in run["cases"].values()}
        if got != points:
            raise SystemExit(f"{name} did not run the points of {POINTS}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="append", required=True, metavar="NAME=FOLDER", help="a --device cuda run; repeat")
    ap.add_argument("--cpu", required=True, metavar="NAME=FOLDER", help="the --device cpu run")
    ap.add_argument("--validator-ai-head", required=True, help="the sidewalk-validator-ai commit that ran")
    args = ap.parse_args()
    if len(args.gpu) < 2:
        raise SystemExit("give runs on at least two GPU models: one says nothing about how far a correct GPU may be off")

    revisions = {t: m["revision"] for t, m in ps.MODEL_MAP["validator_models"].items()}
    with open(POINTS, newline="") as f:
        points = {r["point_id"]: (float(r["x_norm"]), float(r["y_norm"])) for r in csv.DictReader(f)}
    runs, hashes = {}, {}
    for device, spec in [("cuda", g) for g in args.gpu] + [("cpu", args.cpu)]:
        name, folder = spec.split("=", 1)
        with open(os.path.join(folder, "index.json"), "rb") as f:
            body = f.read()
        runs[name], hashes[name] = (device, json.loads(body)), hashlib.sha256(body).hexdigest()
    check_runs(runs, revisions, points)
    maps, map_hashes = {}, {}
    for t in revisions:
        path = os.path.join(ps.DEFAULT_MAPS_DIR, f"{t}.json")
        with open(path) as f:
            maps[t], map_hashes[t] = json.load(f), ps.accuracy_map_sha256(path)

    first_name, (_, first) = next(iter(runs.items()))
    rows = expected_rows([run for _, run in runs.values()], maps, revisions)
    provenance = {
        "file": "parity_expected.csv",
        "source": f"sidewalk-validator-ai {args.validator_ai_head} analysis/serving_parity.py train-worker, then this "
                  f"repo's regression/build_expected.py",
        "generated_on": {
            "date": date.today().isoformat(), "machine": first["versions"]["machine"].split()[-1], "gpu": first_name,
            "device": first["device"], "versions": first["versions"], "panorama_sha256": first["pano_sha256"],
            "depth_checkpoint_sha256": first["depth_checkpoint_sha256"]},
        # in the order of harmless_p_incorrect's values; its last value is the first run after a second WebP round trip
        "runs": [{"name": n, "device": d, "torch": r["versions"]["torch"], "index_sha256": hashes[n]}
                 for n, (d, r) in runs.items()],
        "judged_if": {"max_spread": MAX_SPREAD, "min_crop_margin": MIN_CROP_MARGIN},
        "validator_revisions": revisions,
        "accuracy_mappings_sha256": map_hashes,
        "regenerate": "regression/build_expected.py (its docstring has the steps), on x86_64 with NVIDIA GPUs",
    }
    text = json.dumps(provenance, indent=2) + "\n"   # everything is built before either file is opened
    with open(ps.DEFAULT_EXPECTED, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.splitext(ps.DEFAULT_EXPECTED)[0] + ".provenance.json", "w") as f:
        f.write(text)
    print(f"wrote {len(rows)} rows, {sum(r['in_smoke_set'] for r in rows)} in the smoke set")


if __name__ == "__main__":
    main()
