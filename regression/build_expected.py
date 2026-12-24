"""
Writes regression/parity_expected.csv and its provenance sidecar from fresh runs of training's own pipeline, so that the
rows, the pinned validator revisions and the accuracy maps can't come from different models (issue #23).

The runs are sidewalk-validator-ai's `analysis/serving_parity.py train-worker`, in training's environment, on a machine
like the server (x86_64 with an NVIDIA GPU), once on the GPU and once on the CPU:

    train-worker --pano sample_pano.jpg --depth-checkpoint <vitb.pth> --api-dir <this checkout> --models \\
        --device cuda --out <gpu>
    CUDA_VISIBLE_DEVICES= train-worker ... --device cpu --out <cpu>

Then, from this repo's root (standard library only):

    python3 regression/build_expected.py --gpu <gpu> --cpu <cpu> --validator-ai-head <commit> --cpu-name "<model name>"

train-worker scores every model at the revision this checkout's model_map.py pins, and this script refuses a run at
other revisions. `pytest tests/test_parity_smoke.py` then checks the files against model_map.py and accuracy_mappings/.
"""

import argparse
import csv
import hashlib
import json
import os
from datetime import date

import parity_smoke as ps  # its directory is on sys.path when this file is run as a script

# A row is judged by the smoke test only if none of the harmless changes in `spread` moves its p(incorrect) by more.
MAX_SPREAD = 0.002


def spread(gpu, cpu):
    """How far one row's p(incorrect) moves under changes a correct server may show: rendering on the CPU, the numpy
    renderer, a crop one pixel larger, and skipping or repeating the WebP round trip. `gpu` and `cpu` are that row's
    scores in the two runs.

    Uncertain rows are that fragile: two GPU models render views that differ by one grey level in 0.1% of the pixels,
    and that alone moved one row by 0.14. Such rows can't tell a wrong server from a right one."""
    p = {k[len("probs_"):]: v[1] for k, v in gpu.items() if k.startswith("probs_")}
    return max(abs(p["webp"] - cpu["probs_webp"][1]), abs(p["raw"] - p["numpy_render"]),
               abs(p["raw"] - p["half_plus1"]), abs(p["webp"] - p["webp2"]), abs(p["webp"] - p["raw"]))


def expected_rows(gpu, cpu, maps, revisions, tilt_beta=0.95):
    """One row per point, pose and label type: the request, and what training's pipeline scores on the crop it saves."""
    rows = []
    for case, c in gpu["cases"].items():
        if c["pose"] == "roll1_only":   # a roll with no pitch: the two sides read it differently by design
            continue
        for label_type in revisions:
            scores = gpu["models"][label_type]["cases"][case]
            p = scores["probs_webp"][1]
            verdict = "incorrect" if p >= 0.5 else "correct"
            pose = {k: "" if c[k] is None else c[k] for k in ("camera_pitch", "camera_roll")}
            rows.append({
                "point_id": c["point_id"], "pose": c["pose"], "x": repr(float(c["x_norm"])), "y": repr(float(c["y_norm"])),
                **pose, "tilt_beta": tilt_beta, "label_type": label_type, "expected_crop_half_px": c["crop_half_px"],
                "in_smoke_set": spread(scores, cpu["models"][label_type]["cases"][case]) <= MAX_SPREAD,
                "expected_p_incorrect": repr(p), "expected_validation_result": verdict,
                "expected_accuracy": ps.lookup_accuracy(maps[label_type][verdict], max(p, 1 - p)),
                "validator_revision": revisions[label_type]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="train-worker's --out with --device cuda")
    ap.add_argument("--cpu", required=True, help="train-worker's --out with --device cpu")
    ap.add_argument("--validator-ai-head", required=True, help="the sidewalk-validator-ai commit that ran")
    ap.add_argument("--cpu-name", required=True, help="the CPU the --gpu run ran on (lscpu)")
    args = ap.parse_args()

    revisions = {t: m["revision"] for t, m in ps.MODEL_MAP["validator_models"].items()}
    runs, maps, map_hashes = [], {}, {}
    for folder, device in ((args.gpu, "cuda"), (args.cpu, "cpu")):
        with open(os.path.join(folder, "index.json")) as f:
            run = json.load(f)
        ran = {t: m["revision"] for t, m in run["models"].items()}
        if ran != revisions:
            raise SystemExit(f"{folder} used revisions {ran}, but model_map.py pins {revisions}")
        if run.get("device", "cpu") != device:
            raise SystemExit(f"{folder} ran on {run.get('device')}, not {device}")
        runs.append(run)
    for t in revisions:
        with open(os.path.join(ps.DEFAULT_MAPS_DIR, f"{t}.json"), "rb") as f:
            body = f.read()
        maps[t], map_hashes[t] = json.loads(body), hashlib.sha256(body).hexdigest()

    gpu = runs[0]
    rows = expected_rows(*runs, maps, revisions)
    with open(ps.DEFAULT_EXPECTED, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "file": "parity_expected.csv",
        "source": f"sidewalk-validator-ai {args.validator_ai_head} analysis/serving_parity.py train-worker, then this "
                  f"repo's regression/build_expected.py",
        "generated_on": {
            "date": date.today().isoformat(), "machine": gpu["versions"]["machine"].split()[-1], "cpu": args.cpu_name,
            "device": gpu["device"], "versions": gpu["versions"], "panorama_sha256": gpu["pano_sha256"],
            "depth_checkpoint_sha256": gpu["depth_checkpoint_sha256"]},
        "validator_revisions": revisions,
        "accuracy_mappings_sha256": map_hashes,
        "regenerate": "regression/build_expected.py (its docstring has the steps), on x86_64 with an NVIDIA GPU",
    }
    with open(os.path.splitext(ps.DEFAULT_EXPECTED)[0] + ".provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
        f.write("\n")
    print(f"wrote {len(rows)} rows, {sum(r['in_smoke_set'] for r in rows)} in the smoke set")


if __name__ == "__main__":
    main()
