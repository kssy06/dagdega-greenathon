"""STEP 11 - (P3) Robustness of EVERY trained model when the water gets worse than in the dataset.

The test set is already murky. The question UW-PhysAug answers is: what happens when the water is even more
turbid / deeper / darker (a real ROV changing site)? We build 2 harder copies of the test set ONCE (same degraded
images for every model = fair) and evaluate each main model (seed 0) with the official COCO tool.

Output: results/robustness_models.md / .csv  (mAP50-95 per condition, % kept vs as-filmed)

Usage:
    python scripts/11_robustness.py
"""

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402
from uw.labels import IMG_EXT  # noqa: E402

_spec = importlib.util.spec_from_file_location("rov", Path(__file__).with_name("10_rov_mission.py"))
rov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rov)

MODELS = ["baseline", "uwcc", "phys_full", "phys_uwcc", "phys_balance", "enh_preproc"]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from ultralytics import YOLO

    from uw.colorlayer import register
    from uw.watercolor import load

    register()
    colors = load(C.RESULTS_DIR / "p1" / "water_colors.json")
    gt = json.loads((C.ROOT / "gt" / "test_annotations.coco.json").read_text(encoding="utf-8"))
    fname2id = {Path(im["file_name"]).name: im["id"] for im in gt["images"]}
    cname2id = {c["name"]: c["id"] for c in gt["categories"]}
    imgs = sorted(p for p in (C.RAW_DIR / "test" / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    if a.limit:
        imgs = imgs[:a.limit]
    rov._EVAL_IDS.clear()
    rov._EVAL_IDS.update(fname2id[p.name] for p in imgs if p.name in fname2id)

    # 1) degraded copies, built once (seeded per image -> identical for every model)
    cache = C.DATA_DIR / "robust"
    sets = {}
    for cname, strength, light in rov.CONDITIONS:
        d = cache / cname
        d.mkdir(parents=True, exist_ok=True)
        scales = {}
        for k, p in enumerate(imgs):
            im, sc = rov.read(p)
            scales[p.name] = sc
            out = d / p.name
            if not out.exists():
                cv2.imwrite(str(out), rov.apply_condition(im, strength, light, 1000 + k, colors),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
        sets[cname] = (d, scales)
        print(f"[robust] {cname}: {len(imgs)} images ready")

    # 2) every finished main model (seed 0)
    rows = []
    for exp in MODELS:
        w = C.TRAIN_DIR / f"{exp}_s0" / "weights" / "best.pt"
        if not w.exists():
            continue
        model = YOLO(str(w))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        r = {"model": exp}
        for cname, (d, scales) in sets.items():
            if exp == "enh_preproc":  # needs its colour-correction filter first: not comparable here
                continue
            dets = []
            files = [d / p.name for p in imgs]
            for i in range(0, len(files), 16):
                batch = files[i:i + 16]
                for f, res in zip(batch, model.predict([str(x) for x in batch], conf=0.001, imgsz=C.IMGSZ,
                                                       device=a.device, verbose=False)):
                    sc = scales[f.name]
                    for (x1, y1, x2, y2), c, s in zip((res.boxes.xyxy / sc).tolist(), res.boxes.cls.tolist(),
                                                      res.boxes.conf.tolist()):
                        cat = cname2id.get(names[int(c)])
                        if cat is not None and f.name in fname2id:
                            dets.append({"image_id": fname2id[f.name], "category_id": cat, "score": round(s, 5),
                                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]})
            m, _, rec = rov.coco_eval(gt, dets)
            r[f"{cname}_mAP50_95"] = round(100 * m, 2)
            r[f"{cname}_recall"] = round(100 * rec, 2)
            print(f"[robust] {exp:12s} {cname:16s} mAP50-95={100 * m:.2f}  recall={100 * rec:.2f}")
        rows.append(r)

    import pandas as pd

    df = pd.DataFrame(rows)
    names_c = [c[0] for c in rov.CONDITIONS]
    for c in names_c[1:]:
        df[f"{c}_kept_%"] = (100 * df[f"{c}_mAP50_95"] / df[f"{names_c[0]}_mAP50_95"]).round(1)
    base = df[df.model == "baseline"]
    if len(base):
        for c in names_c:
            df[f"{c}_delta_vs_baseline"] = (df[f"{c}_mAP50_95"] - float(base[f"{c}_mAP50_95"].iloc[0])).round(2)
    df.to_csv(C.RESULTS_DIR / "robustness_models.csv", index=False)
    show = ["model"] + [f"{c}_mAP50_95" for c in names_c] + [f"{c}_kept_%" for c in names_c[1:]] + \
        ([f"{c}_delta_vs_baseline" for c in names_c] if len(base) else [])
    txt = ("# Robustness when the water gets worse (test images, official COCO mAP50-95 in points)\n\n"
           "as_filmed = test set as is; turbid = UW-PhysAug strength 1.0; deep_murky_dark = strength 1.8 + 40% "
           "less light. Same degraded images for every model (seeded).\n\n"
           + df[show].to_markdown(index=False) + "\n")
    (C.RESULTS_DIR / "robustness_models.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
