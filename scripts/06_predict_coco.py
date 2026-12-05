"""STEP 6 - (P4) Predictions on the unseen test images -> <TEAM_NAME>_predictions.json (COCO format).

By default it uses gt/test_annotations.coco.json = the official Roboflow COCO export of the test split
(image_id from Roboflow, category_id 1..12 because Roboflow puts the super-category at id 0).
IMPORTANT: still ask the organizers which test images and which COCO ids they use.
If they give (or Roboflow gives) a COCO annotation file of the test set (e.g. test/_annotations.coco.json),
pass it with --gt : image_id and category_id are then taken from it (matched by file name / class name),
and the script also computes mAP50-95 / recall with the official COCO tool.

Usage:
    python scripts/06_predict_coco.py --weights runs_train/phys_full_s0/weights/best.pt
    python scripts/06_predict_coco.py --weights best.pt --images data/raw/test/images --gt test/_annotations.coco.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from uw.labels import IMG_EXT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", default=str(C.RAW_DIR / "test" / "images"))
    default_gt = C.ROOT / "gt" / "test_annotations.coco.json"  # official Roboflow COCO export of the test split (v1)
    ap.add_argument("--gt", default=str(default_gt) if default_gt.exists() else None,
                    help="COCO ground-truth json of the test set (for ids + evaluation). Default: gt/test_annotations.coco.json")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / f"{C.TEAM_NAME}_predictions.json"))
    ap.add_argument("--conf", type=float, default=0.001, help="low threshold = best mAP")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=C.IMGSZ)
    a = ap.parse_args()

    from ultralytics import YOLO

    from uw.colorlayer import register

    register()  # models with the UW-CC colour layer

    model = YOLO(a.weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)

    gt = None
    if a.gt:
        gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
        fname2id = {Path(im["file_name"]).name: im["id"] for im in gt["images"]}
        cname2id = {c["name"]: c["id"] for c in gt["categories"]}
        cls2cat = {k: cname2id.get(v) for k, v in names.items()}
        missing = [v for k, v in names.items() if cls2cat[k] is None]
        if missing:
            print("WARNING: classes not found in GT categories:", missing)
    else:
        fname2id = {p.name: i for i, p in enumerate(imgs)}
        cls2cat = {k: k for k in names}
        (Path(a.out).parent / "image_id_map.json").write_text(json.dumps(fname2id, indent=1), encoding="utf-8")
        print("No --gt given: image_id = index in sorted file list (saved image_id_map.json), category_id = class index")

    dets, skipped = [], 0
    for r in model.predict([str(p) for p in imgs], conf=a.conf, imgsz=a.imgsz, device=a.device, stream=True,
                           verbose=False, max_det=300):
        name = Path(r.path).name
        if name not in fname2id:
            skipped += 1
            continue
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            cat = cls2cat.get(int(c))
            if cat is None:
                continue
            dets.append({"image_id": fname2id[name], "category_id": cat,
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                         "score": round(s, 5)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dets), encoding="utf-8")
    print(f"{len(dets)} detections on {len(imgs) - skipped} images -> {a.out}" +
          (f" ({skipped} images not in GT skipped)" if skipped else ""))

    if gt is not None:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        cg = COCO(a.gt)
        cd = cg.loadRes(a.out) if dets else None
        if cd:
            e = COCOeval(cg, cd, "bbox")
            e.evaluate()
            e.accumulate()
            e.summarize()
            print(f"\nCOCO test: mAP50-95={e.stats[0]:.4f}  mAP50={e.stats[1]:.4f}  recall(AR@100)={e.stats[8]:.4f}")


if __name__ == "__main__":
    main()
