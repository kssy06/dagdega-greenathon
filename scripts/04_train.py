"""STEP 4 - Train ONE experiment with ONE seed, then evaluate it on valid and on the unseen test set.

Every run writes a small JSON in results/runs/<exp>_s<seed>.json with all parameters, versions and metrics
(-> reproducibility, ablation table, statistics). Weights are in runs_train/<exp>_s<seed>/weights/best.pt

Usage:
    python scripts/04_train.py --exp baseline --seed 0
    python scripts/04_train.py --exp phys_full --seed 1 --device 1
    python scripts/04_train.py --exp phys_full --seed 0 --online-p 0.3 --tag p03   # used by the agent for tuning
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def metrics_dict(m, names):
    box = m.box
    per_class = {names[i]: round(float(box.maps[i]), 4) for i in range(len(names))}
    return {"map50_95": round(float(box.map), 4), "map50": round(float(box.map50), 4),
            "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
            "per_class_map50_95": per_class, "speed_ms": {k: round(v, 3) for k, v in m.speed.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(C.EXPERIMENTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0", help="GPU id ('0', '1') or 'cpu'")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch", type=int, default=C.BATCH)
    ap.add_argument("--imgsz", type=int, default=C.IMGSZ)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    ap.add_argument("--online-p", type=float, default=None, help="override online UW-PhysAug probability")
    ap.add_argument("--tag", default="", help="extra name suffix (tuning runs)")
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of train (quick tests)")
    a = ap.parse_args()

    exp = C.EXPERIMENTS[a.exp]
    online_p = exp["online_p"] if a.online_p is None else a.online_p
    data_yaml = C.DATA_DIR / exp["data"] / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"{data_yaml} not found - run scripts/03_balance.py first")
    run_name = f"{a.exp}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")

    if online_p > 0:
        from uw.physaug import install
        from uw.watercolor import load

        colors = load(C.RESULTS_DIR / "p1" / "water_colors.json")
        install(online_p, colors)
        print(f"UW-PhysAug online augmentation ON (p={online_p}, "
              f"{0 if colors is None else len(colors)} real water colours from the train set)")

    import torch
    import ultralytics
    from ultralytics import YOLO

    model_path = exp["model"]
    if exp.get("uwcc"):
        from uw.colorlayer import build_checkpoint, register

        register()
        model_path = str(build_checkpoint(exp["model"], C.WEIGHTS_DIR))
        print(f"UW-CC water-colour layer ON ({model_path})")

    t0 = time.time()
    model = YOLO(model_path)
    model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                patience=C.PATIENCE, seed=a.seed, deterministic=True, device=a.device,
                project=str(C.TRAIN_DIR), name=run_name, exist_ok=True, plots=True, fraction=a.fraction)
    train_min = (time.time() - t0) / 60
    best = Path(model.trainer.best)
    epochs_done = int(getattr(model.trainer, "epoch", a.epochs - 1)) + 1

    m = YOLO(str(best))
    names = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
    common = dict(data=str(data_yaml), imgsz=a.imgsz, batch=16, device=a.device, plots=False,
                  project=str(C.TRAIN_DIR), exist_ok=True, verbose=False)
    val = m.val(split="val", name=run_name + "_eval_val", **common)
    test = m.val(split="test", name=run_name + "_eval_test", **common)
    _, n_params, _, gflops = m.info(verbose=True, imgsz=a.imgsz)

    rec = {
        "run": run_name, "exp": a.exp, "seed": a.seed, "model": exp["model"], "data": exp["data"],
        "uwcc": bool(exp.get("uwcc", False)),
        "online_physaug_p": online_p, "epochs": a.epochs, "epochs_done": epochs_done, "imgsz": a.imgsz,
        "batch": a.batch, "patience": C.PATIENCE, "fraction": a.fraction, "train_minutes": round(train_min, 1),
        "params": int(n_params), "gflops": round(float(gflops), 2),
        "weights": str(best), "weights_mb": round(best.stat().st_size / 1e6, 2),
        "val": metrics_dict(val, names), "test": metrics_dict(test, names),
        "versions": {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
                     "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
    }
    C.RUNS_JSON_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RUNS_JSON_DIR / f"{run_name}.json"
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n=== {run_name}: val mAP50-95={rec['val']['map50_95']}  TEST mAP50-95={rec['test']['map50_95']} "
          f"recall={rec['test']['recall']}  ({train_min:.0f} min)\nSaved {out}")


if __name__ == "__main__":
    main()
