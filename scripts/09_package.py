"""STEP 9 - ONE command at the end: final report + final predictions + exports + ROV mission + deliverables zip.

What it does (each step keeps going even if an earlier optional step fails):
    1. agent report            -> results/ablation.md, summary.csv, per_class.md, pareto.png, best.json
    2. final predictions       -> results/Dagdega_predictions.json with the BEST deployable model (best.json)
    3. exports                 -> export/model_fp32.onnx, model_int8.onnx + results/quantization.md
    4. simulated ROV mission   -> results/rov/ (bonus +10)
    5. Dagdega_deliverables.zip (in the repo folder): predictions, models (.pt + .onnx, best AND baseline),
       results, training curves, code, requirements, docs (report template, pitch, agent workflow)

Usage (Windows, in the venv):
    python scripts/09_package.py
    python scripts/09_package.py --skip-rov          # faster
    python scripts/09_package.py --weights runs_train/baseline_s0/weights/best.pt   # force a model
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

S = C.ROOT / "scripts"
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass


def step(title, cmd):
    print(f"\n{'=' * 70}\n[package] {title}\n{'=' * 70}", flush=True)
    t0 = time.time()
    ok = subprocess.run([sys.executable, *map(str, cmd)]).returncode == 0
    print(f"[package] {title}: {'OK' if ok else 'FAILED (continuing)'} ({time.time() - t0:.0f} s)", flush=True)
    return ok


def add(z: zipfile.ZipFile, src: Path, arc: str):
    src = Path(src)
    if src.is_file():
        z.write(src, arc)
    elif src.is_dir():
        for f in sorted(src.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".cache"):
                z.write(f, f"{arc}/{f.relative_to(src).as_posix()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="force this model instead of results/best.json")
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-rov", action="store_true")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-robustness", action="store_true")
    a = ap.parse_args()
    status = {}

    status["report"] = step("1/5 agent report (ablation, seeds, Pareto, best model)", [S / "05_agent.py", "report"])

    weights, best_exp = a.weights, None
    if weights is None and (C.RESULTS_DIR / "best.json").exists():
        b = json.loads((C.RESULTS_DIR / "best.json").read_text(encoding="utf-8"))
        best_exp, weights = b["exp"], str(C.ROOT / b["weights"])
    if weights is None or not Path(weights).exists():
        weights, best_exp = str(C.TRAIN_DIR / "baseline_s0" / "weights" / "best.pt"), "baseline"
    best_exp = best_exp or Path(weights).parents[1].name
    print(f"\n[package] FINAL MODEL = {best_exp}: {weights}")

    status["predictions"] = step("2/5 final test predictions (COCO, official Roboflow ids)",
                                 [S / "06_predict_coco.py", "--weights", weights, "--device", a.device])
    if not a.skip_export:
        status["export"] = step("3/5 exports ONNX / INT8 + accuracy after quantization",
                                [S / "07_export.py", "--weights", weights, "--device", a.device, "--skip-coreml"])
    if not a.skip_rov:
        status["rov"] = step("4/5 simulated ROV mission (bonus)",
                             [S / "10_rov_mission.py", "--weights", weights, "--device", a.device])
    if not a.skip_robustness:
        status["robustness"] = step("robustness of every model in harder water (P3)",
                                    [S / "11_robustness.py", "--device", a.device])
    if (C.RESULTS_DIR / "phone").exists() and any((C.RESULTS_DIR / "phone").glob("*.csv")):
        status["phone"] = step("phone metrics", [S / "08_phone_metrics.py"])

    print(f"\n{'=' * 70}\n[package] 5/5 building the zip\n{'=' * 70}")
    out = C.ROOT / f"{C.TEAM_NAME}_deliverables.zip"
    base_pt = C.TRAIN_DIR / "baseline_s0" / "weights" / "best.pt"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        add(z, C.RESULTS_DIR / f"{C.TEAM_NAME}_predictions.json", f"{C.TEAM_NAME}_predictions.json")
        add(z, weights, f"models/best_{best_exp}.pt")
        if base_pt.exists() and Path(weights).resolve() != base_pt.resolve():
            add(z, base_pt, "models/baseline_best.pt")
        exp_dir = C.ROOT / "export"
        for f in ("model_fp32.onnx", "model_int8.onnx"):
            add(z, exp_dir / f, f"models/{f}")
        add(z, C.RESULTS_DIR, "results")
        for run in sorted(C.TRAIN_DIR.glob("*_s[0-9]")):  # training curves + confusion matrices (small files)
            for f in run.iterdir():
                if f.is_file() and f.suffix in (".png", ".csv", ".yaml", ".jpg") and f.stat().st_size < 3e6:
                    z.write(f, f"training_runs/{run.name}/{f.name}")
        for p in ("scripts", "uw", "docs", "gt"):
            add(z, C.ROOT / p, f"code/{p}")
        for f in ("config.py", "requirements.txt", "README.md", "kaggle_runner.ipynb"):
            add(z, C.ROOT / f, f"code/{f}")
        z.writestr("FINAL_MODEL.txt", f"final model: {best_exp}\nweights: {Path(weights).name}\n"
                                      f"steps: {json.dumps(status)}\n")
    print(f"[package] steps: {status}")
    if not (C.RESULTS_DIR / f"{C.TEAM_NAME}_predictions.json").exists():
        print("[package] WARNING: no predictions file! Run: python scripts/06_predict_coco.py --weights " + weights)
    print(f"[package] DONE -> {out} ({out.stat().st_size / 1e6:.1f} MB). Send this file to your teammate.")


if __name__ == "__main__":
    main()
