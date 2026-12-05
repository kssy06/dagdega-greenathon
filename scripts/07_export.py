"""STEP 7 - (P5) Export the final model for the iPhone + measure the accuracy lost by quantization + complexity.

Exports (in export/):
    model_fp32.pt / model_fp32.onnx      (deliverables .pt + .onnx)
    model_int8.onnx                      (INT8 ONNX -> lets us MEASURE the INT8 accuracy loss on Linux)
    model_fp16.mlpackage                 (CoreML FP16 for the iPhone Neural Engine)
    model_int8.mlpackage                 (CoreML INT8 weights, smaller)

Writes results/export.json and results/quantization.md (mAP50-95 on the test set for each precision).

Usage:
    python scripts/07_export.py --weights runs_train/phys_full_s0/weights/best.pt
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

EXP = C.ROOT / "export"


def size_mb(p: Path) -> float:
    p = Path(p)
    if p.is_dir():
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 2)
    return round(p.stat().st_size / 1e6, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(C.RAW_DIR / "data_abs.yaml"))  # original splits: INT8 calibration on train, eval on test
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-coreml", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO

    from uw.colorlayer import register

    register()  # models with the UW-CC colour layer

    EXP.mkdir(exist_ok=True)
    out = {"source_weights": a.weights, "exports": {}, "test_map50_95": {}, "errors": {}}

    def copy_as(name):
        dst = EXP / f"{name}.pt"
        shutil.copy2(a.weights, dst)
        return dst

    pt = copy_as("model_fp32")
    m = YOLO(str(pt))
    _, n_params, _, gflops = m.info(verbose=True, imgsz=C.IMGSZ)
    out["params"] = int(n_params)
    out["gflops_640"] = round(float(gflops), 2)
    out["macs_G_640"] = round(float(gflops) / 2, 2)  # 1 MAC = 2 FLOPs
    out["exports"]["pt"] = {"path": str(pt), "mb": size_mb(pt)}

    jobs = [("onnx_fp32", "model_fp32", dict(format="onnx", simplify=True)),
            ("onnx_int8", "model_int8", dict(format="onnx", quantize=8, data=a.data))]
    if not a.skip_coreml:
        jobs += [("coreml_fp16", "model_fp16", dict(format="coreml", quantize=16)),
                 ("coreml_int8", "model_int8_coreml", dict(format="coreml", quantize=8))]
    for key, base, kw in jobs:
        try:
            src = pt if base == "model_fp32" else copy_as(base)
            f = YOLO(str(src)).export(imgsz=C.IMGSZ, **kw)
            out["exports"][key] = {"path": str(f), "mb": size_mb(f)}
            print(f"OK {key}: {f} ({size_mb(f)} MB)")
        except Exception as e:  # keep going: one failing format must not kill the others
            out["errors"][key] = repr(e)[:400]
            print(f"FAILED {key}: {e}")

    # accuracy on the unseen test set for each precision we can run on Linux
    common = dict(data=a.data, split="test", imgsz=C.IMGSZ, batch=1, rect=False, plots=False, verbose=False,
                  project=str(C.TRAIN_DIR), name="export_eval", exist_ok=True)
    evals = [("pt_fp32", str(pt), dict(device=a.device, quantize=32)),
             ("pt_fp16", str(pt), dict(device=a.device, quantize=16))]
    for k in ("onnx_fp32", "onnx_int8"):
        if k in out["exports"]:
            evals.append((k, out["exports"][k]["path"], dict(device="cpu")))
    for key, path, kw in evals:
        try:
            r = YOLO(path, task="detect").val(**common, **kw)
            out["test_map50_95"][key] = round(float(r.box.map), 4)
            print(f"{key}: test mAP50-95 = {r.box.map:.4f}")
        except Exception as e:
            out["errors"]["val_" + key] = repr(e)[:400]
            print(f"FAILED val {key}: {e}")

    ref = out["test_map50_95"].get("pt_fp32")
    lines = ["# Accuracy kept after quantization (test set, mAP50-95)\n",
             "| Precision | mAP50-95 | loss vs FP32 (points) | model size (MB) |", "|---|---|---|---|"]
    sizes = {"pt_fp32": "pt", "pt_fp16": "coreml_fp16", "onnx_fp32": "onnx_fp32", "onnx_int8": "onnx_int8"}
    for k, v in out["test_map50_95"].items():
        loss = f"{(ref - v) * 100:+.2f}" if ref is not None else ""
        mb = out["exports"].get(sizes[k], {}).get("mb", "")
        lines.append(f"| {k} | {v:.4f} | {loss} | {mb} |")
    lines.append(f"\nParams: {out['params'] / 1e6:.2f} M — GFLOPs@640: {out['gflops_640']} — MACs: {out['macs_G_640']} G")
    lines.append("CoreML INT8 weights use the same 8-bit scheme; its accuracy can only be run on macOS/iPhone.")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "quantization.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.RESULTS_DIR / "export.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
