"""STEP 5 - (P3 + P6) The experiment agent.

It launches the experiments, never re-runs what is already done (resumable), logs every parameter,
computes the metrics, builds the ablation table with mean +- std over seeds + statistical test,
and draws the accuracy-latency(-energy) Pareto curve. All automatically.

Usage:
    python scripts/05_agent.py run --plan level0                    # baseline seed 0
    python scripts/05_agent.py run --plan level1 --device 0 --shard 0/2   # Kaggle GPU 0 (in one cell)
    python scripts/05_agent.py run --plan level1 --device 1 --shard 1/2   # Kaggle GPU 1 (in another process)
    python scripts/05_agent.py run --runs phys_full:3 phys_full:4   # any exp:seed list
    python scripts/05_agent.py tune                                 # AutoML-lite: search online physaug p
    python scripts/05_agent.py report                               # tables + plots only

Outputs (results/):
    agent_log.csv, all_runs.csv, summary.csv, ablation.md, per_class.md, families.md, pareto.png, tuning.csv
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

for _s in (sys.stdout, sys.stderr):  # Windows consoles (cp1252) cannot print some symbols: never crash on them
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

R = C.RESULTS_DIR
TRAIN = Path(__file__).resolve().parent / "04_train.py"


# ------------------------------------------------------------------ running
def log(row: dict):
    R.mkdir(exist_ok=True)
    f = R / "agent_log.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(exp, seed, device, extra=(), tag=""):
    name = f"{exp}_s{seed}" + (f"_{tag}" if tag else "")
    if (C.RUNS_JSON_DIR / f"{name}.json").exists():
        print(f"[agent] skip {name} (already done)")
        return True
    cmd = [sys.executable, str(TRAIN), "--exp", exp, "--seed", str(seed), "--device", str(device), *extra]
    if tag:
        cmd += ["--tag", tag]
    print(f"[agent] {datetime.now():%H:%M:%S} start {name}: {' '.join(cmd)}")
    t0 = time.time()
    ok = subprocess.run(cmd).returncode == 0
    log({"time": datetime.now().isoformat(timespec="seconds"), "run": name, "exp": exp, "seed": seed,
         "device": device, "extra": " ".join(extra), "status": "ok" if ok else "FAILED",
         "minutes": round((time.time() - t0) / 60, 1)})
    print(f"[agent] {name} {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.0f} min")
    return ok


def plan_todo(p):
    """Runs of one plan. 'seeds' is decided at the moment it starts (needs the finished ablation)."""
    if p != "seeds":
        return list(C.PLANS[p])
    best = best_deployable(load_runs())
    if best is None:
        print("[agent] no finished ablation run yet -> run level0/level1 first")
        return []
    print(f"[agent] best experiment on validation = {best} -> extra seeds for it and the baseline")
    todo = []
    for sd in C.SEEDS_EXTRA:
        todo += [(C.BASELINE_EXP, sd)] + ([(best, sd)] if best != C.BASELINE_EXP else [])
    return todo


def cmd_run(a):
    stages = list(a.plan or [])  # plan names, each resolved when it starts
    if a.runs:
        stages.append([(e, int(s)) for e, s in (r.split(":") for r in a.runs)])
    extra = []
    if a.epochs:
        extra += ["--epochs", str(a.epochs)]
    if a.fraction:
        extra += ["--fraction", str(a.fraction)]
    if a.batch:
        extra += ["--batch", str(a.batch)]
    if a.imgsz:
        extra += ["--imgsz", str(a.imgsz)]
    for stage in stages:
        todo = plan_todo(stage) if isinstance(stage, str) else stage
        if a.shard:
            i, n = map(int, a.shard.split("/"))
            todo = todo[i::n]
        print(f"[agent] stage {stage if isinstance(stage, str) else 'runs'}: {len(todo)} runs on device {a.device}: {todo}")
        for e, s in todo:
            ex = list(extra)
            if e.startswith("pilot_") and not a.epochs:
                ex += ["--epochs", str(C.PILOT_EPOCHS)]  # pilot = short runs, only to choose the network
            run_one(e, s, a.device, ex)
            report(quiet=True)
    report()


def cmd_tune(a):
    """AutoML-lite: short runs with different online physaug probabilities, choose the best on VALIDATION."""
    epochs = a.epochs or max(10, C.EPOCHS // 3)
    for p in a.grid:
        run_one("phys_full", 0, a.device, ["--online-p", str(p), "--epochs", str(epochs)], tag=f"tune_p{p}")
    rows = []
    for p in a.grid:
        f = C.RUNS_JSON_DIR / f"phys_full_s0_tune_p{p}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"online_p": p, "epochs": epochs, "val_map50_95": d["val"]["map50_95"]})
    df = pd.DataFrame(rows).sort_values("val_map50_95", ascending=False)
    df.to_csv(R / "tuning.csv", index=False)
    print(df.to_string(index=False))
    if len(df):
        best = float(df.iloc[0].online_p)
        (R / "tuned.json").write_text(json.dumps({"phys_full_online_p": best}), encoding="utf-8")
        print(f"[agent] best online p on validation = {best}. Put it in config.py EXPERIMENTS['phys_full'] "
              f"if different from {C.EXPERIMENTS['phys_full']['online_p']}, BEFORE level1.")


# ------------------------------------------------------------------ reporting
def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(C.RUNS_JSON_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"run": d["run"], "exp": d["exp"], "seed": d["seed"], "model": d["model"], "data": d["data"],
                     "online_p": d["online_physaug_p"], "fraction": d.get("fraction", 1.0),
                     "tuning": "_tune_" in d["run"], "epochs_done": d["epochs_done"],
                     "test_map50_95": d["test"]["map50_95"], "test_map50": d["test"]["map50"],
                     "test_recall": d["test"]["recall"], "test_precision": d["test"]["precision"],
                     "val_map50_95": d["val"]["map50_95"], "params_M": d["params"] / 1e6, "gflops": d["gflops"],
                     "gpu_infer_ms": d["test"]["speed_ms"].get("inference", np.nan),
                     "train_min": d["train_minutes"], "gpu": d["versions"]["gpu"],
                     "_per_class": d["test"]["per_class_map50_95"]})
    return pd.DataFrame(rows)


def main_runs(df):
    if df.empty:
        return df
    return df[(~df.tuning) & (df.fraction >= 1.0) & (~df.exp.str.startswith("pilot_"))]


def best_deployable(df):
    """Best experiment on VALIDATION (seed-averaged) among those that can run in the iPhone app."""
    m = main_runs(df)
    m = m[~m.exp.isin(C.NOT_DEPLOYABLE)] if len(m) else m
    if m.empty:
        return None
    return m.groupby("exp").val_map50_95.mean().idxmax()


def pilot_report(df):
    """P2: justify the choice of network + size with short runs in identical conditions."""
    p = df[df.exp.str.startswith("pilot_")]
    if p.empty:
        return
    p = p.assign(min_per_epoch=(p.train_min / p.epochs_done).round(2)).sort_values("val_map50_95", ascending=False)
    cols = ["model", "epochs_done", "val_map50_95", "test_map50_95", "params_M", "gflops", "gpu_infer_ms",
            "min_per_epoch"]
    txt = ("# Pilot: choice of the network (short runs, same data, same settings)\n\n"
           + p[cols].round(4).to_markdown(index=False)
           + f"\n\nBest on VALIDATION: **{p.iloc[0].model}**. All candidates run far above 10 FPS on an iPhone 15 "
             "(nano/small models), so the choice is made on accuracy, and on training time if it is close.\n")
    (R / "pilot.md").write_text(txt, encoding="utf-8")


def ms(x):
    x = np.asarray(x, float) * 100  # in mAP points
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"


def welch_p(a, b):
    try:
        from scipy.stats import ttest_ind

        if len(a) > 1 and len(b) > 1:
            return float(ttest_ind(a, b, equal_var=False).pvalue)
    except Exception:
        pass
    return np.nan


def report(quiet=False):
    df = load_runs()
    if df.empty:
        print("[agent] no runs yet")
        return
    df.drop(columns="_per_class").to_csv(R / "all_runs.csv", index=False)
    pilot_report(df)
    main = main_runs(df)
    if main.empty:
        return
    g = main.groupby("exp")
    summ = g.agg(n_seeds=("seed", "count"), test_map50_95_mean=("test_map50_95", "mean"),
                 test_map50_95_std=("test_map50_95", "std"), test_map50_mean=("test_map50", "mean"),
                 test_recall_mean=("test_recall", "mean"), val_map50_95_mean=("val_map50_95", "mean"),
                 params_M=("params_M", "first"), gflops=("gflops", "first"),
                 gpu_infer_ms=("gpu_infer_ms", "median")).reset_index()
    summ.to_csv(R / "summary.csv", index=False)

    # ---- ablation table
    base = main[main.exp == C.BASELINE_EXP]
    order = ["baseline", "enh_preproc", "uwcc", "phys_balance", "phys_full", "phys_uwcc"]
    desc = {"baseline": f"{C.MAIN_MODEL.replace('.pt', '')}, balanced (classic aug copies), default training",
            "enh_preproc": "alternative tested: classic colour correction (red comp. + gray-world + CLAHE) on all images",
            "phys_balance": "+ UW-PhysAug for the balancing copies",
            "uwcc": "+ UW-CC learned water-colour layer (no physics aug)",
            "phys_full": "+ UW-PhysAug online during training (p from config)",
            "phys_uwcc": "+ UW-PhysAug (copies + online) + UW-CC water-colour layer (full method)"}
    lines = ["# Ablation (test set, unseen images) — values in mAP points, mean ± std over seeds\n",
             "| Config | What changes | seeds | mAP50-95 | Δ vs baseline | mAP50 | Δ mAP50 | Recall | p-value (Welch) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for e in order:
        s = main[main.exp == e]
        if s.empty:
            continue
        d95 = (s.test_map50_95.mean() - base.test_map50_95.mean()) * 100 if len(base) else np.nan
        d50 = (s.test_map50.mean() - base.test_map50.mean()) * 100 if len(base) else np.nan
        p = welch_p(s.test_map50_95, base.test_map50_95) if e != C.BASELINE_EXP else np.nan
        lines.append(f"| {e} | {desc[e]} | {len(s)} | {ms(s.test_map50_95)} | {d95:+.2f} | {ms(s.test_map50)} | "
                     f"{d50:+.2f} | {ms(s.test_recall)} | {'' if np.isnan(p) else f'{p:.3f}'} |")
    (R / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- per-class: baseline vs best experiment (checks 'no class degraded by > 1 point')
    best_exp = best_deployable(df) or C.BASELINE_EXP  # chosen on VALIDATION, deployable on the iPhone
    w = C.TRAIN_DIR / f"{best_exp}_s0" / "weights" / "best.pt"
    (R / "best.json").write_text(json.dumps({"exp": best_exp, "weights": str(w.relative_to(C.ROOT)).replace("\\", "/")}))
    pc = lambda e: pd.DataFrame(list(main[main.exp == e]._per_class)).mean() * 100  # noqa: E731
    if len(base):
        t = pd.DataFrame({"baseline": pc(C.BASELINE_EXP), best_exp: pc(best_exp)})
        t["delta"] = t[best_exp] - t["baseline"]
        (R / "per_class.md").write_text(f"# Per-class test mAP50-95 (points): baseline vs {best_exp}\n\n"
                                        + t.round(2).to_markdown() + "\n", encoding="utf-8")

    # ---- families (bonus)
    fam = summ.copy()
    fam["test mAP50-95"] = [ms(main[main.exp == e].test_map50_95) for e in fam.exp]
    fam[["exp", "n_seeds", "test mAP50-95", "test_recall_mean", "params_M", "gflops", "gpu_infer_ms"]].round(3) \
        .to_markdown(R / "families.md", index=False)

    # ---- Pareto: accuracy vs latency (phone measurements if available, else GPU) [+ energy]
    lat_col, lat_label, energy = "gpu_infer_ms", "GPU inference latency (ms/img, Kaggle)", None
    phone = R / "phone" / "phone_summary.csv"
    if phone.exists():
        ph = pd.read_csv(phone)
        summ = summ.merge(ph, on="exp", how="left")
        if summ["p50_ms"].notna().any():
            lat_col, lat_label = "p50_ms", "iPhone 15 latency p50 (ms/img)"
        if "j_per_image" in summ and summ["j_per_image"].notna().any():
            energy = "j_per_image"
    s2 = summ.dropna(subset=[lat_col])
    ncols = 2 if energy else 1
    fig, axs = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5))
    axs = np.atleast_1d(axs)
    for ax, xcol, xl in zip(axs, [lat_col, energy], [lat_label, "Energy (J/image)"]):
        if xcol is None:
            continue
        pts = s2.dropna(subset=[xcol]).sort_values(xcol)
        ax.errorbar(pts[xcol], pts.test_map50_95_mean * 100, yerr=pts.test_map50_95_std.fillna(0) * 100,
                    fmt="o", capsize=3)
        for _, r in pts.iterrows():
            ax.annotate(r.exp, (r[xcol], r.test_map50_95_mean * 100), fontsize=8, xytext=(4, 4),
                        textcoords="offset points")
        front, best = [], -1
        for _, r in pts.iterrows():
            if r.test_map50_95_mean > best:
                front.append(r)
                best = r.test_map50_95_mean
        if front:
            f = pd.DataFrame(front)
            ax.step(f[xcol], f.test_map50_95_mean * 100, where="post", color="tab:red", alpha=0.6,
                    label="Pareto front")
            ax.legend()
        ax.set_xlabel(xl)
        ax.set_ylabel("test mAP50-95 (points)")
        ax.grid(alpha=0.3)
    plt.suptitle("Accuracy vs latency" + (" vs energy" if energy else ""))
    plt.tight_layout()
    plt.savefig(R / "pareto.png", dpi=150)
    plt.close()
    if not quiet:
        print((R / "ablation.md").read_text(encoding="utf-8"))
        print(f"[agent] best experiment on validation: {best_exp}")
        print(f"[agent] reports written in {R}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", nargs="*", choices=list(C.PLANS))
    r.add_argument("--runs", nargs="*", help="exp:seed ...")
    r.add_argument("--device", default="0")
    r.add_argument("--shard", help="i/n : only every n-th run starting at i (split work across GPUs/accounts)")
    r.add_argument("--epochs", type=int)
    r.add_argument("--batch", type=int)
    r.add_argument("--fraction", type=float)
    r.add_argument("--imgsz", type=int, help="only for quick tests; keep 640 for real runs")
    t = sub.add_parser("tune")
    t.add_argument("--device", default="0")
    t.add_argument("--grid", nargs="*", type=float, default=[0.3, 0.5, 0.8])
    t.add_argument("--epochs", type=int)
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "tune": cmd_tune, "report": lambda _: report()}[a.cmd](a)
