"""STEP 8 - (P5) Turn the iPhone 15 measurements into the numbers the jury wants.

You fill ONE small CSV per model in results/phone/ while measuring (see README, part "iPhone"):

    results/phone/<exp>.csv   with columns:
        t_s         time since start in seconds (0, 5, 10, ...)          -> throttling curve
        latency_ms  inference time per image shown by the app (ms)        -> p50 / p95
        fps         FPS shown by the app                                  -> FPS level
        watts       USB wattmeter reading at that moment (W)              -> power / energy
        temp_c      (optional) phone temperature if you have an IR thermometer

    results/phone/idle.csv   same columns but only 'watts' (app open, camera on, model NOT running / paused)

NO WATTMETER? Battery method (declared in the report). Fill results/phone/battery.csv:
        exp,duration_s,pct_start,pct_end
        idle,600,100,99
        phys_uwcc,1200,99,95
    (unplugged, brightness fixed, airplane mode). Power = %used x battery energy / duration.
    iPhone 15 battery: 3349 mAh x 3.877 V = 12.98 Wh = 46,740 J -> 1 % = 467 J.
    The per-model CSV then only needs t_s, latency_ms, fps (no watts column).

Output: results/phone/phone_summary.csv (+ printed table) and results/phone/throttling.png
The agent's Pareto curve automatically uses these numbers when the file exists.

Usage:
    python scripts/08_phone_metrics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

PH = C.RESULTS_DIR / "phone"
BATTERY_J = 3.349 * 3.877 * 3600  # iPhone 15 battery energy (J), ~46,740 J


def battery_watts():
    """exp -> average power (W) from results/phone/battery.csv (battery method)."""
    f = PH / "battery.csv"
    if not f.exists():
        return {}
    b = pd.read_csv(f)
    return {r.exp: (r.pct_start - r.pct_end) / 100 * BATTERY_J / r.duration_s for r in b.itertuples()}

# jury scale for "smartphone / single board computer"
FPS_LEVELS = [(10, 1, 6), (5, 2, 4), (2, 3, 2), (0, 4, 1)]  # (min fps, level, points)
P95_LEVELS = [(150, 4), (500, 2), (1e9, 1)]  # (max p95 ms, points)


def fps_points(fps):
    for lo, lvl, pts in FPS_LEVELS:
        if fps >= lo:
            return lvl, pts


def p95_points(p95):
    for hi, pts in P95_LEVELS:
        if p95 < hi:
            return pts


def main():
    PH.mkdir(parents=True, exist_ok=True)
    idle_w = np.nan
    bat = battery_watts()
    if (PH / "idle.csv").exists():
        idle_w = pd.read_csv(PH / "idle.csv")["watts"].median()
    elif "idle" in bat:
        idle_w = bat["idle"]
    rows = []
    plt.figure(figsize=(7, 4))
    for f in sorted(PH.glob("*.csv")):
        if f.stem in ("idle", "phone_summary", "battery"):
            continue
        d = pd.read_csv(f)
        lat = d["latency_ms"].dropna() if "latency_ms" in d else pd.Series(dtype=float)
        fps = d["fps"].dropna().median() if "fps" in d and d["fps"].notna().any() else 1000 / lat.median()
        w = d["watts"].dropna().median() if "watts" in d and d["watts"].notna().any() else bat.get(f.stem, np.nan)
        method = "wattmeter" if "watts" in d and d["watts"].notna().any() else ("battery" if f.stem in bat else "")
        dw = w - idle_w if not np.isnan(idle_w) else np.nan
        r = {"exp": f.stem, "energy_method": method, "n_samples": len(d), "fps": round(fps, 1),
             "p50_ms": round(lat.quantile(0.5), 1) if len(lat) else np.nan,
             "p95_ms": round(lat.quantile(0.95), 1) if len(lat) else np.nan,
             "power_w": round(w, 2), "idle_w": round(idle_w, 2), "model_power_w": round(dw, 2),
             "j_per_image": round(w / fps, 3) if not np.isnan(w) else np.nan,
             "j_per_image_model_only": round(dw / fps, 3) if not np.isnan(dw) else np.nan,
             "fps_per_w": round(fps / w, 2) if not np.isnan(w) else np.nan}
        if "t_s" in d and "fps" in d and len(d) >= 4:
            q = max(1, len(d) // 4)
            first, last = d["fps"].iloc[:q].mean(), d["fps"].iloc[-q:].mean()
            r["fps_drop_%_throttling"] = round(100 * (first - last) / first, 1)
            plt.plot(d["t_s"], d["fps"], label=f.stem)
        if "temp_c" in d and d["temp_c"].notna().any():
            r["temp_start_c"], r["temp_end_c"] = d["temp_c"].dropna().iloc[0], d["temp_c"].dropna().iloc[-1]
        r["fps_level"], r["fps_points"] = fps_points(fps)
        r["p95_points"] = p95_points(r["p95_ms"]) if not np.isnan(r["p95_ms"]) else np.nan
        rows.append(r)
    if not rows:
        print(f"No measurement CSV in {PH}. See the docstring for the format.")
        return
    plt.xlabel("time (s)")
    plt.ylabel("FPS on iPhone 15")
    plt.title("Thermal throttling check (FPS over a long run)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PH / "throttling.png", dpi=150)
    df = pd.DataFrame(rows)
    df.to_csv(PH / "phone_summary.csv", index=False)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
