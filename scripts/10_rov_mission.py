"""STEP 10 - (BONUS +10) Simulated ROV mission: the trained model "on board" a robot surveying the seabed.

Why it is close to a real experiment:
  * The test images are REAL ROV video frames never used for training. Their names keep the video and the
    frame number (e.g. Cam1_16_23_22_10_11_2020-mp4_00574), so we rebuild the real video sequences and the robot
    "flies" them in order, one survey lane per video (lawn-mower pattern).
  * The dive gets harder: phase 1 = water as filmed, phase 2 = more turbid (UW-PhysAug, strength 1.0),
    phase 3 = deep / murky / low light (strength 1.8 + darker). The conditions change gradually along the mission.
  * On-board compute is simulated in real time: the camera gives CAMERA_FPS frames per second and the model needs
    LATENCY ms per frame (the latency measured on the iPhone 15). Frames arriving while the model is busy are
    dropped, like on a real robot.
  * A simple IoU tracker merges the detections of the same object over consecutive frames -> unique objects found,
    with their position on the survey map (trash vs animals).
  * Robustness test: mAP50-95 / recall on ALL test images for each water condition (official COCO tool).

Outputs in results/rov/:
  mission_log.csv, objects_found.csv, mission_map.png, robustness.md/.csv, mission_summary.md, mission_video.mp4

Usage:
    python scripts/10_rov_mission.py --weights runs_train/phys_uwcc_s0/weights/best.pt
    python scripts/10_rov_mission.py --weights best.pt --latency-ms 25 --camera-fps 25 --video-frames 400
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402
from uw.labels import IMG_EXT  # noqa: E402

OUT = C.RESULTS_DIR / "rov"
TRASH = {"tire_rubber", "rope_fiber", "bottle_glass", "bottle_plastic", "can_metal", "net_plastic", "bag_plastic"}
CONDITIONS = [("as_filmed", 0.0, 1.0), ("turbid", 1.0, 1.0), ("deep_murky_dark", 1.8, 0.6)]  # name, strength, light
NAME_RE = re.compile(r"^(?P<video>.+?)[-_]mp4_(?P<frame>\d+)")


def video_and_frame(name: str):
    stem = name.split(".rf.")[0]
    m = NAME_RE.match(stem)
    if m:
        return m["video"], int(m["frame"])
    num = stem.split("_")[0]
    if num.isdigit():  # numbered stills (another survey): consecutive numbers, grouped in lanes of 200
        return f"survey_{int(num) // 200:03d}", int(num)
    return stem.rsplit("_", 1)[0], 0


MAX_SIDE = 1280  # frames are 1920x1080; the model sees 640 anyway -> degrade a smaller copy (3x faster)


def read(p):
    im = cv2.imread(str(p))
    sc = min(1.0, MAX_SIDE / max(im.shape[:2]))
    if sc < 1:
        im = cv2.resize(im, (round(im.shape[1] * sc), round(im.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    return im, sc


def apply_condition(img, strength, light, seed, colors):
    if strength <= 0:
        return img
    from uw.physaug import degrade

    out = degrade(img, np.random.default_rng(seed), strength=strength, colors=colors)
    if light < 1:
        out = np.clip(out.astype(np.float32) * light, 0, 255).astype(np.uint8)
    return out


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class Tracker:
    """Greedy IoU tracker per class: same object seen in consecutive processed frames = one track."""

    def __init__(self, iou_thr=0.3, max_gap=3):
        self.tracks, self.next_id, self.iou_thr, self.max_gap = {}, 0, iou_thr, max_gap
        self.finished = []

    def update(self, dets, step, pos):
        for tid, t in list(self.tracks.items()):  # close old tracks
            if step - t["last"] > self.max_gap:
                self.finished.append(self.tracks.pop(tid))
        for box, cls, conf in sorted(dets, key=lambda d: -d[2]):
            best, bi = None, self.iou_thr
            for tid, t in self.tracks.items():
                if t["cls"] == cls and t["last"] < step:
                    v = iou(box, t["box"])
                    if v > bi:
                        best, bi = tid, v
            if best is None:
                self.tracks[self.next_id] = {"id": self.next_id, "cls": cls, "box": box, "last": step, "hits": 1,
                                             "conf": conf, "first_pos": pos}
                self.next_id += 1
            else:
                t = self.tracks[best]
                t.update(box=box, last=step, hits=t["hits"] + 1, conf=max(t["conf"], conf))

    def close(self):
        self.finished += list(self.tracks.values())
        self.tracks = {}
        return self.finished


def coco_eval(gt, dets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not dets:
        return 0.0, 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = gt
        g.createIndex()
        d = g.loadRes(dets)
        e = COCOeval(g, d, "bbox")
        e.params.imgIds = sorted({x["image_id"] for x in dets} | {im["id"] for im in gt["images"]
                                                                  if im["id"] in _EVAL_IDS})
        e.evaluate()
        e.accumulate()
        e.summarize()
    return float(e.stats[0]), float(e.stats[1]), float(e.stats[8])


_EVAL_IDS: set = set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", default=str(C.RAW_DIR / "test" / "images"))
    ap.add_argument("--gt", default=str(C.ROOT / "gt" / "test_annotations.coco.json"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=C.IMGSZ)
    ap.add_argument("--conf", type=float, default=0.35, help="on-board decision threshold")
    ap.add_argument("--latency-ms", type=float, default=None, help="on-board latency (default: iPhone p50 or 30)")
    ap.add_argument("--camera-fps", type=float, default=25.0, help="the ROV cameras of the dataset film at 25 FPS")
    ap.add_argument("--video-frames", type=int, default=400, help="frames in the mission video (0 = no video)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (quick test)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    from uw.colorlayer import register
    from uw.watercolor import load

    register()
    model = YOLO(a.weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    colors = load(C.RESULTS_DIR / "p1" / "water_colors.json")

    latency = a.latency_ms
    ph = C.RESULTS_DIR / "phone" / "phone_summary.csv"
    if latency is None and ph.exists():
        import pandas as pd

        try:
            latency = float(pd.read_csv(ph)["p50_ms"].dropna().median())
        except Exception:
            latency = None
    latency = latency or 30.0

    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    seq = sorted(imgs, key=lambda p: video_and_frame(p.name))
    if a.limit:
        seq = seq[:a.limit]
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8")) if Path(a.gt).exists() else None
    fname2id = {Path(im["file_name"]).name: im["id"] for im in gt["images"]} if gt else {}
    cname2id = {c["name"]: c["id"] for c in gt["categories"]} if gt else {}
    gt_by_img = defaultdict(list)
    if gt:
        for an in gt["annotations"]:
            gt_by_img[an["image_id"]].append(an)
        id2cname = {c["id"]: c["name"] for c in gt["categories"]}

    # ------------------------------------------------ 1) robustness: every test image under every condition
    rob = []
    for cname, strength, light in CONDITIONS:
        dets = []
        for i in range(0, len(seq), 16):
            batch = seq[i:i + 16]
            loaded = [read(p) for p in batch]
            ims = [apply_condition(im, strength, light, 1000 + j + i, colors) for j, (im, _) in enumerate(loaded)]
            preds = model.predict(ims, conf=0.001, imgsz=a.imgsz, device=a.device, verbose=False)
            for p, (_, sc), r in zip(batch, loaded, preds):
                if p.name not in fname2id:
                    continue
                for (x1, y1, x2, y2), c, s in zip((r.boxes.xyxy / sc).tolist(), r.boxes.cls.tolist(),
                                                  r.boxes.conf.tolist()):
                    cat = cname2id.get(names[int(c)])
                    if cat is not None:
                        dets.append({"image_id": fname2id[p.name], "category_id": cat, "score": round(s, 5),
                                     "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]})
        if gt:
            _EVAL_IDS.clear()
            _EVAL_IDS.update(fname2id[p.name] for p in seq if p.name in fname2id)
            m, m50, rec = coco_eval(gt, dets)
            rob.append({"condition": cname, "physaug_strength": strength, "light": light,
                        "mAP50_95": round(m, 4), "mAP50": round(m50, 4), "recall_AR100": round(rec, 4)})
            print(f"[rov] robustness {cname}: mAP50-95={m:.4f} mAP50={m50:.4f} recall={rec:.4f}")
    if rob:
        import pandas as pd

        rdf = pd.DataFrame(rob)
        rdf.to_csv(OUT / "robustness.csv", index=False)
        ref = rdf.mAP50_95.iloc[0]
        rdf["kept_%"] = (100 * rdf.mAP50_95 / max(ref, 1e-9)).round(1)
        (OUT / "robustness.md").write_text(
            "# Robustness of the on-board model to harder water (all test images, official COCO tool)\n\n"
            + rdf.to_markdown(index=False) + "\n", encoding="utf-8")

    # ------------------------------------------------ 2) the mission, frame by frame, in real time
    n = len(seq)
    videos = []
    for p in seq:
        v = video_and_frame(p.name)[0]
        if not videos or videos[-1] != v:
            videos.append(v)
    lane_of = {v: i for i, v in enumerate(videos)}
    lane_pos = defaultdict(int)
    frame_dt = 1.0 / a.camera_fps
    busy_until, t = 0.0, 0.0
    tracker, rows, prev_video = Tracker(), [], None
    hit_gt = defaultdict(lambda: [0, 0])  # condition -> [GT boxes matched, GT boxes seen] on processed frames
    vw, n_vid = None, 0
    for k, p in enumerate(seq):
        video, frame = video_and_frame(p.name)
        if video != prev_video:  # new survey lane: the tracker forgets
            tracker.finished += list(tracker.tracks.values())
            tracker.tracks = {}
            prev_video = video
        prog = k / max(1, n - 1)  # dive progress -> conditions get harder gradually
        if prog < 1 / 3:
            cname, strength, light = "as_filmed", 0.0, 1.0
        elif prog < 2 / 3:
            cname, strength, light = "turbid", 3 * (prog - 1 / 3) * 1.0 + 0.3, 1.0
        else:
            cname, strength, light = "deep_murky_dark", 1.0 + 0.8 * 3 * (prog - 2 / 3), 1.0 - 0.4 * 3 * (prog - 2 / 3)
        lane = lane_of[video]
        x = lane_pos[video] * 0.5  # 0.5 m between frames along the lane
        lane_pos[video] += 1
        y = lane * 5.0  # 5 m between lanes
        depth = 6 + 18 * prog
        processed = t >= busy_until
        dets = []
        raw, sc = read(p)
        img = apply_condition(raw, strength, light, 7 + k, colors)
        if processed:
            busy_until = t + latency / 1000.0
            r = model.predict(img, conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
            for box, c, s in zip((r.boxes.xyxy / sc).tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                dets.append((box, names[int(c)], s))
            tracker.update(dets, k, (round(x, 1), round(y, 1), round(depth, 1)))
            if gt and p.name in fname2id:
                for an in gt_by_img[fname2id[p.name]]:
                    bx, by, bw, bh = an["bbox"]
                    g = (bx, by, bx + bw, by + bh)
                    hit_gt[cname][1] += 1
                    if any(d[1] == id2cname[an["category_id"]] and iou(d[0], g) >= 0.5 for d in dets):
                        hit_gt[cname][0] += 1
        n_trash = sum(d[1] in TRASH for d in dets)
        rows.append({"step": k, "t_s": round(t, 2), "video": video, "frame": frame, "lane": lane, "x_m": round(x, 1),
                     "y_m": y, "depth_m": round(depth, 1), "condition": cname, "physaug_strength": round(strength, 2),
                     "light": round(light, 2), "processed": int(processed), "n_detections": len(dets),
                     "n_trash": n_trash, "classes": ";".join(sorted({d[1] for d in dets}))})
        if a.video_frames and n_vid < a.video_frames:  # annotated mission video (HUD)
            v = img.copy()
            for box, c, s in dets:
                col = (0, 0, 255) if c in TRASH else (0, 200, 0)
                x1, y1, x2, y2 = (int(v * sc) for v in box)
                cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
                cv2.putText(v, f"{c} {s:.2f}", (x1, max(25, y1 - 6)), 0, 0.9, col, 2)
            v = cv2.resize(v, (960, int(960 * v.shape[0] / v.shape[1])))
            found = sum(1 for tr in tracker.finished + list(tracker.tracks.values()) if tr["cls"] in TRASH)
            hud = (f"SIM ROV | t={t:6.1f}s depth={depth:4.1f}m | water: {cname} | "
                   f"on-board {latency:.0f} ms ({'run' if processed else 'skip'}) | trash found: {found}")
            cv2.rectangle(v, (0, 0), (960, 34), (0, 0, 0), -1)
            cv2.putText(v, hud, (8, 23), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            if vw is None:
                vw = cv2.VideoWriter(str(OUT / "mission_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     a.camera_fps, (v.shape[1], v.shape[0]))
            vw.write(v)
            n_vid += 1
        t += frame_dt
    if vw is not None:
        vw.release()

    tracks = [tr for tr in tracker.close() if tr["hits"] >= 2 or tr["conf"] >= 0.6]  # confirmed objects
    import pandas as pd

    log = pd.DataFrame(rows)
    log.to_csv(OUT / "mission_log.csv", index=False)
    obj = pd.DataFrame([{"object_id": tr["id"], "class": tr["cls"], "type": "trash" if tr["cls"] in TRASH else "animal",
                         "x_m": tr["first_pos"][0], "y_m": tr["first_pos"][1], "depth_m": tr["first_pos"][2],
                         "frames_seen": tr["hits"], "max_conf": round(tr["conf"], 3)} for tr in tracks])
    obj.to_csv(OUT / "objects_found.csv", index=False)

    # map
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(log.x_m + log.lane * 0, log.y_m, color="#9bb", lw=1, zorder=1, label="ROV path (survey lanes)")
    if len(obj):
        for typ, mk, col in (("trash", "X", "#d62728"), ("animal", "o", "#2ca02c")):
            o = obj[obj.type == typ]
            ax.scatter(o.x_m, o.y_m, marker=mk, s=60, c=col, label=f"{typ} found ({len(o)})", zorder=3)
    ax.set_xlabel("distance along lane (m)")
    ax.set_ylabel("lane offset (m)")
    ax.set_title("Simulated ROV survey: unique objects detected on board (test videos, never seen in training)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "mission_map.png", dpi=150)
    plt.close()

    proc = log.processed.mean()
    lines = ["# Simulated ROV mission (bonus)", "",
             f"- Model: `{Path(a.weights).name}` on board, latency {latency:.0f} ms/frame, camera {a.camera_fps:.0f} FPS, "
             f"decision threshold {a.conf}",
             f"- Mission: {n} real ROV frames from {len(videos)} test videos (one survey lane each), "
             f"{log.t_s.max():.0f} s, depth 6 -> 24 m, water getting harder: as filmed -> turbid -> deep/murky/dark",
             f"- Frames processed on board: {100 * proc:.1f}% (others dropped because the model was busy)",
             f"- Unique objects found (IoU tracker): {int((obj.type == 'trash').sum()) if len(obj) else 0} trash, "
             f"{int((obj.type == 'animal').sum()) if len(obj) else 0} animals", ""]
    if len(obj):
        lines += ["## Trash found per class", "", obj[obj.type == "trash"]["class"].value_counts()
                  .rename_axis("class").reset_index(name="objects").to_markdown(index=False), ""]
    if hit_gt:
        lines += ["## Detection rate of the real objects during the mission (IoU >= 0.5, processed frames)", "",
                  "| water phase | GT boxes seen | detected | rate |", "|---|---|---|---|"]
        for c, (h, s) in hit_gt.items():
            lines.append(f"| {c} | {s} | {h} | {100 * h / max(1, s):.1f}% |")
        lines.append("")
    if rob:
        lines += ["## Robustness on all test images", "", (OUT / "robustness.md").read_text(encoding="utf-8")
                  .split("\n", 2)[2]]
    lines += ["Files: mission_log.csv (every frame), objects_found.csv, mission_map.png, mission_video.mp4"]
    (OUT / "mission_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
