# SmallTrash-Net — GREENATHON 1.0 (team Dagdega)

Underwater trash detection that is **robust to murky water** and **runs live on an iPhone 15**.

## The idea in 30 seconds

| | |
|---|---|
| **Model** | YOLO26n (family 2 of the brief: light, NMS-free, made for embedded devices) |
| **Contribution** | **UW-PhysAug**: physics-informed underwater augmentation. During training we create realistic "murkier water" versions of the photos using the underwater image formation model (red light absorbed first, blue/green haze from backscatter, scattering blur, weak ROV lighting, marine snow, noise). |
| **Why it is smart** | It only happens during training, so there's **zero extra cost on the phone**. Recent papers show physics-based augmentation helps underwater detection, while "cleaning" images first often hurts. |
| **Board** | iPhone 15 (smartphone category), CoreML FP16 on the Apple Neural Engine |

## Project map

```
config.py                    <- ALL settings (team name, epochs, experiments)
uw/physaug.py                <- our contribution (UW-PhysAug)
scripts/01_download.py       P1  download Roboflow dataset, fix labels
scripts/02_check_and_stats.py P1 leakage check (test must be unseen) + class stats + image quality
scripts/03_balance.py        P1  mandatory balancing (2 versions: classic copies / physics copies)
scripts/04_train.py              train 1 experiment x 1 seed, evaluate on valid + test, save JSON
scripts/05_agent.py          P3+P6 experiment agent: runs everything, ablation, mean±std, t-test, Pareto
scripts/06_predict_coco.py   P4  <TEAM>_predictions.json (COCO)
scripts/07_export.py         P5  ONNX / INT8 / CoreML + accuracy loss after quantization + FLOPs
scripts/08_phone_metrics.py  P5  iPhone numbers -> p50/p95, FPS level, W, J/image, FPS/W, throttling
kaggle_runner.ipynb              run everything on Kaggle (free GPU T4 x2)
results/                         all proofs for the report (small files, commit them)
```

## Step by step

### 0. Accounts (5 min, everyone)
- **Kaggle**: kaggle.com account, verify your phone number (needed for GPU + Internet).
- **Roboflow**: free account → Settings → API key. Open the dataset page and check it can be exported.
- **GitHub token** (repo owner): GitHub → Settings → Developer settings → Fine-grained token → this repo, *Contents: read*.

### 1. Kaggle (the training)
1. Kaggle → *Create* → *Notebook* → *File* → *Import notebook* → upload `kaggle_runner.ipynb`.
2. Right panel: **Accelerator = GPU T4 x2**, **Internet = On**.
3. *Add-ons → Secrets*: add `ROBOFLOW_API_KEY` and `GITHUB_TOKEN`.
4. Run the cells top to bottom:
   - **Level 0** (safety net): baseline + first predictions. **Upload `results/Dagdega_predictions.json` right away** (submission 1 of 5).
   - **Level 1**: contribution + 3 seeds on 2 GPUs in parallel → ablation table.
   - Final model → predictions (submission 2) + exports.
   - **Bonus**: YOLO11n / YOLOv12n in the same conditions.
5. Download `outputs.zip` (Output panel).

**Several accounts = more GPUs.** Each teammate can run part of the runs:
`python scripts/05_agent.py run --plan level1 --device 0 --shard 0/4` (account A GPU0), `--shard 1/4` (A GPU1),
`--shard 2/4` / `3/4` on account B. Then copy all `results/runs/*.json` into one folder and run
`python scripts/05_agent.py report`.

If one epoch takes > 2 min: set `EPOCHS = 40` in `config.py`. If "CUDA out of memory": `BATCH = 16`.

### 2. iPhone 15 (do it TONIGHT with the baseline model, don't wait for the final one)
- **Route A, no Mac:** install the free **Ultralytics YOLO** app from the App Store. Upload `best.pt` to the Ultralytics Platform and import it into the app (QR code / model list). Check that the class names shown are ours.
- **Route B, with a Mac:** open Ultralytics' open-source `yolo-ios-app` in Xcode, drop `export/model_fp16.mlpackage` into the project, run on the iPhone. Xcode's debug gauges also show RAM, energy and thermal state.
- **Demo for the pitch:** point the phone at test images shown on a laptop screen.

### 3. Measuring on the iPhone (P5, 30 points)
Same protocol for every model, input 640×640:
1. Charge the iPhone to **100%**, plug it into the charger **through the USB-C wattmeter**.
2. **Idle:** app open, model paused → write 3 wattmeter readings in `results/phone/idle.csv` (column `watts`).
3. **Run 10 minutes nonstop** on the same scene. Every 10 s write a line in `results/phone/<exp>.csv`:
   `t_s,latency_ms,fps,watts,temp_c` (read `ms` and `FPS` from the app screen; screen-record and read it back afterwards if that's easier).
4. `python scripts/08_phone_metrics.py` gives p50/p95, FPS level, W, J/image, FPS/W and the throttling curve.
   Then `python scripts/05_agent.py report` puts the phone numbers in the Pareto curve.

Jury scale (smartphone): FPS ≥10 = level 1 (6 pts) · p95 < 150 ms = 4 pts.

### 4. Final deliverables (one zip, Sunday 12:00)
- [ ] `Dagdega_predictions.json` (COCO, test set), uploaded to the team's Drive (max 5 submissions, the last one counts)
- [ ] model `.pt` + `.onnx` (+ `.mlpackage`) — `export/`
- [ ] code (this repo) + `requirements.txt` + versions/seeds (inside every `results/runs/*.json`)
- [ ] report PDF ≤ 10 pages
- [ ] agent workflow diagram (`docs/agent_workflow.md`)
- [ ] 3–5 seed results on the test set: `results/all_runs.csv`, `results/ablation.md`
- [ ] precision–latency–energy curve: `results/pareto.png`

## Ask the organizers
1. Which images form the **test set** the jury scores (the Roboflow `test` split?) and which **image_id / category_id**? If there is a COCO file, use `06_predict_coco.py --gt file.json`.
2. Do they lend a **USB-C wattmeter**? Otherwise buy one.
3. The link to the team's Google Drive folder.

## Reproducibility
Fixed seeds (0, 1, 2), `deterministic=True`, pinned `ultralytics==8.4.227`. Each run's JSON stores all parameters, library versions and the GPU.
External data: none by default (TrashCan 1.0 pre-training is optional and must be declared in the report).
