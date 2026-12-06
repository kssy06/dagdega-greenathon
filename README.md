# SmallTrash-Net — GREENATHON 1.0 (team Dagdega)

Underwater trash detection that is **robust to murky water** and **runs live on an iPhone 15**.

## The method in 30 seconds

| Piece | What it does | Cost on the phone |
|---|---|---|
| **Network** | YOLO, chosen by a short **pilot** among YOLO26n/s and YOLO11n/s (P2 justification) | — |
| **Data prep (P1)** | Leakage check · class balancing · **background crops** (rocks/sand with no trash, so the model learns what is NOT trash) · **water-colour analysis** of every train photo | 0 |
| **UW-PhysAug (P3)** | Training photos made "murkier" with the underwater image formation model (red absorbed first, haze, scattering blur, weak ROV light, marine snow). It uses **the real water colours measured in this dataset** 70% of the time. | 0 (training only) |
| **UW-CC (P3)** | A tiny first layer **inside the network** that measures each image's water colour and re-balances R/G/B (starts as a gray-world white balance, then learns). 12 parameters. | ~0 |
| **Tested alternative** | Classic colour correction of every image (red compensation + gray-world + CLAHE) | needs a filter the app can't run |

**Every idea is kept only if it improves the score on the validation images.** The agent picks the final model automatically (`results/best.json`).

## Project map

```
config.py                      <- ALL settings (team name, model, epochs, experiments, plans)
uw/physaug.py                  UW-PhysAug (physics-based augmentation)
uw/colorlayer.py               UW-CC (learned water-colour layer inside the network)
uw/watercolor.py               water-colour analysis of the train photos
uw/enhance.py                  classic colour correction (tested alternative)
scripts/01_download.py         P1  download Roboflow dataset, fix labels
scripts/02_check_and_stats.py  P1  leakage check, class stats, object sizes, image quality, background count
scripts/03_balance.py          P1  water colours, balancing, background crops, the datasets to compare
scripts/04_train.py                train 1 experiment x 1 seed, evaluate on valid + test, save a JSON
scripts/05_agent.py            P3+P6 the experiment agent: plans, runs, ablation, mean±std, t-test, Pareto, best model
scripts/06_predict_coco.py     P4  <TEAM>_predictions.json (COCO)
scripts/07_export.py           P5  ONNX / INT8 / CoreML + accuracy kept after quantization + params/FLOPs
scripts/08_phone_metrics.py    P5  iPhone numbers -> p50/p95, FPS level, W, J/image, FPS/W, throttling (wattmeter OR battery method)
scripts/09_package.py              ONE command at the end: report + final predictions + exports + ROV mission + deliverables zip
scripts/11_robustness.py       P3  every model evaluated in harder water (turbid, deep/dark): robustness table
scripts/10_rov_mission.py      BONUS simulated ROV mission on the real test videos (map, video, robustness per water condition)
docs/report_template.md            report template (French, follows the grid P1..P7)
docs/pitch.md                      5-minute pitch outline + likely jury questions
gt/test_annotations.coco.json      official Roboflow COCO export of the test split (ids used for the predictions)
kaggle_runner.ipynb                Person B: pilot + bonus on Kaggle (backup for everything)
results/                           all proofs for the report (small files, commit them)
```

## Who does what (team of 2)

| Person A — laptop (RTX 4060) | Person B — Kaggle + iPhone |
|---|---|
| Laptop setup → data → **Level 0** → **submission 1** | Kaggle notebook: **pilot** (choice of network) |
| **Level 1** + **seeds** overnight (same GPU = fair ablation) | Ultralytics Platform + iPhone: **test the import tonight** |
| Morning: final predictions + exports | Kaggle: **bonus** families + colour-correction alternative |
| | Wattmeter, measurements, report + pitch |

## Person A — laptop

### Setup (Windows, once, ~20 min)
Install **Python 3.12** (python.org, tick "Add to PATH") and **Git**. Then in PowerShell:
```bash
git clone -b claude/kind-carson-f28ybz https://github.com/kssy06/dagdega-greenathon.git
```
```bash
cd dagdega-greenathon
```
```bash
python -m venv venv
```
```bash
venv\Scripts\activate
```
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
```bash
pip install -r requirements.txt
```
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
It must print `True NVIDIA GeForce RTX 4060 ...`. Then save the Roboflow key, close and reopen PowerShell, and run `venv\Scripts\activate` again:
```bash
setx ROBOFLOW_API_KEY "your_key"
```
Windows settings → Power → **never sleep when plugged in**. Keep the laptop plugged in all night.

### Data (P1)
```bash
python scripts/01_download.py
```
```bash
python scripts/02_check_and_stats.py --fix
```
```bash
python scripts/03_balance.py
```
Look at `results/p1/`: `water_colors.png`, `physaug_examples.jpg`, `enhancement_examples.jpg`, `class_stats_after.png`.

### Level 0: baseline + first submission (safety net)
```bash
python scripts/05_agent.py run --plan level0 --device 0
```
```bash
python scripts/06_predict_coco.py --weights runs_train/baseline_s0/weights/best.pt
```
Upload `results/Dagdega_predictions.json` to the Drive (submission 1 of 5).
Watch the time per epoch: if it's > 90 s, set `EPOCHS = 40` in `config.py`. If "CUDA out of memory", set `BATCH = 8`.

If Person B's pilot finds a clearly better network (> +1.5 val points), set `MAIN_MODEL` in `config.py`, then rerun Level 0 with `--runs baseline:0` after deleting `results/runs/baseline_s0.json`.

### Level 1 + seeds (overnight, resumable: rerun the same line after any crash)
```bash
python scripts/05_agent.py run --plan level1 seeds --device 0
```
Level 1 = one run per idea (ablation). `seeds` then automatically adds seeds 1 and 2 for the baseline and for the best idea.

### Final (morning): ONE command
When the night runs are finished (or at 6:00: press Ctrl+C if `phys_full` is still running):
```bash
python scripts/09_package.py
```
It writes the report tables (`results/ablation.md`, `summary.csv`, `per_class.md`, `pareto.png`, `best.json`), the final
`results/Dagdega_predictions.json` with the best deployable model (chosen on validation), the ONNX/INT8 exports,
the simulated ROV mission (`results/rov/`) and **`Dagdega_deliverables.zip`** (send it to your teammate).
Add `--skip-rov` if short on time.

## Person B — Kaggle and iPhone

### Kaggle
Import `kaggle_runner.ipynb`, set **GPU T4 x2** + **Internet On**, add the secrets `ROBOFLOW_API_KEY` and `GITHUB_TOKEN`. Run the **pilot** first, then the **bonus**. Give the `results/runs/*.json` to Person A.

### iPhone 15, no Mac (test it TONIGHT)
1. App Store → **Ultralytics YOLO** (≥ 8.9.17).
2. platform.ultralytics.com → free account → *Models → Upload* `best.pt`.
3. Model page → export **Core ML** → click the **QR** button.
4. In the app: **QR button** (bottom toolbar) → scan → confirm. The model goes under **Custom** and works **offline**.
5. **Also test the colour-layer model tonight:** on the laptop run
   `python -c "from pathlib import Path; from uw.colorlayer import build_checkpoint; build_checkpoint('yolo26n.pt', Path('weights'))"`,
   then upload `weights/yolo26n-uwcc.pt` the same way. If the Platform or the app refuses it, add `"uwcc", "phys_uwcc"` to `NOT_DEPLOYABLE` in `config.py`.
6. Demo: point the camera at trash or at test images shown on a laptop screen.

### Measuring on the iPhone (P5)
**No wattmeter?** Battery method: fill `results/phone/battery.csv` with `exp,duration_s,pct_start,pct_end`
(an `idle` row: 10 min app open, model paused; one row per model: 20 min nonstop; phone unplugged, brightness fixed,
airplane mode). Power = % used × 46,740 J / duration. The per-model CSV then only needs `t_s,latency_ms,fps`.

Input 640×640, same protocol for every model:
1. Charge the iPhone to **100%**, plug it into the charger **through the USB-C wattmeter**.
2. **Idle:** app open, model paused → 3 readings in `results/phone/idle.csv` (column `watts`).
3. **10 minutes nonstop** on the same scene. Every 10 s write a line in `results/phone/<exp>.csv`:
   `t_s,latency_ms,fps,watts,temp_c` (read `ms` and `FPS` from the app; screen-recording and reading it back afterwards is easier).
4. `python scripts/08_phone_metrics.py`, then `python scripts/05_agent.py report` (adds the phone numbers to the Pareto curve).

Jury scale (smartphone): FPS ≥10 = level 1 (6 pts) · p95 < 150 ms = 4 pts.

## Final deliverables (one zip, Sunday 12:00)
- [ ] `Dagdega_predictions.json` (COCO, test set) on the Drive (max 5 submissions, the last one counts)
- [ ] model `.pt` + `.onnx` (`export/`)
- [ ] code (this repo) + `requirements.txt` + versions/seeds (in every `results/runs/*.json`)
- [ ] report PDF ≤ 10 pages
- [ ] agent workflow diagram (`docs/agent_workflow.md`)
- [ ] 3 seed results on the test set: `results/all_runs.csv`, `results/ablation.md`
- [ ] precision–latency–energy curve: `results/pareto.png`

## Ask the organizers
1. Which images form the **test set** (the Roboflow `test` split?) and which **image_id / category_id**? If there is a COCO file, use `06_predict_coco.py --gt file.json`.
2. Do they lend a **USB-C wattmeter**?
3. The Drive link.

## Reproducibility
Seeds 0/1/2, `deterministic=True`, pinned `ultralytics==8.4.227`, all data steps seeded (laptop and Kaggle build identical datasets).
Each run's JSON stores parameters, library versions and GPU. External data: none (only COCO-pretrained weights).
