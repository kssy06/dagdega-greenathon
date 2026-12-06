# Dagdega pitch — what to say (4 minutes)

Deck: `docs/Dagdega_pitch_deck.html` — **F** fullscreen · **→/←** or click · **N** shows these lines under the slide (rehearsal only) · **B** backup slides for jury questions · **Home** back to slide 1.

Total = 4 min 00 s (1 minute of safety inside the 5). **Koussay:** slides 1–4, 10 and 11. **Youssef:** slides 5–9.

Tip: say the numbers slowly; if you run late, skip slide 8 (agent) with one sentence.

## 1. Title — Koussay (12 s)

Hi, we are team Dagdega, I'm Koussay, this is Youssef. We detect trash on the sea floor, even in murky water, live on an iPhone with no internet.

## 2. The problem — Koussay (22 s)

Under water, red light dies first: after 5 metres only 6% of the red is left. Add turbidity and glare, and trash looks like rocks or animals. Goal: 7 trash classes, 5 animal classes, real time on a cheap ROV.

## 3. Data — Koussay (28 s)

5,323 images, 12 classes. The data was 7.5 times imbalanced; repeat-factor balancing brings it to 4.7, you can see the rare classes grow. Zero duplicates between train and test. And the real water is green and turbid, almost never blue.

## 4. Our method — Koussay (30 s)

Two ideas. UW-PhysAug creates harder water during training with the physics of light, using the water colours we measured: zero cost on the phone. UW-CC is a 12-parameter layer that corrects the water colour of each image inside the network. Youssef.

## 5. Results — Youssef (32 s)

As filmed, the baseline wins: 58.7 over 3 seeds, COCO 0.581, recall 0.649. But when the water gets worse, the baseline keeps only half its accuracy; ours keeps 91%: plus 15.8 in turbid water, plus 23.2 in deep dark water. Honest limit: minus 1.3 on clean images.

## 6. Live demo — Youssef (30 s)

Airplane mode: everything runs on the phone. Camera on test images it has never seen: boxes, about 30 FPS, about 11 milliseconds.

## 7. On board — Youssef (26 s)

30 FPS, level one. Every reading 11 to 11.8 milliseconds, far under 150. Still 30 FPS after 20 minutes. About 1.96 watts, 0.065 joules per image, a battery estimate. FP16 loses 0.2 points, INT8 loses 14, so we ship FP16.

## 8. Automation — Youssef (15 s)

An agent plans, trains, evaluates and compares every run, and picks the model on validation only. Everything is logged and reproducible.

## 9. Simulated mission — Youssef (18 s)

Bonus: a simulated ROV mission on the real test videos: 100% of frames in real time, 226 trash tracks.

## 10. Scalability — Koussay (15 s)

It scales. The same small model is exported for iPhone and for ONNX boards like Raspberry Pi or Jetson. For a new site, the agent retrains automatically. It works offline, so a whole fleet of cheap ROVs can map trash for clean-up divers.

## 11. Conclusion — Koussay (12 s)

Accurate, robust to murky water, fits in a phone. Next: real dives and a wattmeter. Thank you, questions are welcome.

---

# Jury questions — what to answer

## Golden rules
1. Listen to the whole question, repeat it in one sentence ("You are asking about … right?"), then answer.
2. Answer in 3 beats: **direct answer → number → why.**
3. Honesty wins. If we did not do something: "We did not measure that; it is a known limit, and the next step is …".
4. If a question is too technical, use one of these, then go back to a number you know:
   - "Good question. In short: … The full details are in the code and the report; we can show you."
   - "I don't want to give you a number I'm not sure of. What we measured exactly is …"
   - "We did not have time to try that in 24 hours, but it is exactly our next step."
5. Who answers: data and method (P1, P3) → **Koussay**. Results, phone, energy, agent (P4, P5, P6) → **Youssef**. If stuck: "Youssef / Koussay will complete."
6. Press **B** to open the backup slides (formulas, ablation, training setup, measurement method).

## Data (P1) — Koussay
- **How did you balance?** Repeat-factor sampling: images containing rare classes are repeated (max 2 extra copies, with augmentation). Rare classes are pushed to 40% of the most frequent class. Imbalance went from 7.5× to 4.7×. Not 1× because one image holds many objects: repeating an image with a bag also repeats the urchins in it.
- **Why not class weights in the loss?** Resampling is the simplest and most stable option with YOLO; the brief accepts both.
- **Is the test set really unseen?** Yes: 532 images, never used for training or validation, 0 duplicates. Honest limit: neighbouring frames of the same video can appear in different splits; it is written in the report.
- **External data (BePLi)?** Not used; we kept a clean method on the official data in 24 hours. It is a next step.
- **Underwater preprocessing?** We measured the water colour of 800 images (331 green, 287 turbid, 180 harbour, 2 blue) and used those colours in the physics augmentation, plus UW-CC inside the network.

## Method (P3) — Koussay
- **What exactly is UW-PhysAug?** The underwater image-formation model (Akkaynak & Treibitz, CVPR 2018): I = J·e^(−βd) + B·(1 − e^(−βd)). J clean image, d distance, β how fast each colour is absorbed (red first), B the colour of the water haze, taken from our measured water colours. Plus blur, marine snow, ROV lamp, noise. Boxes do not change. Training only: zero cost on the phone.
- **What exactly is UW-CC?** Layer 0 of the network: x' = x · sigmoid(W·mean_rgb + b), W 3×3 and b 3 → 12 parameters. Initialised as a gray-world white balance (the absorbed red gets more gain), then trained with the detector. Exported inside Core ML, adapts to each image.
- **Why not a restoration filter (CLAHE, dehazing)?** The phone app only runs the model, and a filter adds latency. Our correction is inside the network and almost free.
- **Why does your method lose 1.3–1.7 points on the test?** The test comes from the same videos, already murky; the baseline specialises in that exact water. Our method learns harder water: it gives up a little on normal water and gains +15.8 points in turbid and +23.2 in deep dark water. A real ROV changes site, so robustness matters.
- **The harder water is made with your own model — isn't that biased?** Fair point. Every model gets the same degraded images (fixed seed) and the official COCO evaluation. But yes, the simulation is close to our augmentation; we say it in the report. Next step: real dives.
- **Why only one seed for the variants?** Time: about one hour per training on a laptop. The baseline has 3 seeds (58.72 ± 0.27). The std is small (0.27), so a 1.7-point gap is much larger, but a full significance test needs more seeds for the variants.
- **What is original?** (1) Physics augmentation with water colours **measured from this dataset**, not random colours. (2) Colour correction **inside the network** with 12 parameters, exported to the phone. (3) A fair robustness test applied to every model.

## Results (P4) — Youssef
- **What is mAP50-95?** Average detection precision over 10 overlap thresholds (IoU 0.50 to 0.95); it rewards tight boxes. We have 0.581 COCO, and 0.839 at mAP50.
- **Why 58.72 and 0.581 are different?** 58.72 is the Ultralytics evaluation averaged over 3 seeds; 0.581 is the official COCO tool (pycocotools) on the submitted predictions file. Different tools, same model.
- **Recall?** COCO AR@100 = 0.649. Ultralytics recall is about 78% at its threshold. Different definitions.
- **Weakest class?** Fish, 22.6: small, moving, hiding. Best: tire 82.5 and plastic bag 79.6.
- **Why YOLO26n?** From the proposed families, built for edge devices, NMS-free (faster and simpler on a phone), only 2.5 M parameters. Our target was the phone, not the largest model.
- **Why not RF-DETR or D-FINE?** More accurate but much heavier; the brief itself says they need heavy optimisation for embedded. In 24 hours we chose a light model and spent the time on method. Comparing families is a next step.
- **Hyperparameters?** 640×640, 40 epochs, batch 16, patience 20, COCO-pretrained, seeds 0/1/2, Ultralytics 8.4.227. All in args.yaml per run.

## Phone and energy (P5) — Youssef
- **Does it really run on the phone?** Yes: Core ML FP16, airplane mode, you just saw it. 30 FPS, about 11 ms.
- **p50 and p95?** The app shows a live value, not a log. Every reading we recorded is between 11.0 and 11.8 ms, so p50 ≈ 11.4 ms and p95 under 12 ms, far below 150. We can measure again in front of you.
- **Energy without a wattmeter?** We had no USB wattmeter, so we estimated from the battery: 6% in 20 min × 12.98 Wh × 84% battery health ≈ 1.96 W for the whole phone (screen + camera + model), so ≈ 0.065 J per image and ≈ 15 FPS/W. We clearly call it an estimate.
- **RAM and temperature?** Not instrumented. What we know: model 5.4 MB, phone 6 GB RAM; after 20 minutes FPS stayed at 30, so no visible throttling.
- **Why not INT8?** Measured: INT8 loses 14.2 points on a nano model; FP16 loses only 0.2 and runs on the Neural Engine. So we ship FP16.
- **Complexity?** 6.06 GFLOPs (3.03 G MACs) at 640, 2.54 M parameters.
- **Why an iPhone and not a Raspberry Pi?** Same scoring category. The iPhone has a Neural Engine, low power and a camera: it can be the brain and the eye of a low-cost ROV.

## Agent (P6) — Youssef
- **What does the agent do?** A Python agent (05_agent.py) plans experiments, trains each one with each seed, evaluates on validation and test, logs parameters and versions to JSON, computes mean, std and a Welch t-test, builds the ablation table and the Pareto curve, and selects the best model **on validation only**.
- **Why not n8n?** The brief says "for example n8n". Python is reproducible and runs on Kaggle and the laptop without a server.
- **Does the Pareto include energy?** It is accuracy vs latency (GPU). Energy was measured on the phone for the final model only; honestly, not per variant.

## ROV mission (bonus) — Youssef
- **How was it simulated?** We rebuilt the original videos from the image names (29 sequences, 532 frames), 25 FPS camera, three phases: normal, turbid, deep and dark. We assumed 30 ms latency, which is slower than the 11 ms measured on the phone, so it is conservative. 100% of frames processed.
- **226 tracks means 226 objects?** No, 226 tracks from the IoU tracker; one object can produce more than one track. That is why we say tracks.

## Scalability — Koussay
- **Does it scale to other robots or boards?** The same 5.4 MB model is exported to Core ML (iPhone) and ONNX, which runs on Raspberry Pi, Jetson and Android. Honest: today we measured only the iPhone; ONNX runs on our PC.
- **And to a new sea / new site?** The agent retrains and re-selects automatically on new dives (about one hour per run on a laptop GPU). UW-PhysAug already prepares the model for harder water before we have that data.
- **And to many ROVs?** It runs offline, no cloud and no internet, so each ROV is independent. Each one logs detections and positions, like our mission map, which gives clean-up divers a map of where the trash is.
- **Cost?** A phone instead of a dedicated GPU board; one phone per ROV.
- **What would you need to deploy for real?** Real dives on new sites for validation, a waterproof phone housing, and a wattmeter measurement.

## Reproducibility (P7)
- **Can I reproduce it?** Yes: all code on GitHub and in the zip, requirements.txt with versions, args.yaml per training, fixed seeds, and one script (09_package.py) rebuilds predictions, exports and the zip.
