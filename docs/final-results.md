# Dagdega final results

SmallTrash-Net · GREENATHON 1.0 · ENSIT Tunis · 5–6 December 2026

## Model evaluation

The deployed YOLO26n baseline was selected on validation. The three-seed baseline averaged 58.72 ± 0.27 mAP50–95 points. The delivered COCO evaluation reports 0.581 mAP50–95, 0.839 mAP50 and 0.649 AR@100.

The combined UW-PhysAug and UW-CC variant scored 56.99 on the main ablation. In a separate robustness protocol, it gained 15.81 points in simulated turbid water and 23.23 points in simulated deep/dark water over the baseline. The combined variant retained 91.1% of its original score in simulated deep/dark conditions, compared with 49.5% for the baseline. Each contribution variant had one completed seed. Independent tests on difficult real dives remain future work.

## Offline iPhone 15 demo

The custom best_baseline model ran locally in the Ultralytics YOLO app with Airplane Mode on and Wi-Fi off. The Core ML export was configured for FP16, static 640 × 640 input and batch 1. Six screenshots showed 29.2–30.1 FPS and 11.1–11.8 ms of displayed processing time. The app displayed 30 FPS at both ends of a 20-minute run, with processing readings of 11.8 and 11.6 ms.

Battery charge dropped from 71% to 65% over 20 minutes of detection. Scaling nominal battery energy by the reported 84% battery health gives a rough whole-phone estimate of 1.96 W and 0.065 J per image at an assumed 30 FPS. The estimate includes the screen and camera. Per-frame p50/p95 latency, runtime RAM, temperature and deployed Core ML test-set accuracy remain unmeasured.

## ROV simulation and presentation

The computer simulation used 532 test images from 29 sequences and produced 226 estimated litter tracks. It processed all frames under the simulation assumptions of 25 FPS input and 30 ms processing per image.

- [HTML pitch deck](Dagdega_pitch_deck.html)
- [Demo video](Dagdega_demo_video.mp4)
- [Jury Q&A](Dagdega_jury_QA.html)
- [Experiment workflow](agent_workflow.md)
- [Ablation results](../results/ablation.md)
