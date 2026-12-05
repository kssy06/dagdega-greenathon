# Experiment agent workflow (P6)

`scripts/05_agent.py` is the "scientist agent": it plans, launches, logs, evaluates and reports experiments without a human in the loop.

```mermaid
flowchart TD
    A[config.py<br/>experiments + plans + seeds] --> B{agent: run}
    B -->|for each exp, seed<br/>skip if JSON exists| C[04_train.py<br/>train YOLO on balanced data<br/>+ UW-PhysAug if enabled]
    C --> D[evaluate best.pt<br/>valid + unseen test]
    D --> E[results/runs/exp_sSEED.json<br/>params, versions, GPU, metrics, per-class AP]
    E --> F[agent_log.csv]
    E --> G{agent: report}
    G --> H[summary.csv<br/>mean ± std over seeds]
    G --> I[ablation.md<br/>Δ vs baseline + Welch t-test]
    G --> J[per_class.md<br/>no class degraded?]
    G --> K[families.md<br/>bonus comparison]
    L[results/phone/*.csv<br/>iPhone FPS, latency, watts] --> M[08_phone_metrics.py] --> G
    G --> N[pareto.png<br/>accuracy - latency - energy]
    O{agent: tune<br/>AutoML-lite} -->|short runs, p in 0.3/0.5/0.8| C
    O --> P[tuning.csv: best p chosen on VALIDATION]
    Q{agent: pilot} -->|4 networks, 20 epochs| C
    Q --> S[pilot.md: network choice]
    G --> T[best.json: best DEPLOYABLE idea on validation]
    T --> U{agent: seeds} -->|seeds 1,2 for baseline + best| C
```

Rules the agent follows:
- The model is always chosen on the **validation** set. The test set is only used for reporting.
- Every run is resumable and idempotent, so it survives Kaggle disconnects.
- Work can be split across GPUs and accounts with `--shard i/n`.
