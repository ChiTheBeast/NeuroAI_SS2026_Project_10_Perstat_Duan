# Training Loop — Implementation Summary

## What we built

A training loop that runs the same model under three conditions and compares them:

| Config | Output layer | Loss | Key |
|---|---|---|---|
| A | Spiking LIF | Cross-entropy | `spiking_ce` |
| B | Spiking LIF | Cross-entropy + IM-Loss | `spiking_im` |
| C | Non-spiking (linear) | Cross-entropy | `non_spiking_ce` |

Each condition runs with 3 random seeds. Results are averaged (mean ± std).

---

## Key design decisions

**Non-spiking output (`output_type` flag)**  
Both `TwoLayerSNN` and `RecurrentSNN` accept `output_type='spiking'` or `'non_spiking'`. When non-spiking, the output LIF layer is replaced by summing the raw `fc_out` current over all time steps, producing standard logits `[B, n_classes]`. Spiking output sums spike counts over T instead.

**Loss functions (`src/loss_functions.py`)**  
- `spiking_ce`: `CrossEntropy(Σ_t spikes, labels)`
- `spiking_im`: `CrossEntropy + λ · (1/L) · Σ(Ū − v_th)²`  — the IM penalty pushes the mean hidden membrane toward threshold, encouraging neurons to stay active
- `non_spiking_ce`: `CrossEntropy(logits, labels)`

Parameters: `λ=2.0`, `v_th=1.0` (from the original IM-Loss paper).

**Optimizer:** Adam, fixed `lr=1e-3`. No scheduler — avoids introducing extra confounds between conditions.

**Seeds:** 3 per condition. Fast to run, sufficient to estimate variance.

---

## Training loop structure (`src/train.py`)

```
run_experiment()
└── for each config:
    └── for each seed:
        ├── fresh model + optimizer
        ├── for each epoch:
        │   ├── train_one_epoch()   → avg loss, IM penalty, train acc
        │   └── evaluate()          → val loss, val acc
        ├── save best weights  →  results/best_{dataset}_{config}_seed{seed}.pt
        └── log convergence via ConvergenceSpeedTracker
→ merge into results/{dataset}_results.json  (accumulates, does not overwrite)
```

One bug fixed: each `run_experiment` call used to overwrite the JSON, so only the last config survived. Fixed by loading the existing file at the start and merging.

---

## Hyperparameters

| | Randman | SHD |
|---|---|---|
| Hidden size | 256 | 128 |
| Epochs | 30 | 50 |
| Batch size | 32 | 32 |
| Learning rate | 1e-3 | 1e-3 |
| τ decay | 0.8 | 0.9 |
| λ (IM weight) | 2.0 | 2.0 |
| Seeds | 3 | 3 |

Convergence targets (for `ConvergenceSpeedTracker`): **75%** Randman, **60%** SHD — conservative baselines from Zenke et al. and Cramer et al. 2020.

---

## Outputs

- `results/{dataset}_results.json` — full history (loss, accuracy, IM penalty) per config per seed
- `results/best_*.pt` — best model weights
- `results/plots/` — accuracy curves, peak accuracy bar chart, IM penalty curve (all conditions on one plot)

## How to run

```bash
python -m src.training_randman   # ~5 min CPU
python -m src.training_shd       # ~30–60 min CPU
python -m src.plot_results --dataset randman
```
