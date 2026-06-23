# Training Loop Implementation Plan

## Goal

Wire together all existing infrastructure into a working experiment that answers the research question:
> Are spiking output units trained with IM-Loss competitive with standard non-spiking output units?

This means training the same model under four conditions and comparing accuracy and convergence speed:

| Config | Output type | Loss |
|---|---|---|
| A | Spiking | CE only |
| B | Spiking | CE + IM-Loss |
| C | Non-spiking | CE only |
| _(D)_ | _(Non-spiking + IM on hidden)_ | _(stretch goal)_ |

---

## What already exists

| File | What it provides |
|---|---|
| `src/lif_neuron.py` | LIF neuron with surrogate gradients |
| `src/surrogate_gradient.py` | ATan + SuperSpike |
| `src/loss_functions.py` | All three loss configs |
| `src/two_layer_MLP.py` | 2-layer SNN for Randman |
| `src/recurrent_snn.py` | Recurrent SNN for SHD |
| `src/shd_dataset.py` | SHD data loader |
| `src/evaluation_metrics.py` | Firing rate, SynOps, latency, dead neurons |
| `accuracy_calc_eval.py` | `evaluate_model()` |
| `convergence_speed.py` | `ConvergenceSpeedTracker` |

---

## Prerequisites — resolve before writing any training code

### P1 — Non-spiking output toggle (issue #28) ✅ DONE
The core experiment requires a non-spiking output layer, but both `TwoLayerSNN` and `RecurrentSNN` currently use LIF on the output.

**Decision needed:** how do we implement this?

- **Option A:** Add `output_type='spiking'/'non_spiking'` flag to both model classes. When non-spiking, the output LIF is replaced by a plain `nn.Linear` and the raw membrane potential (logit) is returned.
- **Option B:** Create separate model subclasses (`SpikingTwoLayerSNN`, `NonSpikingTwoLayerSNN`).

Recommendation: **Option A** — one flag, less duplication, easy to sweep.

### P2 — Optimizer and LR scheduler (issue #48)
**Decision needed:**

- Optimizer: **Adam** (safe default for SNNs, lr=1e-3)
- LR scheduler: **CosineAnnealingLR** — widely used in SNN literature, smoothly decays LR over epochs without manual tuning. Alternative: none (simpler, fine for a first run).

### P3 — Hyperparameters to fix before first run

| Parameter | Randman | SHD |
|---|---|---|
| Hidden size | 256 | 128 |
| Epochs | 20 | 50 |
| Batch size | 32 | 32 |
| Learning rate | 1e-3 | 1e-3 |
| τ decay | 0.8 | 0.9 |
| λ (IM weight) | 2.0 | 2.0 |
| Seeds | 3 | 3 |

---

## Step-by-step implementation tasks

### Step 1 — Add non-spiking output toggle to both models ✅ DONE
**File:** `src/two_layer_MLP.py`, `src/recurrent_snn.py`

Add `output_type: str = 'spiking'` parameter to both constructors. When `'non_spiking'`:
- Remove the output LIF layer
- Return raw `fc_out(s_hidden)` summed over T as logits

This unblocks configs C and D.

---

### Step 2 — Core training function ✅ DONE
**File:** `src/train.py` (new)

A single reusable function:
```python
def train_one_epoch(model, loader, optimizer, loss_fn, loss_config, device):
    # loss_config: 'spiking_ce' | 'spiking_im' | 'non_spiking_ce'
    model.train()
    for spikes, labels in loader:
        optimizer.zero_grad()
        # membrane potentials reset automatically each forward() call
        out, hidden_mem = model(spikes, return_hidden_mem=True)
        loss = compute_loss(loss_fn, loss_config, out, hidden_mem, labels)
        loss.backward()
        optimizer.step()
```

Key points:
- Membrane potentials **reset automatically** between batches because `model.forward()` initialises them to zero at the start of every call — no explicit reset needed
- `loss_config` string selects which of the three `LossFunctions` methods to call
- Returns average loss for the epoch

---

### Step 3 — Evaluation function ✅ DONE
**File:** `src/train.py`

```python
def evaluate(model, loader, loss_fn, loss_config, device):
    model.eval()
    # compute accuracy + loss over full test set
    # also run NetworkDiagnostics to capture firing rate, dead neurons etc.
```

Returns: accuracy, loss, diagnostics dict.

---

### Step 4 — Experiment runner ✅ DONE
**File:** `src/train.py`

```python
def run_experiment(model_class, dataset, configs, seeds, epochs, ...):
    results = {}
    for config in configs:          # 'spiking_ce', 'spiking_im', 'non_spiking_ce'
        for seed in seeds:          # e.g. [0, 1, 2]
            torch.manual_seed(seed)
            # train, evaluate each epoch, track convergence
            # store: accuracy history, loss history, IM penalty history
    return results
```

Stores all results in a dict → saved to JSON for plotting.

---

### Step 5 — Metric tracking and saving ✅ DONE
**File:** `src/train.py`

Per epoch, record:
- Training loss (total, and IM penalty separately for config B)
- Validation accuracy
- `ConvergenceSpeedTracker` (epochs to target accuracy)
- `NetworkDiagnostics` (firing rate, dead neurons)

Save to: `results/randman_results.json`, `results/shd_results.json`
Save best model weights to: `results/best_model_{config}_{seed}.pt`

---

### Step 6 — Randman experiment entry point ✅ DONE
**File:** `src/training_randman.py` (currently a stub — fill in)

Calls `run_experiment` with `TwoLayerSNN` and Randman data across all three configs and 3 seeds. This is the **minimal viable result** from the project plan.

---

### Step 7 — SHD experiment entry point ✅ DONE
**File:** `src/training_shd.py` (new)

Same structure but with `RecurrentSNN` and `get_shd_dataloaders`. This is the **full target result**.

---

### Step 8 — Plots
**File:** `src/plot_results.py` (currently stub — fill in)

Load results JSON and generate:
- Accuracy curves per config (with mean ± std across seeds)
- Summary bar plot comparing peak accuracy across configs
- IM penalty over epochs (to verify it's pushing membrane toward threshold)

---

## Open questions to discuss as a team

1. **Non-spiking output** — Option A (flag) or Option B (subclass)? See P1 above.
2. **LR scheduler** — use CosineAnnealingLR or keep it simple with fixed LR for now?
3. **Target accuracy for ConvergenceSpeedTracker** — what threshold? Needs a rough estimate of achievable accuracy first.
4. **Number of seeds** — 3 is fast to run, 5 is more statistically robust. Given time pressure, 3 is fine.
5. **Randman vs SHD first** — plan says Randman first (minimal viable result). Confirm this is still the priority.

---

## Suggested ownership

| Step | Natural owner | Reason |
|---|---|---|
| P1 + Step 1 (non-spiking toggle) | Zhaocong | Owns `two_layer_MLP.py` |
| Step 2–4 (train/eval/experiment) | Yona + Zhaocong | Assigned to #45 |
| Step 5 (metric saving) | Yona | Owns evaluation metrics |
| Step 6 (Randman entry point) | Zhaocong | Owns Randman work |
| Step 7 (SHD entry point) | Liza | Owns SHD pipeline |
| Step 8 (plots) | Anyone | Yona has `plot_accuracy_curve.py` stub |
