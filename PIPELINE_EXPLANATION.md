# SNN Pipeline — Full Technical Explanation

**Project:** NeuroAI Group 10 — TU Munich  
**Branch:** `feat/shd-pipeline`  
**Research question:** Are spiking output units trained with Information Maximization Loss competitive with standard non-spiking output units for spike-based classification?

---

## Table of Contents

1. [Research Goal and Experimental Conditions](#1-research-goal-and-experimental-conditions)
2. [Datasets](#2-datasets)
3. [Neuron Model — Leaky Integrate-and-Fire (LIF)](#3-neuron-model--leaky-integrate-and-fire-lif)
4. [Surrogate Gradients](#4-surrogate-gradients)
5. [Network Architectures](#5-network-architectures)
6. [Loss Functions](#6-loss-functions)
7. [Training Pipeline](#7-training-pipeline)
8. [Hyperparameters — What We Chose and Why](#8-hyperparameters--what-we-chose-and-why)
9. [Open Questions — How We Resolved Them](#9-open-questions--how-we-resolved-them)
10. [Results — Randman](#10-results--randman)
11. [File Structure](#11-file-structure)
12. [How to Run](#12-how-to-run)

---

## 1. Research Goal and Experimental Conditions

Standard deep learning classifiers use continuous-valued logits at the output. SNNs can do the same (non-spiking output) — but a key motivation for SNNs is that *all* computation stays in binary spikes, including the output layer. This is more biologically plausible and more efficient on neuromorphic hardware.

The **Information Maximization (IM) Loss** (from the 2022 paper by Luo et al.) is a regulariser that pushes hidden neuron membrane potentials toward the spiking threshold, encouraging neurons to fire more and carry more information. The hypothesis is that this makes the spiking output competitive with the non-spiking baseline.

We compare **three conditions** across two datasets:

| Config | Output layer | Loss | Code key |
|---|---|---|---|
| A | Spiking LIF | Cross-entropy only | `spiking_ce` |
| B | Spiking LIF | Cross-entropy + IM-Loss | `spiking_im` |
| C | Non-spiking (linear) | Cross-entropy only | `non_spiking_ce` |

Each condition is run with **3 random seeds** to get mean and standard deviation.

---

## 2. Datasets

### 2a. SHD — Spiking Heidelberg Digits

**What it is:** A real neuromorphic speech dataset. Spoken digits 0–9 in English and German are processed through a simulated 700-channel cochlear (inner-ear) model, converting audio into sparse spike trains.

**Key properties:**
- **700 input neurons** (one per cochlear channel; polarity is always 1 — no ON/OFF distinction)
- **20 classes** (digits 0–9 in English + 0–9 in German)
- ~8,156 training samples, ~2,264 test samples
- Each sample is a variable-length sequence of events `(timestamp_μs, neuron_index, polarity)`
- Typical sample duration ≈ 1 second

**How we load it (`src/shd_dataset.py`):**

1. We use the `tonic` library to download and decode the raw `.h5` event file
2. `tonic.transforms.ToFrame` bins all events in a sample into `T=100` equal time windows, producing a dense `[T, 1, 700]` tensor (1 = polarity dimension, always 1)
3. Our custom collate function squeezes the polarity dimension and stacks the batch: `[T, 1, 700] → squeeze → stack over batch → [T, B, 700]`
4. Values are clamped to `[0, 1]` (binary: at least one spike in that bin)

**Bug we caught and fixed:** We initially assumed `ToFrame` returned `[T, 1, 1, 700]` (two redundant dimensions). Actual shape is `[T, 1, 700]`. Applying `.squeeze(1)` twice caused a crash because the second dimension had size 700, not 1. Fixed to a single `.squeeze(1)`.

**Why T=100?** We analysed sparsity vs. temporal resolution across T ∈ {25, 50, 100, 128, 250}. T=100 gives roughly 7% active neurons per time step — sparse enough for efficient SNN processing, fine-grained enough to capture within-phoneme dynamics. Beyond T=128 the bins get too narrow and sparsity increases sharply without classification benefit.

---

### 2b. Randman — Synthetic Spike Manifolds

**What it is:** A synthetic benchmark by Zenke et al. Each class is generated from a random low-dimensional manifold embedded in a high-dimensional spike space. It is the canonical toy benchmark for SNN surrogate gradient methods.

**Key properties:**
- **100 input neurons**
- **10 classes** (one manifold per class)
- 100 samples per class → 1,000 total; 80/20 train/test split
- `manifold_dim=1, alpha=2.0` (moderately curved manifolds)

**How we load it (`src/randman_dataset.py`):**

1. For each class, call `randman.Randman(n_units=100, manifold_dim=1, alpha=2.0).get_random_manifold_samples(100)`, which returns `(x, rates)` where `rates` has shape `[100, 100]` with values in `[0, 1]` — these are per-neuron firing *probabilities*
2. We sample Bernoulli spikes independently at each of the T=100 time steps:  
   `spikes[t, sample, neuron] ~ Bernoulli(rates[sample, neuron])`  
   This gives a `[T, n_samples, n_units]` spike tensor
3. Shuffle and split, store as `[n_samples, T, n_units]` in a `TensorDataset`, then collate back to `[T, B, n_units]`

**Why Randman?** It is a fast sanity check. If surrogate gradient training works at all, Randman should converge quickly and cleanly. SHD is the harder, biologically realistic benchmark where condition differences matter.

---

## 3. Neuron Model — Leaky Integrate-and-Fire (LIF)

Both architectures use LIF neurons as the computational primitive.

**Discrete-time dynamics:**

```
mem(t) = τ · mem(t-1) · (1 - spike(t-1))  +  I(t)
spike(t) = 1  if mem(t) ≥ v_th  else 0
```

**Hard reset:** When a neuron fires (`spike=1`), the `(1 - spike(t-1))` term zeros out the decayed membrane potential. This resets voltage to 0 immediately after a spike. We use hard reset to match the 2022 IM-Loss paper baseline.

**Parameters:**
- `τ` (tau_decay): how much membrane voltage persists between steps. τ=0.9 → long memory (SHD); τ=0.8 → faster decay (Randman/TwoLayerSNN)
- `v_th = 1.0`: spiking threshold (standard)

**Important:** membrane states are **reset to zero at the start of every batch** (each `forward()` call initialises `mem = zeros`). This means no state leaks between samples — each sample is processed independently.

**Implementation:** `src/lif_neuron.py` — `LIFNeuron` module iterates over T time steps, accumulating the output spike tensor and optionally the membrane tensor (needed for IM-Loss).

---

## 4. Surrogate Gradients

**The problem:** The spike function `spike = Heaviside(mem - v_th)` has zero derivative everywhere (and undefined at threshold). Standard backpropagation cannot flow gradients through it.

**The solution — surrogate gradients:** During the forward pass, we use the real step function. During the backward pass, we substitute a smooth approximation of its derivative. The network "thinks" it's differentiating through a smooth curve, but actually fires binary spikes in the forward direction.

We implement two options in `src/surrogate_gradient.py`:

### ATan (Arctangent)

```
Forward:  spike = (mem >= v_th)
Backward: dspike/dmem = α/2 · 1 / (1 + (α·π/2·(mem - v_th))²)
```

Smooth, bell-shaped. Mathematically clean but involves `pow` and trig — slightly slower.

### SuperSpike (Fast-Sigmoid) ← default

```
Forward:  spike = (mem >= v_th)  
Backward: dspike/dmem = 1 / (1 + α·|mem - v_th|)²
```

Uses absolute value instead of trig — much faster. Slightly less smooth at the tails but performs identically in practice. Default: `α=10.0` (controls sharpness of the surrogate; higher = closer to true step function but harder gradients).

**Why SuperSpike?** The SHD paper (Cramer et al. 2020) and original Randman benchmarks both use it. It is the de-facto standard. We also expose `surrogate='atan'` as an option for ablation.

---

## 5. Network Architectures

### 5a. TwoLayerSNN — for Randman (`src/two_layer_MLP.py`)

```
x(t) [B, 100]
    ↓ fc1 (Linear 100 → 256)
    ↓ LIF hidden (τ=0.8) → s_hidden(t) [B, 256]
    ↓ fc2 (Linear 256 → 10)
    ↓ [spiking:] LIF output → s_out(t) [B, 10]
      [non-spiking:] sum fc2 output over T → logits [B, 10]
```

- Fully feedforward — no recurrence
- `output_type='spiking'` or `'non_spiking'` flag controls the output layer at construction time

### 5b. RecurrentSNN — for SHD (`src/recurrent_snn.py`)

```
x(t) [B, 700]
    ↓ fc_in (Linear 700 → 128)
    ↓ + fc_rec (Linear 128 → 128, no bias)  ← s_hidden(t-1) feeds back here
    ↓ LIF hidden (τ=0.9) → s_hidden(t) [B, 128]
    ↓ fc_out (Linear 128 → 20)
    ↓ [spiking:] LIF output → s_out(t) [B, 20]
      [non-spiking:] accumulate fc_out over T → logits [B, 20]
```

**Why recurrent for SHD?** SHD samples span ~1 second of speech. A feedforward network sees each time bin independently — it cannot learn that "bin 30 followed by bin 50" means class X. The recurrent weight matrix `W_rec` allows `s_hidden(t-1)` to influence `mem_hidden(t)`, giving the network a working memory across time. The feedforward MLP is completely blind to this temporal structure.

**The recurrent equation at each time step:**

```
I_h(t) = W_in · x(t)  +  W_rec · s_h(t-1)
mem_h(t) = τ · mem_h(t-1) · (1 - s_h(t-1))  +  I_h(t)
s_h(t) = Heaviside(mem_h(t) - v_th)   [with surrogate in backward]
```

`W_rec` is a 128×128 learned weight matrix (no bias). It starts random and learns which patterns of past hidden spikes should excite or inhibit present hidden neurons.

**Output for spiking condition:** spike counts summed over T → `[B, 20]` → cross-entropy.  
**Output for non-spiking condition:** `fc_out(s_h(t))` accumulated over T → `[B, 20]` logits → cross-entropy.

---

## 6. Loss Functions

All three loss configs are implemented in `src/loss_functions.py` in the `LossFunctions` class.

### Config A — Spiking CE (`spiking_ce`)

```
L = CrossEntropy(sum_t(s_out(t)), labels)
```

Sum output spikes over T to get a spike count per class, pass to standard cross-entropy. Higher count = stronger vote for that class.

### Config B — Spiking CE + IM-Loss (`spiking_im`)

```
L_IM = (1/L) · Σ_l (Ū_l - v_th)²

L_total = L_CE + λ · L_IM
```

Where:
- `Ū_l` = mean membrane potential of hidden layer `l` over all time steps and batch samples
- `v_th = 1.0` = spiking threshold
- `λ = 2.0` = weighting coefficient
- `L` = number of hidden layers (1 in our case)

**What this loss does:** It penalises the network when the average membrane potential is *far from threshold*. If neurons fire rarely (Ū << v_th), the penalty is large. If neurons fire too much (Ū >> v_th), penalty is also large. The optimum is when the average membrane sits at threshold — neurons are on the edge of firing, maximising their information transmission. This regularises the network to keep hidden neurons active and informative.

**Important:** IM-Loss is applied to the **hidden layer membrane potential**, not the output layer. The output layer is separately controlled by the spiking/non-spiking flag.

### Config C — Non-spiking CE (`non_spiking_ce`)

```
L = CrossEntropy(Σ_t fc_out(s_h(t)), labels)
```

The output layer never spikes — it accumulates raw `fc_out` current over time and uses it directly as logits. This is the standard deep-learning-style baseline.

---

## 7. Training Pipeline

All training logic lives in `src/train.py`.

### `train_one_epoch(model, loader, optimizer, loss_fn, loss_config, device)`

1. Set `model.train()`
2. For each batch `(spikes, labels)`:
   - Move to device
   - `optimizer.zero_grad()`
   - `out, hidden_mem = model(spikes, return_hidden_mem=True)` — one forward pass over all T time steps
   - Compute loss via `_compute_loss(loss_fn, loss_config, out, hidden_mem, labels)`
   - `loss.backward()` — surrogate gradients approximate the step-function derivative
   - `optimizer.step()`
3. Returns: `avg_loss, avg_im_penalty, accuracy(%)`

### `evaluate(model, loader, loss_fn, loss_config, device)`

Same forward pass under `torch.no_grad()`. Returns `avg_loss, accuracy(%)`.

### `run_experiment(...)`

The outer loop that orchestrates everything:

```
for config in ['spiking_ce', 'spiking_im', 'non_spiking_ce']:
    for seed in [0, 1, 2]:
        model = model_fn()          # fresh model per seed
        optimizer = Adam(lr=1e-3)
        tracker = ConvergenceSpeedTracker(target=60% SHD / 75% Randman)

        for epoch in range(n_epochs):
            train_one_epoch(...)
            evaluate(...)
            tracker.end_epoch(epoch, val_acc)
            save if best val_acc so far

        save best weights → results/best_{dataset}_{config}_seed{seed}.pt

# After all seeds:
merge into existing JSON (so multiple configs accumulate, not overwrite)
save → results/{dataset}_results.json
```

**Key design point — JSON merging:** We initially had a bug where each call to `run_experiment` initialised `results = {}` and wrote the full file, so the last config overwrote the others. Fixed: `run_experiment` now loads the existing JSON at the start and merges the new config's data into it before saving.

### `ConvergenceSpeedTracker` (`src/convergence_speed.py`)

Tracks how many epochs it takes to cross a target validation accuracy. Reports:
- Epoch number when target first reached
- Wall-clock time to target
- Peak accuracy achieved
- Total training duration

Target thresholds: **SHD → 60%**, **Randman → 75%** (conservative baselines derived from Cramer et al. 2020 and Zenke et al. spytorch benchmarks respectively).

---

## 8. Hyperparameters — What We Chose and Why

| Parameter | Randman | SHD | Rationale |
|---|---|---|---|
| Hidden size | 256 | 128 | SHD has 700 inputs; 128 hidden avoids overfitting on ~8k samples. Randman is simpler with 100 inputs; 256 gives capacity headroom. |
| Time steps (T) | 100 | 100 | Balances temporal resolution with training speed. For SHD, 100 bins = ~10ms per bin at 1s samples — captures within-phoneme dynamics. |
| Epochs | 30 | 50 | Randman saturates in <10 epochs; we run 30 for full convergence curves. SHD needs more epochs to learn speech structure across 50. |
| Batch size | 32 | 32 | Standard for SNNs on CPU/single GPU. Large enough for stable gradients; small enough for frequent updates. |
| Learning rate | 1e-3 | 1e-3 | Adam default. Widely used for SNN surrogate gradient training (Zenke et al., Cramer et al.). |
| LR scheduler | none | none | Simple fixed LR. Schedulers add tuning complexity; fixed LR is sufficient for a first comparison run. |
| τ (tau_decay) | 0.8 | 0.9 | Longer τ = longer membrane memory. SHD spans ~1s of speech so τ=0.9 lets the membrane integrate over more of the signal. Randman has no temporal structure so τ=0.8 is fine. |
| λ (IM weight) | 2.0 | 2.0 | Taken directly from the original IM-Loss paper (Luo et al. 2022, Eq. 12). |
| v_th | 1.0 | 1.0 | Standard threshold. The IM-Loss drives mean membrane toward this value. |
| α (surrogate) | 10.0 | 10.0 | Standard sharpness for SuperSpike. Balances gradient magnitude vs. approximation accuracy. |
| Seeds | 3 | 3 | Enough to estimate variance without excessive compute. 5 is more robust but 3 is standard for a first comparison. |

---

## 9. Open Questions — How We Resolved Them

### Q1: How do we implement the non-spiking output? (Issue #28)

**Options considered:**
- **Option A:** Add `output_type='spiking'/'non_spiking'` flag to both model constructors
- **Option B:** Create separate model subclasses

**Decision: Option A.** One flag, no code duplication, easy to ablate. When `output_type='non_spiking'`:
- The output LIF layer is not created
- Instead, `fc_out(s_hidden(t))` is accumulated over T and returned as logits `[B, n_classes]`
- The loss function then uses standard cross-entropy directly on these logits

### Q2: Which LR scheduler?

**Options considered:** CosineAnnealingLR (decays smoothly over epochs), StepLR, or none.

**Decision: No scheduler.** Fixed Adam lr=1e-3. Rationale: a first comparison experiment should minimise confounds. A scheduler introduces another hyperparameter that might help one condition more than another. If results are weak, adding a scheduler is a logical next step.

### Q3: What target accuracy for the ConvergenceSpeedTracker?

**Decision:** From literature:
- **SHD:** Cramer et al. 2020 (the SHD paper itself) reports ~71% for a simple single-layer RSNN with 128 units. We set the target at **60%** — conservative enough to be achievable but still meaningful.
- **Randman:** Zenke et al. spytorch benchmarks show ~85% on similar manifold tasks. We set **75%** as the target.

### Q4: How many seeds?

**Decision: 3 seeds.** Sufficient to estimate mean and standard deviation and detect if one condition is clearly more stable. 5 would be better for publication; 3 is the right tradeoff given training time, especially for SHD (50 epochs × 3 seeds × 3 configs = 450 epoch runs).

### Q5: Run Randman and SHD, or just one?

**Decision: Both.** Randman serves as a fast sanity check (should saturate quickly). SHD is the biologically realistic benchmark that will show meaningful differences between conditions. Running only Randman would not answer the research question.

### Q6: What temporal resolution (T) for SHD?

**Decision: T=100 bins.** We profiled sparsity vs. resolution at T ∈ {25, 50, 100, 128, 250}:
- T=25: ~28% active neurons per step — too dense, loses temporal information
- T=100: ~7% active neurons — good sparsity for SNN efficiency, 10ms bins capture phoneme-level dynamics
- T=250: ~3% active — very sparse, diminishing returns and slower training
- T=100 is also the value used in the original SHD paper for comparison

### Q7: What recurrent architecture for SHD?

**Decision: Single recurrent hidden layer with explicit W_rec.** At each step `t`:
```
I_h(t) = W_in · x(t)  +  W_rec · s_h(t-1)
```
`W_rec` is a 128×128 `nn.Linear(128, 128, bias=False)`. It is learnable — the network discovers which past spike patterns matter. This is the architecture from Cramer et al. 2020 that achieves ~71% on SHD. Alternative (feedforward MLP) was rejected because it cannot integrate temporal context.

---

## 10. Results — Randman

All three conditions run for 30 epochs, 3 seeds each. Results saved in `results/randman_results.json`.

| Config | Peak val accuracy | Epochs to 75% target |
|---|---|---|
| Non-Spiking CE | 100.0% ± 0.0% | 2, 2, 2 |
| Spiking CE | 100.0% ± 0.0% | 2, 3, 3 |
| Spiking CE + IM-Loss | 100.0% ± 0.0% | 2, 3, 2 |

**Interpretation:** Randman is too easy to distinguish conditions on peak accuracy — all three saturate at 100%. The meaningful difference is **stability during training**: `spiking_im` shows larger variance across seeds (visible as wider shaded bands on the accuracy curve plot), with occasional mid-training dips due to the IM-Loss competing with the CE signal. `spiking_ce` converges slightly more slowly than `non_spiking_ce` (as expected — summing spikes is a less direct output than raw logits). The IM penalty decays cleanly from ~1.2 → ~0 over 30 epochs, confirming membrane potentials converge toward threshold.

**What to look for on SHD:** SHD is the benchmark that will show real differences. 20-class speech with temporal structure — we expect `non_spiking_ce` to converge faster, `spiking_ce` to achieve slightly lower accuracy, and `spiking_im` to close that gap.

Plots are in `results/plots/`:
- `randman_accuracy_curves.png` — val accuracy all 3 configs on one axis, mean ± std shading
- `randman_peak_accuracy_bar.png` — bar chart comparing peak accuracy
- `randman_im_penalty.png` — IM penalty decay over epochs for `spiking_im`
- `randman_train_vs_val.png` — train vs. val per config (overfitting check)

---

## 11. File Structure

```
src/
├── lif_neuron.py          LIF neuron (hard reset, surrogate gradient)
├── surrogate_gradient.py  ATan and SuperSpike surrogate functions
├── two_layer_MLP.py       TwoLayerSNN for Randman (output_type flag)
├── recurrent_snn.py       RecurrentSNN for SHD (output_type flag, W_rec)
├── shd_dataset.py         SHD DataLoader via tonic (T=100 bins, [T,B,700])
├── randman_dataset.py     Randman DataLoader (Bernoulli spikes, [T,B,100])
├── loss_functions.py      spiking_ce, spiking_im, non_spiking_ce
├── evaluation_metrics.py  Firing rate, dead neurons, SynOps diagnostics
├── convergence_speed.py   ConvergenceSpeedTracker (epochs to target accuracy)
├── train.py               train_one_epoch, evaluate, run_experiment
├── training_randman.py    Randman experiment entry point
├── training_shd.py        SHD experiment entry point
└── plot_results.py        All comparison plots from results JSON

results/
├── randman_results.json   All 3 configs × 3 seeds
├── best_randman_*.pt      Best model weights per config/seed
└── plots/                 PNG figures

data/                      SHD raw data (gitignored, auto-downloaded)
```

---

## 12. How to Run

All commands from the repo root.

```bash
# Install dependencies (one-time)
pip install torch tonic h5py randman matplotlib numpy

# Run Randman experiment (fast, ~5 min CPU)
python -m src.training_randman

# Run SHD experiment (slower, ~30-60 min CPU)
python -m src.training_shd

# Plot results (works with partial data — plots whatever configs exist)
python -m src.plot_results --dataset randman
python -m src.plot_results --dataset shd
python -m src.plot_results --dataset both
```

Results accumulate in `results/randman_results.json` and `results/shd_results.json`. Running a config again will overwrite that config's data while preserving the others.
