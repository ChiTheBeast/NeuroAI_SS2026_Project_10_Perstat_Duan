import json
import os
import random

import numpy as np
import torch

from src.loss_functions import LossFunctions
from src.evaluation_metrics import NetworkDiagnostics
from src.convergence_speed import ConvergenceSpeedTracker


# ── Accuracy thresholds for ConvergenceSpeedTracker ─────────────────────────
# Randman (10-class synthetic): Zenke et al. spytorch benchmarks → 75%
# SHD     (20-class speech):    Cramer et al. 2020, simple RSNN ~71% → 60% (conservative)
CONVERGENCE_TARGETS = {
    "randman": 75.0,
    "shd":     60.0,
}


def _compute_loss(loss_fn, loss_config, out, hidden_mem, labels):
    """Return (total_loss, im_penalty_value)."""
    if loss_config == "spiking_ce":
        return loss_fn.spiking_standard_loss(out, labels), 0.0
    elif loss_config == "spiking_im":
        total = loss_fn.spiking_im_loss(out, hidden_mem, labels)
        ce    = loss_fn.spiking_standard_loss(out, labels)
        return total, (total - ce).item()
    elif loss_config == "non_spiking_ce":
        return loss_fn.non_spiking_standard_loss(out, labels), 0.0
    else:
        raise ValueError(f"Unknown loss_config: {loss_config}")


def _get_predictions(out, loss_config):
    """Return predicted class indices regardless of output type."""
    if loss_config in ("spiking_ce", "spiking_im"):
        return out.sum(dim=0).argmax(dim=1)   # sum spikes over T → [B, C] → argmax
    else:
        return out.argmax(dim=1)               # already [B, C]


def train_one_epoch(model, loader, optimizer, loss_fn, loss_config, device):
    """
    Run one full training epoch.

    Returns:
        avg_loss (float), avg_im_penalty (float), accuracy (float, %)
    """
    model.train()
    total_loss, total_im, correct, n = 0.0, 0.0, 0, 0

    for spikes, labels in loader:
        spikes, labels = spikes.to(device), labels.to(device)
        optimizer.zero_grad()

        out, hidden_mem = model(spikes, return_hidden_mem=True)
        loss, im_penalty = _compute_loss(loss_fn, loss_config, out, hidden_mem, labels)

        loss.backward()
        optimizer.step()

        predicted = _get_predictions(out.detach(), loss_config)
        correct      += (predicted == labels).sum().item()
        n            += labels.size(0)
        total_loss   += loss.item() * labels.size(0)
        total_im     += im_penalty * labels.size(0)

    return total_loss / n, total_im / n, 100.0 * correct / n


def evaluate(model, loader, loss_fn, loss_config, device, diagnostics=None):
    """
    Evaluate model on a data loader.

    Args:
        diagnostics: optional NetworkDiagnostics instance (updated in place).

    Returns:
        avg_loss (float), accuracy (float, %)
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0

    with torch.no_grad():
        for spikes, labels in loader:
            spikes, labels = spikes.to(device), labels.to(device)

            out, hidden_mem = model(spikes, return_hidden_mem=True)
            loss, _ = _compute_loss(loss_fn, loss_config, out, hidden_mem, labels)

            if diagnostics is not None and loss_config in ("spiking_ce", "spiking_im"):
                input_spikes = spikes.sum().item()
                diagnostics.update(out, hidden_mem)

            predicted  = _get_predictions(out, loss_config)
            correct    += (predicted == labels).sum().item()
            n          += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    return total_loss / n, 100.0 * correct / n


def run_experiment(
    model_fn,
    train_loader,
    test_loader,
    loss_configs,
    n_seeds,
    n_epochs,
    lr,
    device,
    save_dir,
    dataset_name,
    num_classes,
    hidden_size,
):
    """
    Train model under each loss config for n_seeds random seeds.

    Args:
        model_fn:      callable() → new model instance (no args needed)
        loss_configs:  list of strings, e.g. ['spiking_ce', 'spiking_im', 'non_spiking_ce']
        dataset_name:  'randman' or 'shd' — selects convergence target
        num_classes:   number of output classes (for NetworkDiagnostics)
        hidden_size:   hidden layer size (for NetworkDiagnostics)

    Saves results to: {save_dir}/{dataset_name}_results.json
    Saves best model to: {save_dir}/best_{dataset_name}_{config}_seed{seed}.pt
    """
    os.makedirs(save_dir, exist_ok=True)
    target_acc = CONVERGENCE_TARGETS[dataset_name]
    loss_fn    = LossFunctions(lambda_im=2.0, v_th=1.0)

    # Load existing results so multiple run_experiment calls accumulate rather than overwrite
    out_path = os.path.join(save_dir, f"{dataset_name}_results.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
    else:
        results = {}

    for config in loss_configs:
        print(f"\n{'='*55}")
        print(f"Config: {config}")
        print(f"{'='*55}")
        results[config] = {}

        for seed in range(n_seeds):
            print(f"\n  Seed {seed}")
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            model     = model_fn().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            tracker   = ConvergenceSpeedTracker(target_accuracy=target_acc)

            history = {
                "train_loss":   [],
                "train_acc":    [],
                "val_loss":     [],
                "val_acc":      [],
                "im_penalty":   [],
            }

            best_val_acc  = 0.0
            best_state    = None

            for epoch in range(n_epochs):
                tracker.start_epoch()

                tr_loss, im_pen, tr_acc = train_one_epoch(
                    model, train_loader, optimizer, loss_fn, config, device
                )
                val_loss, val_acc = evaluate(model, test_loader, loss_fn, config, device)

                tracker.end_epoch(epoch + 1, val_acc)

                history["train_loss"].append(round(tr_loss, 4))
                history["train_acc"].append(round(tr_acc, 2))
                history["val_loss"].append(round(val_loss, 4))
                history["val_acc"].append(round(val_acc, 2))
                history["im_penalty"].append(round(im_pen, 4))

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                print(
                    f"    Epoch {epoch+1:3d}/{n_epochs} | "
                    f"train loss {tr_loss:.4f} | "
                    f"train acc {tr_acc:.1f}% | "
                    f"val acc {val_acc:.1f}%"
                    + (f" | IM {im_pen:.4f}" if config == "spiking_im" else "")
                )

            # Save best weights
            if best_state is not None:
                weight_path = os.path.join(save_dir, f"best_{dataset_name}_{config}_seed{seed}.pt")
                torch.save(best_state, weight_path)

            bench = tracker.get_benchmark_report()
            results[config][f"seed_{seed}"] = {
                "history":            history,
                "peak_val_accuracy":  best_val_acc,
                "convergence_report": bench,
            }
            print(f"  → Peak val acc: {best_val_acc:.1f}%  |  {bench['Epochs to Converge']} epochs to {target_acc}%")

        # Summary across seeds
        peak_accs = [results[config][f"seed_{s}"]["peak_val_accuracy"] for s in range(n_seeds)]
        results[config]["summary"] = {
            "mean_peak_accuracy": round(float(np.mean(peak_accs)), 2),
            "std_peak_accuracy":  round(float(np.std(peak_accs)), 2),
        }
        print(f"\n  Summary: {np.mean(peak_accs):.1f}% ± {np.std(peak_accs):.1f}%")

    # Persist results (out_path defined above to allow pre-loading existing data)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")
    return results
