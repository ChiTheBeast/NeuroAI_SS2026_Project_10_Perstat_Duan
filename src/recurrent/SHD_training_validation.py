"""
Training, Validation, and Benchmarking Engine for Recurrent Spiking Neural Networks (RSNNs).
Implements symmetric evaluation for Spiking (Sum-over-time) and Non-Spiking (Max-over-time) readouts.
"""

import torch
import json
import numpy as np
from src.recurrent.convergence_speed import ConvergenceSpeedTracker
from src.recurrent.accuracy_calc_eval import evaluate_model
from src.recurrent.loss_functions import LossFunctions


def train_model(
        model,                   # Required: Instantiated RSNN model
        train_loader,            # Required: PyTorch DataLoader for training set
        val_loader,              # Required: PyTorch DataLoader for validation set
        test_loader,             # Required: PyTorch DataLoader for held-out test set
        optimizer,               # Required: PyTorch Optimizer instance
        scheduler,               # Required: Learning rate scheduler instance
        device,                  # Required: Target hardware device ('cuda' or 'cpu')
        epochs: int,             # Required: Maximum number of training epochs
        patience: int,           # Required: Early stopping patience limit
        target_accuracy: float,  # Required: Target benchmark convergence threshold (%)
        use_im_loss: bool,       # Required: Toggle for Information Maximization regularization
        lambda_im: float,        # Required: Penalty weighting coefficient for IM-Loss
        save_path: str = "best_model.pth",
):
    """
    Executes the complete training, validation, early stopping, and final benchmarking lifecycle.
    Strictly calculates and logs firing rates across all hidden layers.
    """

    # Initialize tracking structures
    history = {
        'train_loss': [], 'train_acc': [], 'val_acc': [], 'spike_rate': [], 'reg_loss': []
    }

    convergence_tracker = ConvergenceSpeedTracker(target_accuracy=target_accuracy)
    best_val_acc = 0.0
    epochs_no_improve = 0

    # Dynamically extract the exact voltage threshold assigned to the model from main.py
    model_v_th = getattr(model, 'v_th', 1.0)
    loss_engine = LossFunctions(lambda_im=lambda_im, v_th=model_v_th).to(device)
    output_type = getattr(model, 'output_type', 'spiking')

    # Initialize Automatic Mixed Precision (AMP) Scaler
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # --- MAIN EPOCH LOOP ---
    for epoch in range(epochs):
        convergence_tracker.start_epoch()
        model.train()

        train_loss_epoch = torch.tensor(0.0, device=device)
        spike_rate_epoch = torch.tensor(0.0, device=device)
        reg_loss_epoch = torch.tensor(0.0, device=device)
        correct_train = torch.tensor(0, device=device)
        total_train = 0

        for spikes, labels in train_loader:
            spikes = spikes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                output, mems, hidden_spikes = model(spikes, return_metrics=True)

                # ==========================================================
                # SYMMETRIC READOUT REDUCTION (Zenke Lab Standard)
                # ==========================================================
                if output_type == "spiking":
                    # Spiking uses Rate Coding (Sum of spikes over time)
                    output_logits = torch.sum(output, dim=0)
                else:
                    # Non-Spiking (LI) uses Peak Voltage (Max voltage over time)
                    output_logits, _ = torch.max(output, dim=0)

                # Calculate predictions based on the reduced 2D logits
                predicted = torch.argmax(output_logits, dim=1)

                correct_train += (predicted == labels).sum()
                total_train += labels.size(0)

                if hidden_spikes is not None and len(hidden_spikes) > 0:
                    # Calculate sum and count mathematically to avoid torch.cat() memory spikes
                    total_spikes = sum(layer_spikes.float().sum() for layer_spikes in hidden_spikes)
                    total_elements = sum(layer_spikes.numel() for layer_spikes in hidden_spikes)

                    batch_mean_rate = total_spikes / total_elements
                    spike_rate_epoch += batch_mean_rate.detach()
                # ==========================================================
                # LOSS CALCULATION
                # ==========================================================
                if output_type == "non_spiking":
                    # non_spiking_standard_loss expects 2D logits
                    total_loss = loss_engine.non_spiking_standard_loss(output_logits, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)
                elif output_type == "spiking" and not use_im_loss:
                    # spiking_standard_loss expects the RAW 3D 'output' tensor!
                    total_loss = loss_engine.spiking_standard_loss(output, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)
                elif output_type == "spiking" and use_im_loss:
                    # spiking_standard_loss expects the RAW 3D 'output' tensor!
                    base_loss = loss_engine.spiking_standard_loss(output, labels)
                    im_penalty = loss_engine._compute_im_loss(mems)
                    reg_loss_val = loss_engine.lambda_im * im_penalty
                    total_loss = base_loss + reg_loss_val

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_epoch += total_loss.detach()
            reg_loss_epoch += reg_loss_val.detach()

        # Compute epoch averages
        num_batches = len(train_loader)
        train_acc_epoch = (100.0 * correct_train.item()) / total_train
        epoch_loss_float = train_loss_epoch.item() / num_batches
        epoch_sr_float = spike_rate_epoch.item() / num_batches
        epoch_reg_float = reg_loss_epoch.item() / num_batches

        # --- VALIDATION PHASE ---
        val_acc = evaluate_model(model, val_loader, device)

        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()

        history['train_loss'].append(epoch_loss_float)
        history['train_acc'].append(train_acc_epoch)
        history['val_acc'].append(val_acc)
        history['spike_rate'].append(epoch_sr_float)
        history['reg_loss'].append(epoch_reg_float)

        convergence_tracker.end_epoch(epoch, val_acc)

        # =====================================================================
        # SILENT CHECKPOINTING & HEARTBEAT LOGIC
        # =====================================================================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"   !!! Early stopping triggered at epoch {epoch:03d}!")
            break

        # PERIODIC STATUS HEARTBEAT
        if epoch == 0 or epoch == (epochs - 1) or (epoch % 10 == 0):
            print(
                f"Epoch {epoch:03d} | Loss: {epoch_loss_float:.4f} | Train Acc: {train_acc_epoch:.2f}% | Val Acc: {val_acc:.2f}% | Hidden SpikeRate: {epoch_sr_float:.4f}"
            )

    # --- FINAL TEST BENCHMARKING ---
    model.load_state_dict(torch.load(save_path))
    test_acc = evaluate_model(model, test_loader, device)

    report = convergence_tracker.get_benchmark_report()
    report["Final Test Accuracy"] = test_acc
    report["Peak Validation Accuracy"] = best_val_acc

    results = {"history": history, "report": report}
    json_save_path = save_path.replace(".pth", ".json")

    with open(json_save_path, "w") as f:
        json.dump(results, f, indent=4)

    return history, report, best_val_acc

