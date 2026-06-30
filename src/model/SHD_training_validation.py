import torch
import json
import numpy as np
from convergence_speed import ConvergenceSpeedTracker
from accuracy_calc_eval import evaluate_model


def train_model(
        model,
        train_loader,
        val_loader,
        test_loader,
        optimizer,  # Ensure you pass the SAME optimizer type/params for every model variant
        scheduler,  # Ensure you pass the SAME scheduler type/params for every model variant
        # => is this enough to avoid confounding
        device,
        epochs=100,  # IF Validation loss starts to rise while Training loss continues to fall: You are overfitting,
        # meaning we need less epochs
        patience=5,
        save_path="best_model.pth"
):
    """
    A full research-grade training, validation, and benchmarking loop.

    This function handles:
    - Training with Spike Regularization (IM Loss)
    - Convergence Tracking
    - Early Stopping (Patience)
    - Checkpointing (saving best model)
    - Final Benchmark on Test Set
    - Exporting results to JSON
    """

    # 1. Initialize Metrics & Tracker
    history = {
        'train_loss': [], 'val_acc': [], 'spike_rate': [], 'reg_loss': []
    }
    convergence_tracker = ConvergenceSpeedTracker(target_accuracy=60.0)   # here we might need to change this to 60%

    best_val_acc = 0.0
    epochs_no_improve = 0
    criterion = torch.nn.CrossEntropyLoss()

    # 2. Main Training Loop
    for epoch in range(epochs):
        convergence_tracker.start_epoch()

        # --- TRAINING PHASE
        model.train()
        train_loss_epoch = 0
        spike_rate_epoch = 0
        reg_loss_epoch = 0

        for spikes, labels in train_loader:
            spikes, labels = spikes.to(device), labels.to(device)

            # Reset Gradients
            optimizer.zero_grad()

            # Membrane Reset
            # Note: Ensure your 'model.forward' or 'run_snn' clears
            # the 'syn' and 'mem' buffers at the start of every call.

            # Forward Pass: Request metrics for multi-layer spike extraction
            output, mems, hidden_spikes = model(spikes, return_metrics=True)

            # --- Multi-Layer Spike Aggregation ---
            # Concatenate spikes from all layers [T, B, Total_Hidden_Neurons]
            # to handle 1, 2, or 3+ hidden layers dynamically
            all_spikes = torch.cat(hidden_spikes, dim=2)

            # Calculate Spike Rate (Average activity across all layers)
            spike_rate = torch.mean(all_spikes.float())
            spike_rate_epoch += spike_rate.item()

            # Loss Calculation
            # Standardize output for NLLLoss/CrossEntropy
            # FIXED: Summed logits over Time (dim 0) to output a clean [Batch, Classes] shape
            output_summed = output.sum(dim=0)
            ce_loss = criterion(output_summed, labels)

            # IM Loss / Regularization (L1 + L2)
            # Applied globally across all hidden layers to prevent silent neurons
            reg_loss = 2e-6 * torch.sum(all_spikes)
            reg_loss += 2e-6 * torch.mean(torch.sum(torch.sum(all_spikes, dim=0), dim=0) ** 2)

            total_loss = ce_loss + reg_loss

            # Backward Pass
            total_loss.backward()
            optimizer.step()

            train_loss_epoch += total_loss.item()
            reg_loss_epoch += reg_loss.item()

        # --- VALIDATION PHASE
        val_acc = evaluate_model(model, val_loader, device)

        # Step Scheduler
        # We step using val_acc to ensure consistency across different loss functions
        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()

        # Log Metrics
        history['train_loss'].append(train_loss_epoch / len(train_loader))
        history['val_acc'].append(val_acc)
        history['spike_rate'].append(spike_rate_epoch / len(train_loader))
        history['reg_loss'].append(reg_loss_epoch / len(train_loader))

        convergence_tracker.end_epoch(epoch, val_acc)

        # --- EARLY STOPPING & CHECKPOINTING
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
            print(f"Epoch {epoch}: Saved new best model (Acc: {val_acc:.2f}%)")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}!")
            break

        print(
            f"Epoch {epoch} | Loss: {history['train_loss'][-1]:.4f} | Acc: {val_acc:.2f}% | SpikeRate: {history['spike_rate'][-1]:.4f}")

    # 3. FINAL BENCHMARK
    print("Training complete. Running final test benchmark...")
    model.load_state_dict(torch.load(save_path))
    test_acc = evaluate_model(model, test_loader, device)

    # 4. Generate Report
    report = convergence_tracker.get_benchmark_report()
    report["Final Test Accuracy"] = test_acc
    report["Peak Validation Accuracy"] = best_val_acc

    # 5. Export to JSON
    results = {"history": history, "report": report}
    with open("experiment_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print(f"Benchmark Report Saved. Final Test Accuracy: {test_acc:.2f}%")
    return history, report, best_val_acc