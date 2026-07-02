import torch
import json
import numpy as np
from convergence_speed import ConvergenceSpeedTracker
from accuracy_calc_eval import evaluate_model
from src.loss_functions import LossFunctions


def train_model(
        model,  # the rSNN being trained - here
        train_loader,  # loads the training set
        val_loader,  # loads the validation set
        test_loader,  # loads the benchmarking set
        optimizer,  # updates model weights
        scheduler,  # Ensure you pass the SAME scheduler type/params for every model variant
        # => is this enough to avoid confounding?
        device,
        epochs=100,  # IF Validation loss starts to rise while Training loss continues to fall: You are overfitting,
        # meaning we need less epochs (We rely on patience to handle this automatically now).
        patience=10,  # if after 10 epochs it does not improve it will stop
        save_path="best_model.pth",
        use_im_loss=False,  # Added toggle for the IM Loss experiment
        lambda_im=2.0
):
    """
    Training, validation, and benchmarking loop.

    This function handles:
    - Training with Spike Regularization (IM Loss)
    - Convergence Tracking
    - Early Stopping (Patience)
    - Checkpointing (saving best model)
    - Final Benchmark on Test Set
    - Exporting results to JSON
    """

    # Initialize Metrics & Tracker
    history = {
        'train_loss': [], 'train_acc': [], 'val_acc': [], 'spike_rate': [], 'reg_loss': []
    }
    convergence_tracker = ConvergenceSpeedTracker(
        target_accuracy=85.0)  # here we might need to change this to 80%

    best_val_acc = 0.0
    epochs_no_improve = 0

    # Initialize your custom unified Loss - so the IM loss ... change the lambda if necessary
    loss_engine = LossFunctions(lambda_im=lambda_im, v_th=1.0).to(device)

    # Automatically detect if we are running the Spiking or Non-Spiking experiment
    output_type = getattr(model, 'output_type', 'spiking')

    # Initialize Mixed Precision Scaler for RTX 4070 Ti acceleration
    use_amp = (device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 2. Main Training Loop
    for epoch in range(epochs):
        convergence_tracker.start_epoch()

        # --- TRAINING PHASE
        model.train()

        # --- OPTIMIZATION 1: Accumulate running totals on GPU tensors (No .item() syncs inside the loop!)
        train_loss_epoch = torch.tensor(0.0, device=device)
        spike_rate_epoch = torch.tensor(0.0, device=device)
        reg_loss_epoch = torch.tensor(0.0, device=device)
        correct_train = torch.tensor(0, device=device)
        total_train = 0

        for spikes, labels in train_loader:
            spikes, labels = spikes.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            # Reset Gradients using slightly faster memory release than standard zero_grad()
            optimizer.zero_grad(set_to_none=True)

            # --- OPTIMIZATION 2: Automatic Mixed Precision (AMP) Forward Pass
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                # Forward Pass: Request metrics for multi-layer spike extraction
                output, mems, hidden_spikes = model(spikes, return_metrics=True)

                # --- Training Accuracy Calculation ---
                # Sum spikes over time if spiking output, otherwise just take the continuous logits
                if output_type == "spiking":
                    output_sum = torch.sum(output, dim=0)
                    predicted = torch.argmax(output_sum, dim=1)
                else:
                    predicted = torch.argmax(output, dim=1)

                correct_train += (predicted == labels).sum()
                total_train += labels.size(0)

                # --- Multi-Layer Spike Aggregation ---
                # Concatenate spikes from all layers [T, B, Total_Hidden_Neurons]
                # to handle 1, 2, or 3+ hidden layers dynamically
                all_spikes = torch.cat(hidden_spikes, dim=2)

                # Calculate Spike Rate (Average activity across all layers)
                spike_rate_epoch += torch.mean(all_spikes.float())

                # --- DYNAMIC LOSS ROUTING (The 3x3 Experiment Logic) ---
                if output_type == "non_spiking":
                    # Config 1: Continuous Logit Output (No IM Loss)
                    total_loss = loss_engine.non_spiking_standard_loss(output, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)

                elif output_type == "spiking" and not use_im_loss:
                    # Config 2: Spiking Output (Standard Cross Entropy, No IM Loss)
                    total_loss = loss_engine.spiking_standard_loss(output, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)

                elif output_type == "spiking" and use_im_loss:
                    # Config 3: Spiking Output WITH Information Maximization Loss
                    # Compute once, use for both total_loss and metrics tracking
                    base_loss = loss_engine.spiking_standard_loss(output, labels)
                    im_penalty = loss_engine._compute_im_loss(mems)
                    reg_loss_val = loss_engine.lambda_im * im_penalty
                    total_loss = base_loss + reg_loss_val

            # Backward Pass with AMP Scaling
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_epoch += total_loss.detach()
            reg_loss_epoch += reg_loss_val.detach()

        # --- FINAL EPOCH SYNC: Execute a single CPU sync per epoch instead of 256
        num_batches = len(train_loader)
        train_acc_epoch = (100.0 * correct_train.item()) / total_train
        epoch_loss_float = train_loss_epoch.item() / num_batches
        epoch_sr_float = spike_rate_epoch.item() / num_batches
        epoch_reg_float = reg_loss_epoch.item() / num_batches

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
        history['train_loss'].append(epoch_loss_float)
        history['train_acc'].append(train_acc_epoch)
        history['val_acc'].append(val_acc)
        history['spike_rate'].append(epoch_sr_float)
        history['reg_loss'].append(epoch_reg_float)

        convergence_tracker.end_epoch(epoch, val_acc)

        # --- EARLY STOPPING & CHECKPOINTING
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
            print(f"Epoch {epoch}: Saved new best model (Val Acc: {val_acc:.2f}%)")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}!")
            break

        print(
            f"Epoch {epoch} | Loss: {epoch_loss_float:.4f} | Train Acc: {train_acc_epoch:.2f}% | Val Acc: {val_acc:.2f}% | SpikeRate: {epoch_sr_float:.4f}"
        )

    # 3. FINAL BENCHMARK
    print("Training complete. Running final test benchmark...")
    model.load_state_dict(torch.load(save_path))
    test_acc = evaluate_model(model, test_loader, device)

    # 4. Generate Report
    report = convergence_tracker.get_benchmark_report()
    report["Final Test Accuracy"] = test_acc
    report["Peak Validation Accuracy"] = best_val_acc

    # 5. Export to JSON DYNAMICALLY
    results = {"history": history, "report": report}

    # Save the JSON with the exact same name as the weights, but with .json extension
    # This prevents overwriting and keeps all experiments neatly organized in your results folder.
    json_save_path = save_path.replace(".pth", ".json")

    with open(json_save_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Benchmark Report Saved to {json_save_path}. Final Test Accuracy: {test_acc:.2f}%")
    return history, report, best_val_acc

