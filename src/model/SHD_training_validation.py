import torch
import json
import numpy as np
from convergence_speed import ConvergenceSpeedTracker
from accuracy_calc_eval import evaluate_model
from src.loss_functions import LossFunctions


def train_model(
        model,  # the rSNN being trained
        train_loader,  # loads the training set
        val_loader,  # loads the validation set
        test_loader,  # loads the benchmarking set
        optimizer,  # updates model weights
        scheduler,  # learning rate scheduler
        device,
        epochs=100,
        patience=10,  # early stopping patience
        save_path="best_model.pth",
        use_im_loss=False,
        lambda_im=2.0
):
    """
    Training, validation, and benchmarking loop.
    Strictly calculates Spike Rate across all hidden recurrent layers.
    """

    # Initialize Metrics & Tracker
    history = {
        'train_loss': [], 'train_acc': [], 'val_acc': [], 'spike_rate': [], 'reg_loss': []
    }
    convergence_tracker = ConvergenceSpeedTracker(target_accuracy=85.0)

    best_val_acc = 0.0
    epochs_no_improve = 0

    # Initialize custom loss engine
    loss_engine = LossFunctions(lambda_im=lambda_im, v_th=1.0).to(device)

    # Detect operational mode
    output_type = getattr(model, 'output_type', 'spiking')

    # Initialize Mixed Precision Scaler using modern PyTorch syntax
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # Main Training Loop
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
                # Always return metrics to capture hidden layer spiking dynamics
                output, mems, hidden_spikes = model(spikes, return_metrics=True)

                # --- Training Accuracy Calculation ---
                if output_type == "spiking":
                    output_sum = torch.sum(output, dim=0)
                    predicted = torch.argmax(output_sum, dim=1)
                else:
                    predicted = torch.argmax(output, dim=1)

                correct_train += (predicted == labels).sum()
                total_train += labels.size(0)

                # --- Hidden Layer Spike Rate Calculation ---
                # Concatenate all hidden layers along neuron dimension [Time, Batch, Total_Hidden_Neurons]
                if hidden_spikes is not None and len(hidden_spikes) > 0:
                    all_hidden = torch.cat(hidden_spikes, dim=2)
                    spike_rate_epoch += torch.mean(all_hidden.float()).detach()

                # --- Dynamic Loss Routing ---
                if output_type == "non_spiking":
                    total_loss = loss_engine.non_spiking_standard_loss(output, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)
                elif output_type == "spiking" and not use_im_loss:
                    total_loss = loss_engine.spiking_standard_loss(output, labels)
                    reg_loss_val = torch.tensor(0.0, device=device)
                elif output_type == "spiking" and use_im_loss:
                    base_loss = loss_engine.spiking_standard_loss(output, labels)
                    im_penalty = loss_engine._compute_im_loss(mems)
                    reg_loss_val = loss_engine.lambda_im * im_penalty
                    total_loss = base_loss + reg_loss_val

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_epoch += total_loss.detach()
            reg_loss_epoch += reg_loss_val.detach()

        # Final Epoch Averages
        num_batches = len(train_loader)
        train_acc_epoch = (100.0 * correct_train.item()) / total_train
        epoch_loss_float = train_loss_epoch.item() / num_batches
        epoch_sr_float = spike_rate_epoch.item() / num_batches
        epoch_reg_float = reg_loss_epoch.item() / num_batches

        # Validation Phase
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

        # Early Stopping & Checkpointing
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
            f"Epoch {epoch} | Loss: {epoch_loss_float:.4f} | Train Acc: {train_acc_epoch:.2f}% | Val Acc: {val_acc:.2f}% | Hidden SpikeRate: {epoch_sr_float:.4f}"
        )

    # Final Benchmark
    print("Training complete. Running final test benchmark...")
    model.load_state_dict(torch.load(save_path))
    test_acc = evaluate_model(model, test_loader, device)

    report = convergence_tracker.get_benchmark_report()
    report["Final Test Accuracy"] = test_acc
    report["Peak Validation Accuracy"] = best_val_acc

    results = {"history": history, "report": report}
    json_save_path = save_path.replace(".pth", ".json")

    with open(json_save_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Benchmark Report Saved to {json_save_path}. Final Test Accuracy: {test_acc:.2f}%")
    return history, report, best_val_acc

