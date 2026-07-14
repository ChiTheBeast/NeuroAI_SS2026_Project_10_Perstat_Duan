import copy
import torch
import torch.nn as nn
import torch.optim as optim
# from src.baseline.randman_dataset import get_randman_loaders # Your file from Step 2
from src.MLP.two_layer_MLP import TwoLayerSNN         # Assuming you saved the model here
from src.MLP.eval_acc_and_speed import evaluate_model, ConvergenceSpeedTracker # Injecting your utilities!
from src.MLP.loss_functions import LossFunctions
from src.evaluation_metrics import NetworkDiagnostics

# def train_baseline(experiment_mode="spiking_rate", epochs=15):
def train_baseline(
        experiment_mode, 
        epochs, 
        train_loader, 
        val_loader, 
        test_loader, 
        features, 
        lambda_im=0.1,
        patience=10,          # Patience epoch threshold
        tau_hidden=0.85,      # Decoupled hidden decay
        tau_output=0.75       # Decoupled output decay
):
    """
    experiment_mode options: 
      - "non_spiking_last" (Model A)
      - "spiking_rate" (Model B)
      - " spiking_with_IM_loss (Model C)
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Initialize Model & Optimizer
    model = TwoLayerSNN(
        input_size=features, 
        hidden_size=128, 
        output_size=10,
        tau_hidden=tau_hidden, # <--- UPDATED
        tau_output=tau_output  # <--- UPDATED
    ).to(device) # create new brain (reset)
    # criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3) # Learning Rate is Standard, Not Optimized: standard Adam optimizer with a learning rate of 1e-3. While safe, this often means the network takes small, careful steps. Reaching 85% on a dataset this complex with this architecture would likely require 100+ epochs, not 15.
    
    # Initialize the new Unified Loss Engine
    loss_engine = LossFunctions(lambda_im=lambda_im, v_th=1.0)

    # Initialize the convergence tracker (aiming for 85% accuracy)
    tracker = ConvergenceSpeedTracker(target_accuracy=85.0)

    # # Map the experiment mode to the correct flags
    # is_spiking = True if experiment_mode == "spiking_rate" else False
    # eval_type = "spiking" if experiment_mode == "spiking_rate" else "linear_mean"

    # We now have 3 modes!
    # is_spiking = False if experiment_mode == "non_spiking_mean" else True
    # eval_type = "linear_mean" if experiment_mode == "non_spiking_mean" else "spiking"

    # is_spiking = False if experiment_mode == "non_spiking_mean" else True
    # eval_type = "linear_mean" if experiment_mode == "non_spiking_mean" else "spiking"
    # <--- SUPERVISOR FIX: Setup evaluation type
    # is_spiking = False if experiment_mode == "non_spiking_max" else True
    # eval_type = "linear_max" if experiment_mode == "non_spiking_max" else "spiking"
    is_spiking = False if experiment_mode == "non_spiking_last" else True
    eval_type = "linear_last" if experiment_mode == "non_spiking_last" else "spiking"

    # --- PATIENCE TRACKING VARIABLES ---
    best_val_acc = -1.0
    best_model_weights = None
    patience_counter = 0

    # Dictionary to hold all our crucial metrics
    metrics = {
        "train_acc_history": [],
        "val_acc_history": [],
        "loss_history": [],
        "hidden_spike_rate": [],
        "output_spike_rate": [],
        # Deep Diagnostic Histories over Epochs:
        "sparsity_history": [],
        "entropy_history": [],
        "dead_neurons_history": [],
        "final_test_accuracy": 0.0,
        "training_time": 0.0,
        "stopped_epoch": epochs
    }
    
    # # Determine the evaluation mode for your colleague's function
    # if experiment_mode == "spiking_rate":
    #     eval_type = "spiking"
    # # elif experiment_mode == "non_spiking_max":
    # #     eval_type = "linear_max"
    # elif experiment_mode == "non_spiking_mean":
    #     eval_type = "linear_mean"

    # # 3. Training Loop
    # for epoch in range(epochs):
    #     tracker.start_epoch() # Start the timer!
    #     model.train()
    #     running_loss = 0.0
        
    #     for x_batch, y_batch in train_loader:
    #         x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    #         x_batch = x_batch.transpose(0, 1) # [Time, Batch, Features]
            
    #         optimizer.zero_grad()
    #         out_spikes, out_mem = model(x_batch)
            
    #         # --- APPLY THE CHOSEN LOSS FORMALISM ---
    #         if experiment_mode == "spiking_rate":
    #             network_output = torch.mean(out_spikes, dim=0) 
    #         elif experiment_mode == "non_spiking_max":
    #             network_output, _ = torch.max(out_mem, dim=0)
    #         elif experiment_mode == "non_spiking_mean":
    #             network_output = torch.mean(out_mem, dim=0)
    #         else:
    #             raise ValueError("Invalid experiment mode")
            
    #         loss = criterion(network_output, y_batch)
    #         loss.backward()
    #         optimizer.step()
    #         running_loss += loss.item()

    # training loop
    for epoch in range(epochs):
        tracker.start_epoch()
        model.train()
        running_loss = 0.0

    # Track spikes to calculate the Mean Firing Rate
        total_hidden_sr = 0.0
        total_out_sr = 0.0
        train_correct = 0 # <--- ADDED 
        train_total = 0   # <--- ADDED
        
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            x_batch = x_batch.transpose(0, 1) 
            
            optimizer.zero_grad()
            
            # forward pass: pass our dynamic flag to the network
            out_spikes, out_mem, hid_spikes, hid_mem = model(x_batch, spiking_output=is_spiking)

            
            # ==========================================
            # APPLY THE LOSS ENGINE DYNAMICALLY
            # ==========================================
            # if experiment_mode == "non_spiking_mean":
            #     # Out_mem is bounded by time, so we average it over time first
            #     logits = out_mem.mean(dim=0) 
            #     # logits = out_mem.sum(dim=0) # <--- Now both use .sum()
            #     loss = loss_engine.non_spiking_standard_loss(logits, y_batch)
            #     # loss = loss_engine.non_spiking_standard_loss(out_mem, y_batch)

            #     # Grab the last timestep [-1] and multiply by 10.0.
            #     # logits = out_mem[-1] * 10.0 
            #     # loss = loss_engine.non_spiking_standard_loss(logits, y_batch)
            #     _, predicted = logits.max(1)

            # if experiment_mode == "non_spiking_max":
            #     # <--- SUPERVISOR FIX: Max over time!
            #     logits, _ = out_mem.max(dim=0) 
            #     loss = loss_engine.non_spiking_standard_loss(logits, y_batch)
            #     _, predicted = logits.max(1)
            if experiment_mode == "non_spiking_last":
                # <--- FIX: Grab the final timestep to force BPTT!
                logits = out_mem[-1] 
                loss = loss_engine.non_spiking_standard_loss(logits, y_batch)
                _, predicted = logits.max(1)
            elif experiment_mode == "spiking_rate":
                spike_counts = out_spikes.sum(dim=0)
                loss = loss_engine.spiking_standard_loss(out_spikes, y_batch)
                _, predicted = spike_counts.max(1)
            elif experiment_mode == "spiking_im":
                spike_counts = out_spikes.sum(dim=0)
                # We strictly pass ONLY hid_mem (as a list) as per the paper's instructions!
                loss = loss_engine.spiking_im_loss(out_spikes, [hid_mem], y_batch)
                _, predicted = spike_counts.max(1)

            # loss = criterion(network_output, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()

            # --- SPIKE RATE CALCULATION ---
            # mathematical mean of binary tensor = firing probability
            total_hidden_sr += hid_spikes.mean().item()
            if is_spiking:
                total_out_sr += out_spikes.mean().item()

        # Calculate Epoch Training Accuracy
        train_acc = 100. * train_correct / train_total
        metrics["train_acc_history"].append(train_acc)
        
        # --- VALIDATION EVALUATION & DIAGNOSTICS PROFILING ---
        val_acc = evaluate_model(model, val_loader, device, output_type=eval_type, time_dim=0)
        tracker.end_epoch(epoch + 1, val_acc)
        
        # test_acc = evaluate_model(model, test_loader, device, output_type=eval_type, time_dim=0) # test against the Test Loader for the baseline
        # tracker.end_epoch(epoch + 1, test_acc)         # Stop the timer and log the accuracy!

        # Profile population diagnostics on validation set
        diag = NetworkDiagnostics(num_neurons=128)
        model.eval()
        with torch.no_grad():
            val_input_spikes = 0
            for val_x, _ in val_loader:
                val_x = val_x.to(device).transpose(0, 1)
                val_input_spikes += val_x.sum().item()
                _, _, v_hid_spikes, v_hid_mem = model(val_x, spiking_output=is_spiking)
                diag.update(v_hid_spikes, v_hid_mem)
                
        diag_stats = diag.get_metrics(val_input_spikes, features, 10, len(val_loader.dataset), x_batch.size(0))
        
        # 3. Log epoch metrics
        avg_loss = running_loss / len(train_loader)
        metrics["loss_history"].append(avg_loss)
        metrics["val_acc_history"].append(val_acc)
        metrics["hidden_spike_rate"].append((total_hidden_sr / len(train_loader)) * 100)
        metrics["output_spike_rate"].append((total_out_sr / len(train_loader)) * 100)

        metrics["sparsity_history"].append(diag_stats["sparsity"] * 100)
        metrics["entropy_history"].append(diag_stats["population_entropy"])
        metrics["dead_neurons_history"].append(diag_stats["zero_output_fraction"] * 100)
        
        if (epoch + 1) % 10 == 0 or (epoch + 1) == epochs:
            print(f"  Epoch [{epoch+1:02d}/{epochs}] | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.2f}% | Hidden Firing Rate: {metrics['hidden_spike_rate'][-1]:.2f}%")
    
        # --- PATIENCE CHECK ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [INFO] Early stopping triggered at Epoch {epoch+1} (No improvement for {patience} epochs).")
                metrics["stopped_epoch"] = epoch + 1
                break

    # # Extract the peak accuracy from the report to return to main.py
    # report = tracker.get_benchmark_report()
    # peak_acc = float(report["Peak Accuracy Achieved"].replace("%", ""))
    
    # # Compile the final results dictionary
    # results = {
    #     "accuracy_history": tracker.accuracy_history,
    #     "loss_history": history_loss,
    #     "avg_hidden_spike_rate": sum(hidden_spike_rates) / epochs,
    #     "avg_output_spike_rate": sum(output_spike_rates) / epochs,
    #     "report": tracker.get_benchmark_report()
    # }

    # return peak_acc

    # return results

    # 3. Restore absolute best checkpoint weights before testing
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    # 4. Final Unbiased TEST Set Evaluation
    metrics["final_test_accuracy"] = evaluate_model(model, test_loader, device, output_type=eval_type, time_dim=0)
    metrics["final_val_accuracy"] = evaluate_model(model, val_loader, device, output_type=eval_type, time_dim=0)
    # metrics["training_time"] = tracker.get_benchmark_report()["Total Training Duration"]
    metrics["training_time"] = sum(tracker.time_history)

    # <--- ADDED: Prints Test Acc immediately after finishing/early stopping
    print(f"  [INFO] Training Complete! Best Val Accuracy: {metrics['final_val_accuracy']:.2f}% | Best Test Acc: {metrics['final_test_accuracy']:.2f}%")
    
    return metrics, model
        
#         print(f"Epoch [{epoch+1:02d}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Test Acc: {test_acc:.2f}%")

#     print(f"\n[BENCHMARK REPORT: {experiment_mode.upper()}]")
#     for key, value in tracker.get_benchmark_report().items():
#         print(f"  - {key}: {value}")

# if __name__ == "__main__":
#     # Test all three baselines!
#     # train_baseline(experiment_mode="non_spiking_max")
#     train_baseline(experiment_mode="non_spiking_mean")
#     train_baseline(experiment_mode="spiking_rate")