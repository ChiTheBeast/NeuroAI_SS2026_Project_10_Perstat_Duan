import torch
import torch.nn as nn
import torch.optim as optim
from src.baseline.randman_dataset import get_randman_loaders # Your file from Step 2
from src.baseline.two_layer_MLP import TwoLayerSNN         # Assuming you saved the model here
from src.eval_acc_and_speed import evaluate_model, ConvergenceSpeedTracker # Injecting your utilities!
from src.loss_functions import LossFunctions

# def train_baseline(experiment_mode="spiking_rate", epochs=15, seed=42):
def train_baseline(experiment_mode="spiking_rate", epochs=15):
    """
    experiment_mode options: 
      - "spiking_rate" (Model B)
      - "non_spiking_max" (Model A.1)
      - "non_spiking_mean" (Model A.2)
    """
    # print(f"\n--- Starting Training: {experiment_mode.upper()} ---")

    # # eval utality
    # print(f"\n{'='*40}")
    # print(f" STARTING EXPERIMENT: {experiment_mode.upper()}")
    # print(f"{'='*40}")

    # Lock down the randomness for this specific run
    # set_seed(seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    BATCH_SIZE = 64
    TIME_STEPS = 50 # Reduced slightly for faster baseline testing
    train_loader, val_loader, test_loader, features = get_randman_loaders(batch_size=BATCH_SIZE, time_steps=TIME_STEPS)
    
    # 2. Initialize Model & Optimizer
    model = TwoLayerSNN(input_size=features, hidden_size=128, output_size=10).to(device) # create new brain (reset)
    # criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3) # Learning Rate is Standard, Not Optimized: standard Adam optimizer with a learning rate of 1e-3. While safe, this often means the network takes small, careful steps. Reaching 85% on a dataset this complex with this architecture would likely require 100+ epochs, not 15.
    
    # Initialize the new Unified Loss Engine
    loss_engine = LossFunctions(lambda_im=2.0, v_th=1.0)
    # # 3. Training Loop
    # for epoch in range(epochs):
    #     model.train()
    #     running_loss = 0.0
    #     correct = 0
    #     total = 0
        
    #     for x_batch, y_batch in train_loader:
    #         x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    #         x_batch = x_batch.transpose(0, 1) # [Time, Batch, Features]
            
    #         optimizer.zero_grad()
            
    #         # Forward pass
    #         out_spikes, out_mem = model(x_batch)
            
    #         # --- APPLY THE CHOSEN LOSS FORMALISM ---
    #         if experiment_mode == "spiking_rate":
    #             # Average spikes over time: shape becomes [Batch, Classes]
    #             network_output = torch.mean(out_spikes, dim=0) 
                
    #         elif experiment_mode == "non_spiking_max":
    #             # Max membrane potential over time: shape becomes [Batch, Classes]
    #             network_output, _ = torch.max(out_mem, dim=0)
                
    #         elif experiment_mode == "non_spiking_mean":
    #             # Mean membrane potential over time: shape becomes [Batch, Classes]
    #             network_output = torch.mean(out_mem, dim=0)
                
    #         else:
    #             raise ValueError("Invalid experiment mode")
            
    #         # Calculate Loss & Backpropagate
    #         loss = criterion(network_output, y_batch)
    #         loss.backward()
    #         optimizer.step()
            
    #         running_loss += loss.item()
            
    #         # Calculate Training Accuracy
    #         _, predicted = network_output.max(1)
    #         total += y_batch.size(0)
    #         correct += predicted.eq(y_batch).sum().item()
            
    #     train_acc = 100. * correct / total
    #     print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Acc: {train_acc:.2f}%")

    # Initialize the convergence tracker (aiming for 85% accuracy)
    tracker = ConvergenceSpeedTracker(target_accuracy=85.0)

    # # Map the experiment mode to the correct flags
    # is_spiking = True if experiment_mode == "spiking_rate" else False
    # eval_type = "spiking" if experiment_mode == "spiking_rate" else "linear_mean"

    # We now have 3 modes!
    is_spiking = False if experiment_mode == "non_spiking_mean" else True
    eval_type = "linear_mean" if experiment_mode == "non_spiking_mean" else "spiking"

    # # Trackers for our new metrics
    # history_loss = []
    # hidden_spike_rates = []
    # output_spike_rates = []

    # Dictionary to hold all our crucial metrics
    metrics = {
        "accuracy_history": [],
        "loss_history": [],
        "hidden_spike_rate": [],
        "output_spike_rate": [],
        "final_test_accuracy": 0.0,
        "training_time": 0.0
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
        
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            x_batch = x_batch.transpose(0, 1) 
            
            optimizer.zero_grad()
            
            # forward pass: pass our dynamic flag to the network
            # out_spikes, out_mem, hid_spikes, _ = model(x_batch, spiking_output=is_spiking)     
            out_spikes, out_mem, hid_spikes, hid_mem = model(x_batch, spiking_output=is_spiking)

            # if experiment_mode == "spiking_rate":
            #     # THE FIX: Use .sum() instead of .mean() for strong gradients!
            #     network_output = out_spikes.sum(dim=0) 
            # elif experiment_mode == "non_spiking_mean":
            #     network_output = out_mem.mean(dim=0)
            
            # ==========================================
            # APPLY THE LOSS ENGINE DYNAMICALLY
            # ==========================================
            if experiment_mode == "non_spiking_mean":
                # Out_mem is bounded by time, so we average it over time first
                logits = out_mem.mean(dim=0) 
                loss = loss_engine.non_spiking_standard_loss(logits, y_batch)
                
            elif experiment_mode == "spiking_rate":
                loss = loss_engine.spiking_standard_loss(out_spikes, y_batch)
                
            elif experiment_mode == "spiking_im":
                # We strictly pass ONLY hid_mem (as a list) as per the paper's instructions!
                loss = loss_engine.spiking_im_loss(out_spikes, [hid_mem], y_batch)

            # loss = criterion(network_output, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            # --- SPIKE RATE CALCULATION ---
            # mathematical mean of binary tensor = firing probability
            total_hidden_sr += hid_spikes.mean().item()
            if is_spiking:
                total_out_sr += out_spikes.mean().item()

        # 2. Evaluate on VALIDATION Set
        val_acc = evaluate_model(model, val_loader, device, output_type=eval_type, time_dim=0)
        tracker.end_epoch(epoch + 1, val_acc)
        
        # test_acc = evaluate_model(model, test_loader, device, output_type=eval_type, time_dim=0) # test against the Test Loader for the baseline
        # tracker.end_epoch(epoch + 1, test_acc)         # Stop the timer and log the accuracy!
        
        # 3. Log epoch metrics
        avg_loss = running_loss / len(train_loader)
        metrics["loss_history"].append(avg_loss)
        metrics["accuracy_history"].append(val_acc)
        metrics["hidden_spike_rate"].append((total_hidden_sr / len(train_loader)) * 100)
        metrics["output_spike_rate"].append((total_out_sr / len(train_loader)) * 100)
        
        print(f"  Epoch [{epoch+1:02d}/{epochs}] | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}% | Hidden Firing Rate: {metrics['hidden_spike_rate'][-1]:.2f}%")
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

    # 4. Final Unbiased TEST Set Evaluation
    metrics["final_test_accuracy"] = evaluate_model(model, test_loader, device, output_type=eval_type, time_dim=0)
    # metrics["training_time"] = tracker.get_benchmark_report()["Total Training Duration"]
    metrics["training_time"] = sum(tracker.time_history)
    
    return metrics
        
#         print(f"Epoch [{epoch+1:02d}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Test Acc: {test_acc:.2f}%")

#     print(f"\n[BENCHMARK REPORT: {experiment_mode.upper()}]")
#     for key, value in tracker.get_benchmark_report().items():
#         print(f"  - {key}: {value}")

# if __name__ == "__main__":
#     # Test all three baselines!
#     # train_baseline(experiment_mode="non_spiking_max")
#     train_baseline(experiment_mode="non_spiking_mean")
#     train_baseline(experiment_mode="spiking_rate")