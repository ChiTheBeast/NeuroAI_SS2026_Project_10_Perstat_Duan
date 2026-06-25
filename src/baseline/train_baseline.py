import torch
import torch.nn as nn
import torch.optim as optim
from src.baseline.randman_dataset import get_randman_loaders # Your file from Step 2
from src.baseline.two_layer_MLP import TwoLayerSNN         # Assuming you saved the model here
from src.eval_acc_and_speed import evaluate_model, ConvergenceSpeedTracker # Injecting your utilities!

def train_baseline(experiment_mode="spiking_rate", epochs=15):
    """
    experiment_mode options: 
      - "spiking_rate" (Model B)
      - "non_spiking_max" (Model A.1)
      - "non_spiking_mean" (Model A.2)
    """
    # print(f"\n--- Starting Training: {experiment_mode.upper()} ---")

    # eval utality
    print(f"\n{'='*40}")
    print(f" STARTING EXPERIMENT: {experiment_mode.upper()}")
    print(f"{'='*40}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    BATCH_SIZE = 64
    TIME_STEPS = 50 # Reduced slightly for faster baseline testing
    train_loader, val_loader, test_loader, features = get_randman_loaders(batch_size=BATCH_SIZE, time_steps=TIME_STEPS)
    
    # 2. Initialize Model & Optimizer
    model = TwoLayerSNN(input_size=features, hidden_size=128, output_size=10).to(device) # create new brain (reset)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3) # Learning Rate is Standard, Not Optimized: standard Adam optimizer with a learning rate of 1e-3. While safe, this often means the network takes small, careful steps. Reaching 85% on a dataset this complex with this architecture would likely require 100+ epochs, not 15.
    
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

    # Map the experiment mode to the correct flags
    is_spiking = True if experiment_mode == "spiking_rate" else False
    eval_type = "spiking" if experiment_mode == "spiking_rate" else "linear_mean"
    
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

    for epoch in range(epochs):
        tracker.start_epoch()
        model.train()
        running_loss = 0.0
        
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            x_batch = x_batch.transpose(0, 1) 
            
            optimizer.zero_grad()
            
            # Pass our dynamic flag to the network
            out_spikes, out_mem, _ = model(x_batch, spiking_output=is_spiking)
            
            if experiment_mode == "spiking_rate":
                # THE FIX: Use .sum() instead of .mean() for strong gradients!
                network_output = out_spikes.sum(dim=0) 
            elif experiment_mode == "non_spiking_mean":
                network_output = out_mem.mean(dim=0)
            
            loss = criterion(network_output, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # --- Evaluate the Model --- 
        # test against the Test Loader for the baseline
        test_acc = evaluate_model(model, test_loader, device, output_type=eval_type, time_dim=0)
        
        # Stop the timer and log the accuracy!
        tracker.end_epoch(epoch + 1, test_acc)
        
        # print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Test Acc: {test_acc:.2f}%")
        print(f"Epoch [{epoch+1:02d}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Test Acc: {test_acc:.2f}%")

    print(f"\n[BENCHMARK REPORT: {experiment_mode.upper()}]")
    for key, value in tracker.get_benchmark_report().items():
        print(f"  - {key}: {value}")

if __name__ == "__main__":
    # Test all three baselines!
    # train_baseline(experiment_mode="non_spiking_max")
    train_baseline(experiment_mode="non_spiking_mean")
    train_baseline(experiment_mode="spiking_rate")