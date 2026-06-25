import torch
import torch.nn as nn
from src.baseline.lif_neuron import LIFNeuron


class TwoLayerSNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, tau_decay=0.8, v_th=1.0, surrogate='superspike'): # tau_decay: membran potential
        super(TwoLayerSNN, self).__init__()
        
        # 1. Synaptic Layers (Linear Transformations) (input layer: fc1)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        
        # 2. Spiking Layers (hidden layer lif1)
        self.lif1 = LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate)
        
        # For the baseline "Spiking Output", this remains a LIF neuron. (output layer: fc2, lif2)
        # For the "Non-Spiking Output" baseline, you would simply bypass this or use a standard LeakyReLU.
        self.lif2 = LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate)

        # Save tau_decay for the non-spiking Leaky Integrator mode
        self.tau_decay = tau_decay

    """
        parameter explaination:

        1. Output Spikes: spikes2
        2. Hidden Layer Spikes: spikes1
        3. Output Membrane Potential: mem2
        4. Hidden Membrane Potential mem1
    """
    # def forward(self, x, return_hidden_mem=False): # x: raw input dataset
    #     """
    #     x shape expected: [Time_steps, Batch_size, input_size]
    #     """
    #     # PyTorch nn.Linear automatically applies to the last dimension, 
    #     # seamlessly handling our 3D [Time, Batch, Features] tensors.
        
    #     # --- Layer 1 (Hidden) ---
    #     current1 = self.fc1(x) # The input data passes through the first set of synaptic weights. This generates a continuous electrical "current."
        
    #     # We extract the membrane potential (mem1) because the IM-Loss paper states
    #     # the loss is calculated on the intermediate layers, NOT the output layer.
    #     spikes1, mem1 = self.lif1(current1, return_mem=True) # This is your hidden layer of spiking neurons. It takes that continuous current and builds up a "membrane voltage" (mem1). Whenever that voltage hits a threshold, the neuron fires a discrete spike (spikes1). We save mem1 because the paper specifically states that the IM-Loss must be calculated using the hidden layer's voltage.
        
    #     # --- Layer 2 (Output) ---
    #     current2 = self.fc2(spikes1) # Those discrete 1s and 0s from the hidden layer now pass through the second set of synaptic weights, generating a new current.
    #     spikes2, mem2 = self.lif2(current2, return_mem=True) # This is your final output layer. It takes the second current, builds up its own voltage (mem2), and fires final output spikes (spikes2).
        
    #     # We now return mem2 (for Model A) and mem1 (for Phase 2 IM-Loss)
    #     if return_hidden_mem:
    #         return spikes2, mem2, mem1 # We need spikes2 to calculate accuracy, mem2 for your non-spiking baselines, and mem1 for your upcoming IM-Loss.
        
    #     return spikes2, mem2

    # If we are running the non_spiking baseline, the final layer should not be a LIF neuron. If it acts like a LIF neuron, its voltage will constantly reset, which ruins the continuous accumulation of "evidence" (membrane potential) over time. For a non-spiking output, we want a Leaky Integrator (LI)—a neuron that leaks voltage over time but never actually fires a spike or resets.
    def forward(self, x, spiking_output=True):
        time_steps = x.size(0)
        
        # --- Layer 1 (Hidden) ---
        current1 = self.fc1(x)
        spikes1, mem1 = self.lif1(current1, return_mem=True)
        
        # --- Layer 2 (Output) ---
        current2 = self.fc2(spikes1)
        
        # DYNAMIC SWITCH
        if spiking_output:
            # Condition 2 & Phase 2: Fully Spiking Output
            spikes2, mem2 = self.lif2(current2, return_mem=True)
            return spikes2, mem2, mem1
            
        else:
            # Condition 1: Non-Spiking Output (Leaky Integrator without threshold/spikes)
            mem2_outputs = []
            mem = torch.zeros_like(current2[0])
            
            for t in range(time_steps):
                mem = (self.tau_decay * mem) + current2[t]
                mem2_outputs.append(mem)
                
            mem2_stacked = torch.stack(mem2_outputs, dim=0)
            
            # We return empty spikes because the network isn't spiking
            empty_spikes = torch.zeros_like(mem2_stacked)
            return empty_spikes, mem2_stacked, mem1
        


# ==========================================
# GPU Setup & Test Run for your RTX 4070 Ti
# ==========================================
# if __name__ == "__main__":
#     # Check for CUDA to utilize the 4070 Ti
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")

#     # Hyperparameters
#     TIME_STEPS = 100
#     BATCH_SIZE = 32
#     INPUT_FEATURES = 784  # e.g., flattened MNIST
#     HIDDEN_UNITS = 256 
#     OUTPUT_CLASSES = 10

#     # Initialize Model and move to GPU
#     model = TwoLayerSNN(
#         input_size=INPUT_FEATURES, 
#         hidden_size=HIDDEN_UNITS, 
#         output_size=OUTPUT_CLASSES
#     ).to(device)

#     # Create dummy input data and move to GPU
#     # Shape: [Time_steps, Batch_size, Features]
#     dummy_input = torch.rand(TIME_STEPS, BATCH_SIZE, INPUT_FEATURES).to(device)

#     # Forward Pass
#     print("Running forward pass...")
#     out_spikes, out_mem, hidden_mem = model(dummy_input, return_hidden_mem=True)

#     print(f"Output Spikes Shape: {out_spikes.shape} (Expected: [{TIME_STEPS}, {BATCH_SIZE}, {OUTPUT_CLASSES}])")
#     print(f"Output Mem Shape: {out_mem.shape} (Expected: [{TIME_STEPS}, {BATCH_SIZE}, {OUTPUT_CLASSES}])")
#     print(f"Hidden Membrane Potential Shape: {hidden_mem.shape} (Expected: [{TIME_STEPS}, {BATCH_SIZE}, {HIDDEN_UNITS}])")
#     print("Forward pass successful on GPU!")

