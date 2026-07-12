import torch
import torch.nn as nn
import math
from src.MLP.lif_neuron import LIFNeuron


class TwoLayerSNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, tau_hidden=0.85, tau_output=0.75, v_th=1.0, surrogate='superspike'): # tau_decay: membran potential
        super(TwoLayerSNN, self).__init__()
        
        # 1. Synaptic Layers (Linear Transformations) (input layer: fc1)
        self.fc1 = nn.Linear(input_size, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, output_size, bias=True)
        
        # 2. Spiking Layers (hidden layer lif1)
        self.lif1 = LIFNeuron(tau_decay=tau_hidden, v_th=v_th, surrogate_method=surrogate)
        
        # For the baseline "Spiking Output", this remains a LIF neuron. (output layer: fc2, lif2)
        # For the "Non-Spiking Output" baseline, you would simply bypass this or use a standard LeakyReLU.
        self.lif2 = LIFNeuron(tau_decay=tau_output, v_th=v_th, surrogate_method=surrogate)

        # Save tau_decay for the non-spiking Leaky Integrator mode
        self.tau_output = tau_output

        # Call our dynamically scaled weight initializer
        self._initialize_weights()        

    def _initialize_weights(self):

        """
        Initializes weights using the SpyTorch variance scaling method.
        This ensures the initial membrane potentials have enough variance 
        to cross the firing threshold (v_th) without causing network saturation.
        """
    
        weight_scale = 1.0  # Multiplier to tune initial firing rate if needed

        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Dynamically calculate std based on number of inputs (fan_in)
                fan_in = m.in_features
                std = weight_scale / math.sqrt(fan_in)
                
                # Apply normal distribution with our calculated std
                nn.init.normal_(m.weight, mean=0.0, std=std)
                
                # Initialize bias (background current) to 0 so the network 
                # relies purely on input spikes at the start of training
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    """
        parameter explaination:

        1. Output Spikes: spikes2
        2. Hidden Layer Spikes: spikes1
        3. Output Membrane Potential: mem2
        4. Hidden Membrane Potential mem1
    """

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
            return spikes2, mem2, spikes1, mem1
            
        else:
            # Condition 1: Non-Spiking Output (Leaky Integrator without threshold/spikes)
            mem2_outputs = []
            mem = torch.zeros_like(current2[0])
            
            for t in range(time_steps):
                mem = (self.tau_output * mem) + current2[t]
                mem2_outputs.append(mem)
                
            mem2_stacked = torch.stack(mem2_outputs, dim=0)
            
            # We return empty spikes because the network isn't spiking
            empty_spikes = torch.zeros_like(mem2_stacked)
            return empty_spikes, mem2_stacked, spikes1, mem1      
            # # SCALING: Divide by time_steps to keep the logit scale manageable
            # mem2_final = mem2_stacked.mean(dim=0) * 10 
            # empty_spikes = torch.zeros_like(mem2_stacked)
            # return empty_spikes, mem2_final, spikes1, mem1
        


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

