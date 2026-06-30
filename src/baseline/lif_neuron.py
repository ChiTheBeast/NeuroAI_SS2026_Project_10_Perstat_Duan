import torch
import torch.nn as nn
from src.baseline.surrogate_gradient import SpikingActivation
import matplotlib.pyplot as plt  # only needed for the LIF behavior test


class LIFNeuron(nn.Module):
    """
    Leaky Integrate and Fire neuron.
    Configured with a Hard Reset to replicate the 2022 IM-Loss paper baseline.
    """

    def __init__(self, tau_decay=0.2, v_th=1.0, surrogate_method='superspike', alpha=10.0):
        super(LIFNeuron, self).__init__()
        self.tau_decay = tau_decay
        self.v_th = v_th
        self.spike_func = SpikingActivation(method=surrogate_method, alpha=alpha)

    def forward(self, input_current, return_mem=False):
        """
        input_current shape: [Time_steps, Batch_size, Features...]
        This represents the pre-synaptic input: I(t) = sum(w_ij * o_j(t))
        """
        time_steps = input_current.size(0)

        # Initialize membrane potential (u) and spike output (o) for t=0
        mem = torch.zeros_like(input_current[0])
        spikes = torch.zeros_like(input_current[0])

        spike_outputs = []
        mem_outputs = []

        for t in range(time_steps):
            # Equation 5: u(t) = tau * u(t-1) * (1 - o(t-1)) + I(t)
            # MEANING WE USE A HARD RESET HERE WHICH CAN POSSIBLY INTERFERE WITH OUR IM LOSS
            mem = self.tau_decay * mem * (1.0 - spikes) + input_current[t]

            # Equation 6: o(t) = 1 if u(t) >= v_th else 0 (with surrogate gradient)
            spikes = self.spike_func(mem, self.v_th)

            spike_outputs.append(spikes)

            # This will now work correctly!
            if return_mem:
                mem_outputs.append(mem.clone())  # Clone to save

        # Stack individual timesteps back into a single tensor
        spikes_stacked = torch.stack(spike_outputs, dim=0)

        if return_mem:
            return spikes_stacked, torch.stack(mem_outputs, dim=0)

        return spikes_stacked
    
    # """
    # Leaky Integrate and Fire neuron.
    # Configured with a SOFT RESET to preserve gradient flow for intermediate voltages.
    # """
    # def __init__(self, tau_decay=0.8, v_th=1.0, surrogate_method='superspike', alpha=10.0):
    #     super(LIFNeuron, self).__init__()
    #     self.tau_decay = tau_decay
    #     self.v_th = v_th
    #     self.spike_func = SpikingActivation(method=surrogate_method, alpha=alpha)

    # def forward(self, input_current, return_mem=False):
    #     time_steps = input_current.size(0)

    #     mem = torch.zeros_like(input_current[0])
    #     spikes = torch.zeros_like(input_current[0])

    #     spike_outputs = []
    #     mem_outputs = []

    #     for t in range(time_steps):
    #         # --- SOFT RESET LOGIC ---
    #         # Instead of multiplying by 0, we subtract the threshold if it spiked.
    #         mem = (self.tau_decay * mem) + input_current[t] - (spikes * self.v_th)

    #         # Calculate spikes using surrogate gradient
    #         spikes = self.spike_func(mem, self.v_th)

    #         spike_outputs.append(spikes)
    #         if return_mem:
    #             mem_outputs.append(mem.clone())

    #     spikes_stacked = torch.stack(spike_outputs, dim=0)

    #     if return_mem:
    #         return spikes_stacked, torch.stack(mem_outputs, dim=0)

    #     return spikes_stacked


# uncomment this part if u want to test the behavior of LIF
# def run_tests(): 

#     # Test for LIF neuron function"
#     print("--- Starting LIF Neuron Tests ---")

#     # Setup parameters
#     time_steps = 100
#     batch_size = 1
#     features = 1

#     # Initialize the neuron
#     neuron = LIFNeuron(tau_decay=0.8, v_th=1.0, alpha=10.0)

#     # Create a dummy input: A step-current that turns on at t=20 and off at t=80
#     # requires_grad=True is critical to test the backward pass!
#     input_current = torch.zeros(time_steps, batch_size, features, requires_grad=True)
#     with torch.no_grad():
#         input_current[20:80] = 0.6  # Constant input current

#     print("1. Running Forward Pass...")
#     spikes, mem_history = neuron(input_current, return_mem=True)

#     # Calculate how many times it spiked
#     total_spikes = spikes.sum().item()
#     print(f"Total spikes generated: {total_spikes}")

#     print("\n2. Running Backward Pass (Surrogate Gradient Test)...")
#     # To test backprop, we need a dummy loss. We will just sum the spikes.
#     dummy_loss = spikes.sum()
#     dummy_loss.backward()

#     # Check if gradients successfully flowed all the way back to the input
#     if input_current.grad is not None and input_current.grad.sum() != 0:
#         print("SUCCESS: Gradients flowed backward correctly!")
#     else:
#         print("ERROR: Gradients are None or Zero. Check your Surrogate Gradient function.")

#     # --- 3. Visualization ---
#     print("\n3. Generating Plot...")

#     # Convert tensors to numpy arrays for matplotlib, squeezing out batch/feature dimensions
#     t = range(time_steps)
#     in_curr = input_current.detach().squeeze().numpy()
#     mem_hist = mem_history.detach().squeeze().numpy()
#     spike_hist = spikes.detach().squeeze().numpy()

#     plt.figure(figsize=(10, 8))

#     # Plot 1: Input Current
#     plt.subplot(3, 1, 1)
#     plt.plot(t, in_curr, color='blue', label='Input Current')
#     plt.ylabel("Current")
#     plt.title("LIF Neuron Test: Hard Reset Dynamics")
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.legend()

#     # Plot 2: Membrane Potential
#     plt.subplot(3, 1, 2)
#     plt.plot(t, mem_hist, color='orange', label='Membrane Potential (u)')
#     plt.axhline(y=1.0, color='red', linestyle='--', label='Threshold (v_th)')
#     plt.ylabel("Voltage")
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.legend()

#     # Plot 3: Spikes
#     plt.subplot(3, 1, 3)
#     plt.stem(t, spike_hist, linefmt='k-', markerfmt='ko', basefmt=' ')
#     plt.ylabel("Spikes (0 or 1)")
#     plt.xlabel("Time Steps")
#     plt.grid(True, linestyle='--', alpha=0.6)

#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     run_tests()