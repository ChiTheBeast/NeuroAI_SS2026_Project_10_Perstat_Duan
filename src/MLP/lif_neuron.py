import torch
import torch.nn as nn
from src.surrogate_gradient import SpikingActivation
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
    
    