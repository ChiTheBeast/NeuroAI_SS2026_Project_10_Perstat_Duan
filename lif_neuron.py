import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


class LIFNeuron(nn.Module):
    " Leaky Integrate and fire neuron, "
    def __init__(self, tau_decay=0.2, v_th=1.0, alpha=2.0):
        super(LIFNeuron, self).__init__()
        self.tau_decay = tau_decay
        self.v_th = v_th
        self.alpha = alpha
        self.spike_func = SpikingActivation.apply

    def forward(self, input_current):
        """
        input_current shape: [Time_steps, Batch_size, Features...]
        This represents the pre-synaptic input: I^l_i(t) = sum(w_ij * o_j(t))
        """
        time_steps = input_current.size(0)

        # Initialize membrane potential (u) and spike output (o) for t=0
        mem = torch.zeros_like(input_current[0])
        spikes = torch.zeros_like(input_current[0])

        spike_outputs = []

        for t in range(time_steps):
            # Equation 5: u(t) = tau * u(t-1) * (1 - o(t-1)) + I(t)
            mem = self.tau_decay * mem * (1.0 - spikes) + input_current[t]

            # Equation 6: o(t) = 1 if u(t) >= v_th else 0 (with fixed surrogate gradient)
            spikes = self.spike_func(mem, self.v_th, self.alpha)

            spike_outputs.append(spikes)

        # Stack individual timesteps back into a single tensor
        return torch.stack(spike_outputs, dim=0)

