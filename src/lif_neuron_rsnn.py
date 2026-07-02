import torch
import torch.nn as nn
from src.baseline.surrogate_gradient import SpikingActivation


class LIFNeuron(nn.Module):
    """
    Leaky Integrate and Fire neuron.
    Configured as a single-step "Cell" to be driven by an external time loop (like RecurrentSNN).
    Uses a Hard Reset to replicate the 2022 IM-Loss paper baseline.
    """

    def __init__(self, tau_decay=0.8, v_th=1.0, surrogate_method='superspike', alpha=10.0):
        super(LIFNeuron, self).__init__()
        self.tau_decay = tau_decay
        self.v_th = v_th
        self.spike_func = SpikingActivation(method=surrogate_method, alpha=alpha)

    def forward(self, input_current, mem, spikes):
        """
        Processes a SINGLE time step.

        Args:
            input_current: The synaptic input for the current time step (I(t)).
            mem: The membrane potential from the PREVIOUS time step (u(t-1)).
            spikes: The binary spikes from the PREVIOUS time step (o(t-1)).

        Returns:
            spikes: New binary spikes for the current time step (o(t)).
            mem: Updated membrane potential for the current time step (u(t)).
        """
        # Equation 5: u(t) = tau * u(t-1) * (1 - o(t-1)) + I(t)
        # HARD RESET logic applied here
        mem = self.tau_decay * mem * (1.0 - spikes) + input_current

        # Equation 6: o(t) = 1 if u(t) >= v_th else 0 (with surrogate gradient)
        spikes = self.spike_func(mem, self.v_th)

        return spikes, mem

# import torch
# import torch.nn as nn
# from snntorch import surrogate
#
#
# class LIFNeuron(nn.Module):
#     """
#     Leaky Integrate and Fire neuron.
#     Configured as a single-step "Cell" to be driven by an external time loop (like RecurrentSNN).
#     Uses a Hard Reset to replicate the 2022 IM-Loss paper baseline.
#     """
#
#     def __init__(self, tau_decay=0.8, v_th=1.0, alpha=10.0):
#         super(LIFNeuron, self).__init__()
#         self.tau_decay = tau_decay
#         self.v_th = v_th
#
#         # Initialize the snnTorch SuperSpike surrogate gradient
#         self.spike_func = surrogate.superspike(alpha=alpha)
#
#     def forward(self, input_current, mem, spikes):
#         """
#         Processes a SINGLE time step.
#
#         Args:
#             input_current: The synaptic input for the current time step (I(t)).
#             mem: The membrane potential from the PREVIOUS time step (u(t-1)).
#             spikes: The binary spikes from the PREVIOUS time step (o(t-1)).
#
#         Returns:
#             spikes: New binary spikes for the current time step (o(t)).
#             mem: Updated membrane potential for the current time step (u(t)).
#         """
#         # Equation 5: u(t) = tau * u(t-1) * (1 - o(t-1)) + I(t)
#         # HARD RESET logic applied here
#         mem = self.tau_decay * mem * (1.0 - spikes) + input_current
#
#         # Equation 6: o(t) = 1 if u(t) >= v_th else 0 (with surrogate gradient)
#         # CRITICAL: snnTorch expects the distance from the threshold, so we pass (mem - v_th)
#         spikes = self.spike_func(mem - self.v_th)
#
#         return spikes, mem
#
