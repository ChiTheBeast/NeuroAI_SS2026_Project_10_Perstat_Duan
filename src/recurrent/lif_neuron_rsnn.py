"""
Leaky Integrate-and-Fire (LIF) Neuron Cell Module

This module defines the microscopic temporal integration and discrete spike emission 
mechanics for a single layer of neurons over a single discrete time step (Delta t).
To enforce strict experimental reproducibility and prevent silent parameter drift,
all internal defaults have been removed; all physical constants must be injected explicitly.
"""

import torch.nn as nn
from src.surrogate_gradient import SpikingActivation


class LIFNeuron(nn.Module):
    """
    Leaky Integrate-and-Fire (LIF) neuron cell driven by an external temporal unrolling loop.

    Physics Implemented:
      1. Sub-threshold passive leak via decay constant beta (tau_decay).
      2. Hard voltage reset upon spike emission to match canonical IM-Loss literature.
      3. Non-differentiable threshold crossing approximated via surrogate gradient mechanics.
    """

    def __init__(self, tau_decay: float, v_th: float, surrogate_method: str, alpha: float):
        """
        Initializes the LIF neuron cell. No default fallback values are permitted.

        Args:
            tau_decay (float): Passive membrane voltage retention rate per step (beta).
            v_th (float): Firing threshold voltage (V_th) triggering binary spike output.
            surrogate_method (str): Identifier for the continuous surrogate derivative approximation.
            alpha (float): Scaling steepness parameter governing the surrogate gradient slope.
        """
        super(LIFNeuron, self).__init__()
        self.tau_decay = tau_decay
        self.v_th = v_th

        # Instantiate the custom surrogate gradient activation function
        self.spike_func = SpikingActivation(method=surrogate_method, alpha=alpha)

    def forward(self, input_current, mem, spikes):
        """
        Executes a SINGLE forward temporal integration step (t -> t+1).

        Args:
            input_current (Tensor): Incoming synaptic feedforward/recurrent drive I(t).
            mem (Tensor): Sub-threshold membrane potential from the previous step u(t-1).
            spikes (Tensor): Binary firing state from the previous step o(t-1).

        Returns:
            spikes (Tensor): Discrete binary spike output for the current step o(t).
            mem (Tensor): Updated internal membrane potential for the current step u(t).
        """
        # Equation 5 (Hard Reset Physics): u(t) = tau * u(t-1) * (1 - o(t-1)) + I(t)
        # If a spike occurred at t-1 (spikes == 1), the historical potential u(t-1) is wiped to 0.
        mem = self.tau_decay * mem * (1.0 - spikes) + input_current

        # Equation 6 (Discrete Spiking): o(t) = 1 if u(t) >= v_th else 0
        # Evaluated through the surrogate gradient wrapper to preserve backwards autograd flow.
        spikes = self.spike_func(mem, self.v_th)

        return spikes, mem

