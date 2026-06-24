import torch

"""
SNN Evaluation Metrics & Diagnostics Suite
==========================================
Version 1.1. 

Description:
    This module provides the `NetworkDiagnostics` class designed to evaluate 
    and profile Spiking Neural Networks (SNNs). Beyond standard classification 
    accuracy, neuromorphic computing demands tracking energy efficiency, temporal 
    dynamics, and network health.

Core Tracked Metrics:
    1. Firing Rate / Sparsity: Calculates the actual spiking density against 
       the theoretical maximum to measure network activity.
    2. Membrane Potential Stats (Mean & Variance): Monitors internal state 
       distribution. Crucial for Information Maximization (IM) Loss evaluation, 
       as IM-Loss directly regulates membrane concentration around thresholds.
    3. Total Synaptic Operations (SynOps): A standard neuromorphic energy-cost proxy.
       Calculates the total workload: (Input Spikes × Hidden Nodes) + (Hidden Spikes × Output Nodes).
    4. True Per-Sample Inference Latency: Tracks the average first-spike timestep 
       per batch item to measure how fast the network makes decisions.
    5. Zero-Output Fraction (Dead Neurons): Tracks the percentage of hidden neurons 
       that remain permanently silent, acting as a sanity check for over-regularization.
"""


class NetworkDiagnostics:
    def __init__(self, num_neurons):
        self.num_neurons = num_neurons
        self.reset()

    def reset(self):
        self.total_spikes = 0.0
        self.total_possible_spikes = 0.0
        self.mem_potentials = []
        self.first_spike_times = []
        # Fixed Bug 1: Use self.num_neurons
        self.has_fired = torch.zeros(self.num_neurons, dtype=torch.bool)

    def update(self, spikes, mem):
        """
        spikes shape: [Time, Batch, Neurons]
        mem shape: [Time, Batch, Neurons]
        """
        # Ensure tensors are detached to prevent tracking history / memory leaks
        spikes_detached = spikes.detach().cpu()
        mem_detached = mem.detach().cpu()

        # 1. Spike Count & Firing Rate
        self.total_spikes += spikes_detached.sum().item()
        self.total_possible_spikes += spikes_detached.numel()

        # 2. Tracking Dead Neurons (Zero-Output Fraction)
        # Check which neurons fired at least once *in this specific batch*
        # Any spike over Time (dim 0) or Batch (dim 1) counts as active
        fired_this_batch = spikes_detached.any(dim=0).any(dim=0)
        self.has_fired = self.has_fired | fired_this_batch  # Logical OR accumulate

        # 3. Membrane Potential Stats Storage
        self.mem_potentials.append(mem_detached)

        # 4. Fixed Bug 2: True Per-Sample Inference Latency
        # Check at which timesteps *any* neuron fired for each batch element
        any_spike_per_step = spikes_detached.any(dim=2)  # Shape: [Time, Batch]
        time_steps, batch_size = any_spike_per_step.shape

        for b in range(batch_size):
            # Find all timesteps where batch item 'b' fired
            fired_steps = any_spike_per_step[:, b].nonzero(as_tuple=True)[0]
            if fired_steps.numel() > 0:
                self.first_spike_times.append(fired_steps.min().item())

    def get_metrics(self, input_spikes_count, input_dim):
        """
        input_spikes_count: Total spikes entering the network (from dataset)
        input_dim: Number of input neurons
        """
        # A. Firing Rate
        firing_rate = self.total_spikes / self.total_possible_spikes if self.total_possible_spikes > 0 else 0

        # B. Fixed Bug 3: Membrane Stats (Both Mean and Variance)
        if self.mem_potentials:
            all_mem = torch.cat(self.mem_potentials, dim=0)
            mem_mean = torch.mean(all_mem).item()
            mem_variance = torch.var(all_mem).item()
        else:
            mem_mean, mem_variance = 0.0, 0.0

        # C. Comprehensive Synaptic Efficiency (True SynOps)
        # SynOps = (Input Spikes * Hidden Neurons) + (Hidden Spikes * Output Neurons)
        # Assuming dense linear connections (fc1 and fc2 dimensions)
        hidden_dim = self.num_neurons
        output_dim = 10  # Adjust to match your exact dataset class count

        syn_ops_layer1 = input_spikes_count * hidden_dim
        syn_ops_layer2 = self.total_spikes * output_dim
        total_syn_ops = syn_ops_layer1 + syn_ops_layer2

        # D. Latency
        avg_latency = sum(self.first_spike_times) / len(self.first_spike_times) if self.first_spike_times else 0

        # E. Zero-Output Fraction (Dead Neurons)
        dead_neurons = (~self.has_fired).sum().item()
        zero_output_fraction = dead_neurons / self.num_neurons

        return {
            "firing_rate": firing_rate,
            "raw_spike_count": self.total_spikes,
            "mem_mean": mem_mean,
            "mem_variance": mem_variance,
            "total_syn_ops": total_syn_ops,
            "latency": avg_latency,
            "zero_output_fraction": zero_output_fraction
        }


