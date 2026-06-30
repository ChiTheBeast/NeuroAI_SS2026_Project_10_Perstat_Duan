import torch
import math

"""
SNN Evaluation Metrics & Diagnostics Suite
==========================================
Version 2.1 (Universal: Spiking MLP & RSNN Ready)

Description:
    This module provides the `NetworkDiagnostics` class designed to evaluate 
    and profile Spiking Neural Networks. It is fully compatible with both 
    Feedforward Spiking MLPs and Recurrent SNNs, irrespective of whether the 
    output readout layer employs spiking activity or continuous integration.

Core Tracked Metrics:
    1. Firing Rate / Sparsity: 
       Measures the activity density of the hidden layer. Firing rate is the 
       proportion of spikes relative to the theoretical maximum. Sparsity (1 - Firing Rate) 
       is a critical indicator of energy efficiency; high sparsity in SNNs 
       significantly reduces the number of synaptic operations, lowering power consumption.
       
    2. Membrane Potential Stats (Mean & Variance): 
       Tracks the distribution of internal states. These stats are vital for 
       validating Information Maximization (IM) Loss; an effective IM-Loss should 
       maintain membrane potentials within a high-entropy range, preventing 
       saturation at the firing threshold or permanent suppression below it.
       
    3. Total Synaptic Operations (SynOps): 
       The standard neuromorphic proxy for computational energy cost. It accounts 
       for the total workload by multiplying spike counts by their respective fan-out 
       connections. This includes:
       - Layer 1: Input spikes × Hidden neurons
       - Layer 2: Hidden spikes × Output neurons
       - Recurrent (if enabled): Hidden spikes × Hidden neurons
       
    4. True Per-Sample Inference Latency: 
       Calculates the average timestep at which the first spike occurs for each batch item. 
       This metric captures the temporal responsiveness of the network, quantifying how 
       quickly the SNN converges to a decision. Lower latency is often prioritized in 
       real-time neuromorphic sensory processing.
       
    5. Zero-Output Fraction (Dead Neurons): 
       Identifies the percentage of hidden neurons that remain silent throughout the 
       entire inference run. This serves as a primary diagnostic for over-regularization; 
       if too many neurons are "dead," the model is likely discarding too much 
       potentially useful information.
       
    6. Population Shannon Entropy: 
       A high-level metric validating the information-theoretic effectiveness of 
       IM-Loss. By measuring the distribution of spikes across the population, this 
       entropy score quantifies whether the network is utilizing its available 
       computational resources uniformly or if it is suffering from representational 
       redundancy and feature collapse.
       
    7. Energy Efficiency Gain: 
       A comparative metric that calculates the ratio between equivalent ANN 
       Multiply-Accumulate (MAC) operations and the actual SNN SynOps. This value 
       provides a direct, quantifiable argument for the hardware superiority of 
       SNNs over traditional dense ANNs for temporal datasets.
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
        self.has_fired = torch.zeros(self.num_neurons, dtype=torch.bool)
        self.per_neuron_spikes = torch.zeros(self.num_neurons, dtype=torch.float32)

    def update(self, spikes, mem):
        """
        Expects hidden layer dynamics.
        spikes shape: [Time, Batch, Neurons]
        mem shape: [Time, Batch, Neurons]
        """
        spikes_detached = spikes.detach().cpu()
        mem_detached = mem.detach().cpu()

        # 1. Spike Count & Firing Rate
        self.total_spikes += spikes_detached.sum().item()
        self.total_possible_spikes += spikes_detached.numel()

        # Track raw totals per neuron over the entire run for Entropy
        self.per_neuron_spikes += spikes_detached.sum(dim=0).sum(dim=0)

        # 2. Tracking Dead Neurons
        fired_this_batch = spikes_detached.any(dim=0).any(dim=0)
        self.has_fired = self.has_fired | fired_this_batch

        # 3. Membrane Potential Stats Storage
        self.mem_potentials.append(mem_detached)

        # 4. True Per-Sample Inference Latency
        any_spike_per_step = spikes_detached.any(dim=2)
        time_steps, batch_size = any_spike_per_step.shape

        for b in range(batch_size):
            fired_steps = any_spike_per_step[:, b].nonzero(as_tuple=True)[0]
            if fired_steps.numel() > 0:
                self.first_spike_times.append(fired_steps.min().item())

    def get_metrics(self, input_spikes_count, input_dim, output_dim, total_test_samples, total_time_steps,
                    is_recurrent=False):
        """
        Args:
            input_spikes_count: Total spikes entering the network from the loader.
            input_dim: Number of input channels (e.g., 700 for SHD).
            output_dim: Dataset class count (10 for Randman, 20 for SHD).
            total_test_samples: Total number of test items evaluated.
            total_time_steps: The Time (T) dimension of your data.
            is_recurrent: False for Spiking MLP, True for Recurrent SNN.
        """
        # A. Firing Rate & Sparsity
        firing_rate = self.total_spikes / self.total_possible_spikes if self.total_possible_spikes > 0 else 0
        sparsity = 1.0 - firing_rate

        # B. Membrane Stats
        if self.mem_potentials:
            all_mem = torch.cat(self.mem_potentials, dim=0)
            mem_mean = torch.mean(all_mem).item()
            mem_variance = torch.var(all_mem).item()
        else:
            mem_mean, mem_variance = 0.0, 0.0

        # C. Comprehensive Synaptic Efficiency (SynOps)
        hidden_dim = self.num_neurons

        # Feedforward Operations (Valid for both Spiking MLP and RSNN)
        syn_ops_layer1 = input_spikes_count * hidden_dim
        syn_ops_layer2 = self.total_spikes * output_dim
        total_syn_ops = syn_ops_layer1 + syn_ops_layer2

        # Standard ANN Baseline MACs (for comparison)
        ann_macs = ((input_dim * hidden_dim) + (hidden_dim * output_dim)) * total_test_samples * total_time_steps

        # Recurrent Operations (Only added if is_recurrent=True)
        if is_recurrent:
            syn_ops_recurrent = self.total_spikes * hidden_dim
            total_syn_ops += syn_ops_recurrent
            ann_macs += (hidden_dim * hidden_dim) * total_test_samples * total_time_steps

        # D. Relative Compute Efficiency vs standard dense ANN
        compute_efficiency_gain = ann_macs / total_syn_ops if total_syn_ops > 0 else float('inf')

        # E. Latency
        avg_latency = sum(self.first_spike_times) / len(self.first_spike_times) if self.first_spike_times else 0

        # F. Zero-Output Fraction (Dead Neurons)
        dead_neurons = (~self.has_fired).sum().item()
        zero_output_fraction = dead_neurons / self.num_neurons

        # G. Population Activity Shannon Entropy
        if self.total_spikes > 0:
            probs = self.per_neuron_spikes / self.total_spikes
            probs = probs[probs > 0]
            shannon_entropy = -torch.sum(probs * torch.log2(probs)).item()
            max_entropy = math.log2(self.num_neurons)
            normalized_entropy = shannon_entropy / max_entropy if max_entropy > 0 else 0.0
        else:
            normalized_entropy = 0.0

        return {
            "firing_rate": firing_rate,
            "sparsity": sparsity,
            "raw_spike_count": self.total_spikes,
            "mem_mean": mem_mean,
            "mem_variance": mem_variance,
            "total_syn_ops": total_syn_ops,
            "ann_equivalent_macs": ann_macs,
            "energy_efficiency_gain": compute_efficiency_gain,
            "latency": avg_latency,
            "zero_output_fraction": zero_output_fraction,
            "population_entropy": normalized_entropy
        }
