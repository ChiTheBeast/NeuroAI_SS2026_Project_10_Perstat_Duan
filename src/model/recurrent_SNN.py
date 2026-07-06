"""
Multi-Layer Recurrent Spiking Neural Network (RSNN) Module for Sequence Processing

This module provides a deep Recurrent Spiking Neural Network architecture specifically
designed to process high-dimensional spatio-temporal sequential data such as the
700-channel Spiking Heidelberg Digits (SHD) dataset.

Capabilities & Core Technical Features:
  1. Dynamic Depth Control: Supports instant scaling between 1, 2, or 3+ hidden
     recurrent layers via the `num_layers` parameter without code alteration.
  2. Heterogeneous Temporal Dynamics: Enforces distinct integration timescales by separating
     hidden feature detector decays (`tau_decay`) from output accumulator decays (`tau_out_decay`).
  3. Strict Binary Spiking Boundaries: Leverages `SpikingActivation` surrogate gradient
     mechanics to compute non-differentiable step functions during forward execution.
  4. Spatial Channel Regularization: Incorporates per-layer spatial dropout to prevent
     bottleneck co-adaptation and speaker-identity pitch memorization.
  5. Dual Readout Topology: Supports continuous Leaky Integrator (LI) dynamics (bypassed output
     layer threshold/reset) or temporal binary spike frequency counting (active LIF dynamics).
  6. Dense Evaluation Extraction: Returns granular tracking variables for all hidden
     membrane potentials and binary firing profiles across every discrete layer and timestep.
"""

import torch
import torch.nn as nn
from src.lif_neuron_rsnn import LIFNeuron
from src.surrogate_gradient import SpikingActivation


class RecurrentSNN(nn.Module):
    def __init__(
            self,
            input_size: int,       # Required: Parallel input features / cochlear channels
            hidden_size: int,      # Required: Structural width of hidden recurrent layers
            n_classes: int,        # Required: Cardinality of classification targets
            num_layers: int,       # Required: Total hidden state stacking depth
            tau_decay: float,      # Required: Hidden layer LIF integration decay (beta)
            tau_out_decay: float,  # Required: Output layer integration decay (LIF or LI)
            v_th: float,           # Required: Voltage threshold triggering discrete spikes
            surrogate: str,        # Required: Identifier for surrogate derivative method
            alpha: float,          # Required: Steepness parameter for surrogate slope
            output_type: str,      # Required: Operational mode ('spiking' or 'non_spiking')
            spatial_dropout: float # Required: Channel dropout probability (e.g. 0.15)
    ):
        """
        Initializes the multi-layer recurrent architecture. Stripped of all defaults to ensure
        strict dependency injection from the master configuration script.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.output_type = output_type
        self.v_th = v_th  # Exposed publicly for downstream IM-Loss target synchronization

        # Instantiate localized surrogate function instance with global alpha steepness
        self.spike_fn = SpikingActivation(method=surrogate, alpha=alpha)

        # Sequential matrix tracking lists for feedforward, recurrent, LIF, and dropout mechanics
        self.fc_layers = nn.ModuleList()
        self.rec_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()

        in_features = input_size
        for i in range(num_layers):
            # Affine feedforward projection matrix: W_in * x(t)
            self.fc_layers.append(nn.Linear(in_features, hidden_size))

            # Affine recurrent projection matrix: W_rec * s(t-1) (Initialized orthogonally for stability)
            rec_layer = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.orthogonal_(rec_layer.weight)
            self.rec_layers.append(rec_layer)

            # Hidden feature detectors explicitly inherit the fast hidden decay (tau_decay)
            self.lif_layers.append(
                LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate, alpha=alpha)
            )

            # Spatial channel dropout layer to combat pitch band memorization
            self.dropout_layers.append(nn.Dropout(p=spatial_dropout))

            in_features = hidden_size

        # Final readout classification projection matrix
        self.fc_out = nn.Linear(hidden_size, n_classes)

        # Output integrator explicitly inherits the slower output decay (tau_out_decay)
        # Guarantees identical temporal memory windows between Spiking and Non-Spiking baselines!
        self.lif_out = LIFNeuron(
            tau_decay=tau_out_decay, v_th=v_th, surrogate_method=surrogate, alpha=alpha
        )

    def forward(self, x: torch.Tensor, return_metrics: bool = False):
        """
        Executes sequential unrolling of input feature matrices over the temporal dimension T.

        Args:
            x (Tensor): Binary event tensor formatted as [Time, Batch, Input_Features].
            return_metrics (bool): Flag controlling diagnostic tensor extraction for IM-Loss/sparsity.

        Returns:
            Tensor: Prediction tensor shaped [Time, Batch, Classes] (spiking) or [Batch, Classes] (non_spiking).
            List[Tensor] (Optional): Timestep-stacked hidden membrane potentials [L][T, B, Hidden].
            List[Tensor] (Optional): Timestep-stacked hidden binary firing activations [L][T, B, Hidden].
        """
        T, B, _ = x.shape

        # Initialize internal recurrent hidden state memories to zero across all stacked layers
        s_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
        mem_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]

        # Initialize output classification memories
        mem_o = torch.zeros(B, self.fc_out.out_features, device=x.device)
        s_o = torch.zeros(B, self.fc_out.out_features, device=x.device)

        out_list = []
        logit_accum = torch.zeros(B, self.fc_out.out_features, device=x.device)

        # Microscopic diagnostic metric storage buffers
        all_hidden_mems = [[] for _ in range(self.num_layers)]
        all_hidden_spikes = [[] for _ in range(self.num_layers)]

        # Step-by-step temporal execution loop
        for t in range(T):
            current_input = x[t]

            # Propagate values vertically through the stacked hidden hierarchy
            for l in range(self.num_layers):
                # Combine feedforward input drive with recurrent feedback from previous step
                i_h = self.fc_layers[l](current_input) + self.rec_layers[l](s_h[l])
                s_h[l], mem_h[l] = self.lif_layers[l](i_h, mem_h[l], s_h[l])

                # --- REGULARIZATION: SPATIAL DROPOUT ---
                # Randomly masks out active spike channels during training to enforce multi-band feature learning
                s_h[l] = self.dropout_layers[l](s_h[l])

                if return_metrics:
                    # Append tensors directly without cloning to preserve autograd graph integrity
                    all_hidden_mems[l].append(mem_h[l])
                    all_hidden_spikes[l].append(s_h[l])

                current_input = s_h[l]

            # Compute classification layer input drive from top hidden layer
            i_o = self.fc_out(s_h[-1])

            if self.output_type == "spiking":
                # Spiking Readout: Applies output decay, checks threshold, fires spikes, and resets
                s_o, mem_o = self.lif_out(i_o, mem_o, s_o)
                out_list.append(s_o)
            else:
                # Non-Spiking Readout (Leaky Integrator): Applies identical output decay (tau_out_decay)
                # but completely bypasses firing threshold checks and hard reset mechanics.
                logit_accum = (self.lif_out.tau_decay * logit_accum) + i_o

        # Format output tensor based on readout architecture
        if self.output_type == "spiking":
            out = torch.stack(out_list, dim=0)
        else:
            out = logit_accum

        if return_metrics:
            stacked_mems = [torch.stack(m, dim=0) for m in all_hidden_mems]
            stacked_spikes = [torch.stack(s, dim=0) for s in all_hidden_spikes]
            return out, stacked_mems, stacked_spikes

        return out

