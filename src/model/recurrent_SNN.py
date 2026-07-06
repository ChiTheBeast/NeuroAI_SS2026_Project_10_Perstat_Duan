"""
Multi-Layer Recurrent Spiking Neural Network (RSNN) Module

Designed for processing high-dimensional spatio-temporal sequences (e.g., SHD dataset).
This architecture uses static input channel masking to improve generalization by
preventing the network from memorizing speaker-specific frequency bands.
"""

import torch
import torch.nn as nn
from src.lif_neuron_rsnn import LIFNeuron
from src.surrogate_gradient import SpikingActivation

class RecurrentSNN(nn.Module):
    def __init__(
            self,
            input_size: int,       # Parallel input features (cochlear channels)
            hidden_size: int,      # Width of recurrent layers
            n_classes: int,        # Classification targets
            num_layers: int,       # Depth of recurrent stack
            tau_decay: float,      # Hidden LIF integration decay
            tau_out_decay: float,  # Output integration decay
            v_th: float,           # Firing threshold
            surrogate: str,        # Surrogate gradient method
            alpha: float,          # Surrogate steepness
            output_type: str,      # 'spiking' or 'non_spiking'
            input_dropout: float   # Probability for static input channel masking
    ):
        """
        Initializes the RSNN with orthogonal recurrent weight initialization
        and clean integration dynamics.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.output_type = output_type
        self.v_th = v_th
        self.input_dropout = input_dropout

        self.spike_fn = SpikingActivation(method=surrogate, alpha=alpha)

        # Sequential layers for deep recurrent architecture
        self.fc_layers = nn.ModuleList()
        self.rec_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()

        in_features = input_size
        for i in range(num_layers):
            # Feedforward projection
            self.fc_layers.append(nn.Linear(in_features, hidden_size))

            # Recurrent projection with orthogonal initialization for temporal stability
            rec_layer = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.orthogonal_(rec_layer.weight)
            self.rec_layers.append(rec_layer)

            # LIF Neuron for feature detection
            self.lif_layers.append(
                LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate, alpha=alpha)
            )
            in_features = hidden_size

        # Readout classification layer
        self.fc_out = nn.Linear(hidden_size, n_classes)
        self.lif_out = LIFNeuron(
            tau_decay=tau_out_decay, v_th=v_th, surrogate_method=surrogate, alpha=alpha
        )

    def forward(self, x: torch.Tensor, return_metrics: bool = False):
        """
        Executes sequence processing.

        Args:
            x (Tensor): [Time, Batch, Channels] input sequence.
            return_metrics (bool): Enables storage of membrane potentials for IM-Loss.
        """
        T, B, C = x.shape

        # STATIC INPUT MASKING
        # Randomly zeroes out input channels at the start of the sequence.
        # This prevents speaker-specific frequency memorization while
        # maintaining continuity for the IM-Loss regulation.
        if self.training and self.input_dropout > 0:
            x = torch.nn.functional.dropout(x, p=self.input_dropout)

        # Initialize internal recurrent states
        s_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
        mem_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]

        # Initialize output integrators
        mem_o = torch.zeros(B, self.fc_out.out_features, device=x.device)
        s_o = torch.zeros(B, self.fc_out.out_features, device=x.device)

        out_list = []
        logit_accum = torch.zeros(B, self.fc_out.out_features, device=x.device)

        all_hidden_mems = [[] for _ in range(self.num_layers)]
        all_hidden_spikes = [[] for _ in range(self.num_layers)]

        # Temporal Unrolling
        for t in range(T):
            current_input = x[t]

            # Layer-wise propagation
            for l in range(self.num_layers):
                i_h = self.fc_layers[l](current_input) + self.rec_layers[l](s_h[l])
                s_h[l], mem_h[l] = self.lif_layers[l](i_h, mem_h[l], s_h[l])

                if return_metrics:
                    all_hidden_mems[l].append(mem_h[l])
                    all_hidden_spikes[l].append(s_h[l])

                current_input = s_h[l]

            # Classification Readout
            i_o = self.fc_out(s_h[-1])
            if self.output_type == "spiking":
                s_o, mem_o = self.lif_out(i_o, mem_o, s_o)
                out_list.append(s_o)
            else:
                logit_accum = (self.lif_out.tau_decay * logit_accum) + i_o

        # Consolidate Output
        if self.output_type == "spiking":
            out = torch.stack(out_list, dim=0)
        else:
            out = logit_accum

        if return_metrics:
            stacked_mems = [torch.stack(m, dim=0) for m in all_hidden_mems]
            stacked_spikes = [torch.stack(s, dim=0) for s in all_hidden_spikes]
            return out, stacked_mems, stacked_spikes

        return out

