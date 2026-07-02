"""
Multi-Layer Recurrent Spiking Neural Network (RSNN) Module for Sequence Processing

This module provides a parameterized, deep Recurrent Spiking Neural Network architecture 
specifically designed to process high-dimensional spatio-temporal or neuromorphic 
sequential data (such as the 700-channel Spiking Heidelberg Digits dataset). 

Capabilities & Core Technical Features:
  1. Dynamic Depth Control: Supports instant scaling between 1, 2, or 3+ hidden 
     recurrent layers via the `num_layers` parameter without code alteration.
  2. Integrated Temporal States: Fully handles state tracking across time ($T$). Each 
     hidden layer possesses distinct feedforward and recurrent dense transformations.
  3. Strict Binary Spiking Boundaries: Leverages the custom `SpikingActivation` 
     surrogate gradient mechanics to compute non-differentiable step functions 
     during forward execution while enabling backwards optimization.
  4. Dual Readout Topology: Supports continuous logit integration (bypassed output layer 
     LIF dynamics) or temporal binary spike frequency counting (active output layer LIF dynamics).
  5. Dense Evaluation Extraction: Returns granular tracking variables for all hidden 
     membrane potentials and binary firing profiles across every discrete layer and 
     timestep, facilitating seamless integration with external multi-layer 
     Information Maximization Losses (IM-Loss) and network energy sparsity tracking.
"""

import torch
import torch.nn as nn
from src.lif_neuron_rsnn import LIFNeuron
from src.surrogate_gradient import SpikingActivation


class RecurrentSNN(nn.Module):
    def __init__(
            self,
            input_size: int = 700,
            hidden_size: int = 128,
            n_classes: int = 20,
            num_layers: int = 1,
            tau_decay: float = 0.9,
            v_th: float = 1.0,
            surrogate: str = "superspike",
            output_type: str = "spiking",
    ):
        """
        Initializes the structural sub-components of the multi-layer recurrent network.

        Args:
            input_size (int): Number of parallel input features/cochlear channels.
            hidden_size (int): Structural width of each hidden recurrent layer.
            n_classes (int): Cardinality of target label dimensions.
            num_layers (int): Integer toggling total hidden state stacking depth.
            tau_decay (float): Passive sub-threshold membrane decay constant (beta).
            v_th (float): Voltage baseline limit triggering discrete spike emissions.
            surrogate (str): Label index dictating the surrogate derivative method.
            output_type (str): Operational mode for the final readout ('spiking' or 'non_spiking').
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.output_type = output_type

        # Instantiate localized surrogate function instance
        self.spike_fn = SpikingActivation(method=surrogate, alpha=10.0)

        # Sequential matrix tracking for feedforward and recurrent pipelines
        self.fc_layers = nn.ModuleList()
        self.rec_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()

        in_features = input_size
        for i in range(num_layers):
            self.fc_layers.append(nn.Linear(in_features, hidden_size))

            rec_layer = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.orthogonal_(rec_layer.weight)
            self.rec_layers.append(rec_layer)

            # FIXED: Updated parameter names to match our custom LIFNeuron (tau_decay, v_th, surrogate_method)
            self.lif_layers.append(LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate))
            in_features = hidden_size

        self.fc_out = nn.Linear(hidden_size, n_classes)
        # FIXED: Updated parameter names to match our custom LIFNeuron
        self.lif_out = LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate)

    def forward(self, x: torch.Tensor, return_metrics: bool = False):
        """
        Executes sequential unrolling of input feature matrices over the temporal dimension.

        Args:
            x (Tensor): Binary event tensor formatted as [Time, Batch, Input_Features].
            return_metrics (bool): Boolean flag controlling deep diagnostic tensor tracking.

        Returns:
            Tensor: Prediction outputs shaped as [Time, Batch, Classes] if output_type is 'spiking',
                    or [Batch, Classes] if output_type is 'non_spiking'.
            List[Tensor] (Optional): Timestep-stacked hidden layer membrane states for IM-loss evaluation.
            List[Tensor] (Optional): Timestep-stacked hidden layer binary spike activations for energy metric profiling.
        """
        T, B, _ = x.shape

        # Initialize internal state memories across all stacked dimensions
        s_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
        mem_h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]

        mem_o = torch.zeros(B, self.fc_out.out_features, device=x.device)
        s_o = torch.zeros(B, self.fc_out.out_features, device=x.device)

        out_list = []
        logit_accum = torch.zeros(B, self.fc_out.out_features, device=x.device)

        # Microscopic execution metric buffers
        all_hidden_mems = [[] for _ in range(self.num_layers)]
        all_hidden_spikes = [[] for _ in range(self.num_layers)]

        # Pre-allocate stacked buffers directly on GPU once per forward pass
        if return_metrics:
            stacked_mems = [torch.empty(T, B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
            stacked_spikes = [torch.empty(T, B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]

        # Iterate sequentially through independent time frames
        for t in range(T):
            current_input = x[t]

            # Propagate values vertically through the layered hierarchy
            for l in range(self.num_layers):
                i_h = self.fc_layers[l](current_input) + self.rec_layers[l](s_h[l])
                s_h[l], mem_h[l] = self.lif_layers[l](i_h, mem_h[l], s_h[l])

                # if return_metrics:
                #     all_hidden_mems[l].append(mem_h[l].clone())
                #     all_hidden_spikes[l].append(s_h[l].clone())

                if return_metrics:
                    # Write directly to pre-allocated buffer without cloning
                    stacked_mems[l][t] = mem_h[l]
                    stacked_spikes[l][t] = s_h[l]

                current_input = s_h[l]

            # Compute classification layer updates
            i_o = self.fc_out(s_h[-1])

            if self.output_type == "spiking":
                s_o, mem_o = self.lif_out(i_o, mem_o, s_o)
                out_list.append(s_o)
            else:
                logit_accum = logit_accum + i_o

        # Format final prediction matrices
        if self.output_type == "spiking":
            out = torch.stack(out_list, dim=0)
        else:
            out = logit_accum

        # if return_metrics:
        #     stacked_mems = [torch.stack(m, dim=0) for m in all_hidden_mems]
        #     stacked_spikes = [torch.stack(s, dim=0) for s in all_hidden_spikes]
        #     return out, stacked_mems, stacked_spikes

        # return out

        # Format final prediction matrices
        # FIXED: Directly return the pre-allocated tensors!
        if return_metrics:
            return out, stacked_mems, stacked_spikes

        return out


if __name__ == "__main__":
    # Internal execution sanity check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Execution Device: {device}")

    # Example initialization of a 3-layer configuration
    model = RecurrentSNN(input_size=700, hidden_size=128, n_classes=20, num_layers=3).to(device)

    T, B = 100, 32
    dummy_input = torch.zeros(T, B, 700, device=device)
    dummy_input[15, :, 100] = 1.0

    out, mems, spikes = model(dummy_input, return_metrics=True)

    print("\n--- Structural Outputs Verified ---")
    print(f"Prediction Tensor Shape  : {out.shape}")
    print(f"Extracted Hidden Layers  : {len(mems)}")
    print(f"Layer 1 Membrane Matrix  : {mems[0].shape} [T, B, Hidden]")
    print(f"Layer 3 Spike Activity Matrix : {spikes[2].shape} [T, B, Hidden]")