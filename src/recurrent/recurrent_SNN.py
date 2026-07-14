import torch
import torch.nn as nn
from src.recurrent.lif_neuron_rsnn import LIFNeuron


class RecurrentSNN(nn.Module):
    """
    Recurrent Spiking Neural Network (RSNN) supporting multi-layer architectures
    and dual output modes (Spiking vs. Non-Spiking/Leaky Integrator).
    """

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            n_classes: int,
            num_layers: int,
            tau_decay: float,
            tau_out_decay: float,
            v_th: float,
            surrogate: str,
            alpha: float,
            output_type: str
    ):
        super(RecurrentSNN, self).__init__()

        self.num_layers = num_layers
        self.output_type = output_type.lower()

        # Explicitly expose these properties for the training/loss engine hooks
        self.v_th = v_th
        self.tau_out_decay = tau_out_decay

        # Network Modules
        self.ff_layers = nn.ModuleList()  # Feedforward connections
        self.rec_layers = nn.ModuleList()  # Recurrent connections
        self.lif_layers = nn.ModuleList()  # Hidden LIF dynamics

        # 1. Build the dynamic stack of Recurrent Hidden Layers
        current_input_size = input_size

        for _ in range(num_layers):
            # Feedforward weights: bias=False to prevent constant current injection
            self.ff_layers.append(nn.Linear(current_input_size, hidden_size, bias=False))

            # recurrent weights (without bias)
            self.rec_layers.append(nn.Linear(hidden_size, hidden_size, bias=False))

            # The LIF cell for this layer
            self.lif_layers.append(
                LIFNeuron(
                    tau_decay=tau_decay,
                    v_th=v_th,
                    surrogate_method=surrogate,
                    alpha=alpha
                )
            )
            current_input_size = hidden_size

        # 2. Build the Output Layer (without bias)
        self.out_ff = nn.Linear(hidden_size, n_classes, bias=False)

        if self.output_type == 'spiking':
            self.out_lif = LIFNeuron(
                tau_decay=tau_out_decay,
                v_th=v_th,
                surrogate_method=surrogate,
                alpha=alpha
            )
        # If 'non_spiking', we rely on a Leaky Integrator computed dynamically in the forward pass

        # =========================================================================
        # 3. ZENKE ET AL. (SPYTORCH) SCALED NORMAL WEIGHT INITIALIZATION
        # =========================================================================
        # Overwrite PyTorch's default Uniform initialization with a squashed Gaussian
        weight_scale = 0.2

        with torch.no_grad():
            for i in range(self.num_layers):
                # Scale feedforward layer
                fan_in_ff = self.ff_layers[i].in_features
                nn.init.normal_(self.ff_layers[i].weight, mean=0.0, std=weight_scale / (fan_in_ff ** 0.5))

                # Scale recurrent layer
                fan_in_rec = self.rec_layers[i].in_features
                nn.init.normal_(self.rec_layers[i].weight, mean=0.0, std=weight_scale / (fan_in_rec ** 0.5))

            # Scale output layer
            fan_in_out = self.out_ff.in_features
            nn.init.normal_(self.out_ff.weight, mean=0.0, std=weight_scale / (fan_in_out ** 0.5))
        # =========================================================================

    def forward(self, x, return_metrics=False):
        """
        Unrolls the network over discrete time bins.

        Args:
            x (Tensor): Input spikes of shape [Time, Batch, InputSize].
            return_metrics (bool): If True, captures and returns internal states
                                   required for calculating Spike Rates and IM-Loss.
        """
        time_steps, batch_size, _ = x.shape
        device = x.device

        # --- State Initialization ---
        # We need a membrane potential and spike state for EVERY hidden layer
        hid_mems = [torch.zeros(batch_size, self.ff_layers[0].out_features, device=device) for _ in
                    range(self.num_layers)]
        hid_spikes = [torch.zeros(batch_size, self.ff_layers[0].out_features, device=device) for _ in
                      range(self.num_layers)]

        out_mem = torch.zeros(batch_size, self.out_ff.out_features, device=device)
        if self.output_type == 'spiking':
            out_spikes = torch.zeros(batch_size, self.out_ff.out_features, device=device)

        # Logging structures (Time, Batch, Neurons)
        out_history = []
        all_hid_mems = [[] for _ in range(self.num_layers)]
        all_hid_spikes = [[] for _ in range(self.num_layers)]
        all_out_mems = []

        # --- Temporal Unrolling ---
        for t in range(time_steps):
            current_input = x[t]

            # Traverse through hidden layers
            for l in range(self.num_layers):
                # Calculate aggregated input current: I(t) = W_ff * X(t) + W_rec * S(t-1)
                ff_current = self.ff_layers[l](current_input)
                rec_current = self.rec_layers[l](hid_spikes[l])
                total_current = ff_current + rec_current

                # Step the LIF cell
                spk, mem = self.lif_layers[l](total_current, hid_mems[l], hid_spikes[l])

                # Update rolling states
                hid_spikes[l] = spk
                hid_mems[l] = mem

                if return_metrics:
                    all_hid_spikes[l].append(spk)
                    all_hid_mems[l].append(mem)

                # Output spikes of this layer become input to the next
                current_input = spk

            # Process the Output Layer
            out_current = self.out_ff(current_input)

            if self.output_type == 'spiking':
                out_spikes, out_mem = self.out_lif(out_current, out_mem, out_spikes)
                out_history.append(out_spikes)
            else:
                # Non-spiking Leaky Integrator (LI) physics: No hard reset, just passive decay and drive
                out_mem = (self.tau_out_decay * out_mem) + out_current
                out_history.append(out_mem)

            if return_metrics:
                all_out_mems.append(out_mem)

        # --- Stack Histories ---
        out_history = torch.stack(out_history, dim=0)  # Shape: [Time, Batch, N_Classes]

        # --- Prepare Metrics for the Training Engine ---
        if return_metrics:
            stacked_hid_mems = [torch.stack(m, dim=0) for m in all_hid_mems]
            stacked_hid_spikes = [torch.stack(s, dim=0) for s in all_hid_spikes]

            # The Information Maximization (IM) Loss targets the membrane potentials.
            # We explicitly exclude the output layer.
            # If we have > 1 layer, we also exclude the first encoding layer. Because why we are interested in IM loss
            # its behavior in mmore hidden layers
            # Since you are using 1 layer, it will safely capture just your single hidden layer.
            if self.num_layers > 1:
                mems_for_im_loss = stacked_hid_mems[1:]
            else:
                mems_for_im_loss = stacked_hid_mems.copy()

            return out_history, mems_for_im_loss, stacked_hid_spikes

        return out_history
