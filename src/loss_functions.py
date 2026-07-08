# src/losses.py
import torch
import torch.nn as nn


class LossFunctions(nn.Module):
    def __init__(self, lambda_im=0.1, v_th=1.0):
        """
        Unified container for the 3 selected project configurations.
        Matches the exact multi-layer Information Maximization Loss from the paper.

        Args:
            lambda_im (float): Balancing coefficient for IM-Loss (Paper default: 2.0).
            v_th (float): The firing threshold of the LIF neurons.
        """
        super().__init__()
        self.lambda_im = lambda_im
        self.v_th = v_th
        self.ce_loss = nn.CrossEntropyLoss()

    def _compute_im_loss(self, layers_mem_list):
        """
        Calculates the exact Information Maximization Loss from the paper:
        L_IM = (1 / L) * Sum( (U_bar_l - V_th)^2 )

        Args:
            layers_mem_list (list of Tensors): List containing the membrane potential
                                              tensors for all spiking layers.
        """
        if not isinstance(layers_mem_list, list):
            layers_mem_list = [layers_mem_list]

        im_loss = 0.0

        # # --- THE HARD RESET FIX ---
        # # A perfectly active neuron bouncing between 0 and v_th averages at (v_th / 2)
        # target_v = self.v_th / 2.0

        # for mem in layers_mem_list:
        #     # Calculate U_bar: global mean across Time, Batch, and Neurons for layer l
        #     u_bar = mem.mean()

        #     # # Accumulated squared deviation from the firing threshold
        #     # im_loss += (u_bar - self.v_th) ** 2

        #     # TARGET IS V_TH / 2.0 (i.e., 0.5) to account for Hard Reset physics
        #     # target = self.v_th / 2.0 
        #     im_loss += (u_bar - target_v) ** 2

        # We revert to the paper's true target. 
        # Fighting the leak to maintain 1.0 average forces ~50% firing!
        target_v = self.v_th

        # for mem in layers_mem_list:
        #     # mem shape: [Time, Batch, Neurons]
        #     # Calculate the mean voltage FOR EACH NEURON across time and batch
        #     u_bar_per_neuron = mem.mean(dim=(0, 1))
        #
        #     # Penalize every neuron individually for straying from the target
        #     im_loss += ((u_bar_per_neuron - target_v) ** 2).mean()

        for mem in layers_mem_list:
            # Calculate U_bar: global mean across Time, Batch, and Neurons for layer l
            u_bar = mem.mean()
            im_loss += (u_bar - target_v) ** 2

        # Average across the total number of regularized layers (L)
        return im_loss / len(layers_mem_list)

    # ---------------------------------------------------------
    # CONFIGURATION 1: SPIKING OUTPUT + WITHOUT IM LOSS
    # ---------------------------------------------------------
    def spiking_standard_loss(self, out_spikes, targets):
        """Baseline Spiking Loss: L_Total = L_CE"""
        # Sum spikes over the time dimension to execute rate-coded Cross-Entropy
        spike_counts = torch.sum(out_spikes, dim=0)
        return self.ce_loss(spike_counts, targets)

    # ---------------------------------------------------------
    # CONFIGURATION 2: SPIKING OUTPUT + WITH FULL-NETWORK IM LOSS
    # ---------------------------------------------------------
    def spiking_im_loss(self, out_spikes, layers_mem_list, targets):
        """Paper Implementation: L_Total = L_CE + lambda * L_IM"""
        l_ce = self.spiking_standard_loss(out_spikes, targets)
        l_im = self._compute_im_loss(layers_mem_list)
        return l_ce + (self.lambda_im * l_im)

    # ---------------------------------------------------------
    # CONFIGURATION 3: NON-SPIKING OUTPUT + WITHOUT IM LOSS
    # ---------------------------------------------------------
    def non_spiking_standard_loss(self, logits, targets):
        """Baseline Non-Spiking Loss: Standard ANN-style Cross-Entropy"""
        return self.ce_loss(logits, targets)

# loss = loss_engine.spiking_im_loss(
#     out_spikes=output_spikes,
#     layers_mem_list=[hidden_mem, output_mem],
#     targets=batch_targets
# )

