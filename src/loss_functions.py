# src/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class LossFunctions(nn.Module):
    def __init__(self, lambda_im=2.0, v_th=1.0):
        """
        Unified container containing all specialized loss functions.
        Updated to exactly match the Information Maximization Loss from the paper.

        Args:
            lambda_im (float): Coefficient to balance CE loss and IM loss (Paper uses 2.0).
            v_th (float): The spiking threshold of the LIF neurons.
        """
        super().__init__()
        self.lambda_im = lambda_im
        self.v_th = v_th
        self.ce_loss = nn.CrossEntropyLoss()

    def _compute_paper_im_loss(self, hidden_mems):
        """
        Calculates the Information Maximization Loss according to Eq. 11:
        L_IM = Sum( (U_bar - V_th)^2 ) / L
        """
        # Allow passing a single layer's membrane or a list of multiple layers
        if not isinstance(hidden_mems, list):
            hidden_mems = [hidden_mems]

        im_loss = 0.0
        for mem in hidden_mems:
            # Calculate U_bar: the average membrane potential at all timesteps and batch samples
            u_bar = mem.mean()

            # Calculate squared difference from threshold
            im_loss += (u_bar - self.v_th) ** 2

        # Divide by total number of layers (L)
        return im_loss / len(hidden_mems)

    # ---------------------------------------------------------
    # CONFIG 1: SPIKING OUTPUT + WITHOUT IM LOSS
    # ---------------------------------------------------------
    def spiking_standard_loss(self, out_spikes, targets):
        """Eq 12 without lambda: L_Total = L_CE"""
        spike_counts = torch.sum(out_spikes, dim=0)
        return self.ce_loss(spike_counts, targets)

    # ---------------------------------------------------------
    # CONFIG 2: SPIKING OUTPUT + WITH IM LOSS
    # ---------------------------------------------------------
    def spiking_im_loss(self, out_spikes, hidden_mems, targets):
        """Eq 12: L_Total = L_CE + lambda * L_IM"""
        # 1. Base classification loss (L_CE)
        l_ce = self.spiking_standard_loss(out_spikes, targets)

        # 2. Information Maximization loss (L_IM)
        l_im = self._compute_paper_im_loss(hidden_mems)

        # 3. Overall loss
        return l_ce + (self.lambda_im * l_im) # look again if the calculation is correct

    # ---------------------------------------------------------
    # CONFIG 3: NON-SPIKING OUTPUT + WITHOUT IM LOSS
    # ---------------------------------------------------------
    def non_spiking_standard_loss(self, logits, targets):
        """Configuration 3: Non-Spiking + Without IM Loss => Standard PyTorch nn.CrossEntropyLoss()"""
        return self.ce_loss(logits, targets)

    # # ---------------------------------------------------------
    # # CONFIG 4: NON-SPIKING OUTPUT + WITH IM LOSS - this can only work on the hidden layer not on the output
    # we can of course also add a spiking with only IM loss on the hidden layer to also compare these. But this maybe
    # makes our scope too complicated
    # # ---------------------------------------------------------
    # def non_spiking_im_loss(self, logits, targets):
    #     """Configuration 4: Non-Spiking + With IM Loss"""
    #     base_ce = self.non_spiking_standard_loss(logits, targets)
    #     firing_prob = F.softmax(logits, dim=1)
    #     return base_ce + self._compute_im_loss(firing_prob)
    #
    #

