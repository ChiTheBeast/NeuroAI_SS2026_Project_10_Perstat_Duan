# src/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# needs to be looked into
class LossFunctions(nn.Module):
    def __init__(self, alpha_im=1.0, beta_im=0.5):
        """
        Unified container containing all specialized loss functions
        required for the NeuroAI benchmark project.
        """
        super().__init__()
        self.alpha_im = alpha_im
        self.beta_im = beta_im
        self.ce_loss = nn.CrossEntropyLoss()

    def _compute_im_loss(self, firing_probabilities):
        """Calculates Shannon Entropy components for Information Maximization."""
        eps = 1e-8
        h_yx = -torch.sum(firing_probabilities * torch.log(firing_probabilities + eps), dim=1)
        mean_h_yx = torch.mean(h_yx)

        global_p = torch.mean(firing_probabilities, dim=0)
        h_y = -torch.sum(global_p * torch.log(global_p + eps))

        return - (self.alpha_im * h_y - self.beta_im * mean_h_yx) # is the calculation here correct compare to paper

    # ---------------------------------------------------------
    # CONFIG 1: SPIKING OUTPUT + WITHOUT IM LOSS
    # --------------------------------------------------------
    def spiking_standard_loss(self, out_spikes, targets):
        """Configuration 1: Spiking + Without IM Loss"""
        spike_counts = torch.sum(out_spikes, dim=0)
        return self.ce_loss(spike_counts, targets)

    # ---------------------------------------------------------
    # CONFIG 2: SPIKING OUTPUT + WITH IM LOSS
    # ---------------------------------------------------------
    def spiking_im_loss(self, out_spikes, targets):
        """Configuration 2: Spiking + With IM Loss"""
        base_ce = self.spiking_standard_loss(out_spikes, targets)
        spike_counts = torch.sum(out_spikes, dim=0)
        firing_prob = (spike_counts + 1e-4) / (spike_counts.sum(dim=1, keepdim=True) + 1e-3)
        return base_ce + self._compute_im_loss(firing_prob)

    # ---------------------------------------------------------
    # CONFIG 3: NON-SPIKING OUTPUT + WITHOUT IM LOSS
    # ---------------------------------------------------------
    def non_spiking_standard_loss(self, logits, targets):
        """Configuration 3: Non-Spiking + Without IM Loss => Standard PyTorch nn.CrossEntropyLoss()"""
        return self.ce_loss(logits, targets)

    # ---------------------------------------------------------
    # CONFIG 4: NON-SPIKING OUTPUT + WITH IM LOSS
    # ---------------------------------------------------------
    def non_spiking_im_loss(self, logits, targets):
        """Configuration 4: Non-Spiking + With IM Loss"""
        base_ce = self.non_spiking_standard_loss(logits, targets)
        firing_prob = F.softmax(logits, dim=1)
        return base_ce + self._compute_im_loss(firing_prob)