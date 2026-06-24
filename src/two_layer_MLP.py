import torch
import torch.nn as nn

from src.lif_neuron import LIFNeuron


class TwoLayerSNN(nn.Module):
    """
    Two-layer SNN for Randman classification.

    Args:
        input_size:   Number of input neurons.
        hidden_size:  Hidden layer width.
        output_size:  Number of output classes.
        tau_decay:    LIF membrane decay factor.
        v_th:         Spiking threshold.
        surrogate:    Surrogate gradient method.
        output_type:  'spiking'     — output layer is LIF, returns [T, B, C] spikes.
                      'non_spiking' — output layer is bypassed, returns [B, C] logits
                                      (summed pre-synaptic current over T).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        tau_decay: float = 0.8,
        v_th: float = 1.0,
        surrogate: str = "superspike",
        output_type: str = "spiking",
    ):
        super().__init__()
        self.output_type = output_type

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif1 = LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate)
        if output_type == "spiking":
            self.lif2 = LIFNeuron(tau_decay=tau_decay, v_th=v_th, surrogate_method=surrogate)

    def forward(self, x: torch.Tensor, return_hidden_mem: bool = False):
        """
        Args:
            x:               [T, B, input_size]
            return_hidden_mem: if True, also return hidden membrane [T, B, hidden_size]
                               (used by IM-Loss)
        Returns:
            spiking:     out [T, B, output_size],  hidden_mem [T, B, hidden_size]
            non_spiking: out [B, output_size],      hidden_mem [T, B, hidden_size]
        """
        spikes1, mem1 = self.lif1(self.fc1(x), return_mem=True)
        current2 = self.fc2(spikes1)

        if self.output_type == "spiking":
            spikes2, _ = self.lif2(current2, return_mem=True)
            if return_hidden_mem:
                return spikes2, mem1
            return spikes2
        else:
            logits = current2.sum(dim=0)  # [T, B, C] → [B, C]
            if return_hidden_mem:
                return logits, mem1
            return logits
