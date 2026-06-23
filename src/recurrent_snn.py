import torch
import torch.nn as nn

from src.surrogate_gradient import SpikingActivation


class RecurrentSNN(nn.Module):
    """
    Single recurrent hidden layer SNN for SHD classification.

    Architecture:
        x(t) [700]  →  fc_in  →  + ←─ fc_rec ←─ s_hidden(t-1)
                                  ↓
                              LIF hidden  →  s_hidden(t) [hidden_size]
                                  ↓
                               fc_out
                                  ↓
                              LIF output  →  s_out(t) [n_classes]

    Classification: sum output spikes over T, then cross-entropy (or IM-Loss).

    Why recurrent for SHD:
        SHD is ~1 second of speech; phonemes unfold over tens of milliseconds.
        Recurrent connections let the hidden layer carry state across time bins,
        enabling the network to integrate evidence over longer windows than a
        purely feedforward pass allows. A flat MLP sees each bin independently.

    Args:
        input_size:    Number of input neurons. SHD has 700.
        hidden_size:   Recurrent hidden layer width. 128 balances capacity and
                       training speed; 256 is the next step up if underfitting.
        n_classes:     Output classes. SHD has 20.
        tau_decay:     LIF membrane decay factor (beta). 0.9 gives longer memory
                       than the MLP default of 0.8, matching SHD's ~1 s timescale.
        v_th:          Spiking threshold.
        surrogate:     Surrogate gradient method ('superspike' or 'atan').
    """

    def __init__(
        self,
        input_size: int = 700,
        hidden_size: int = 128,
        n_classes: int = 20,
        tau_decay: float = 0.9,
        v_th: float = 1.0,
        surrogate: str = "superspike",
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.tau_decay = tau_decay
        self.v_th = v_th

        # Feedforward: input → hidden
        self.fc_in = nn.Linear(input_size, hidden_size)
        # Recurrent: hidden → hidden (previous spikes feed back in)
        self.fc_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        # Readout: hidden spikes → output
        self.fc_out = nn.Linear(hidden_size, n_classes)

        self.spike_fn = SpikingActivation(method=surrogate, alpha=10.0)

    def forward(self, x: torch.Tensor, return_hidden_mem: bool = False):
        """
        Args:
            x:                [T, B, input_size] binary spike tensor from SHD loader.
            return_hidden_mem: If True, also return hidden membrane history for IM-Loss.

        Returns:
            out_spikes:   [T, B, n_classes]
            hidden_mem:   [T, B, hidden_size]  (only when return_hidden_mem=True)
        """
        T, B, _ = x.shape

        # Initialise states to zero
        mem_h = torch.zeros(B, self.hidden_size, device=x.device)
        s_h = torch.zeros(B, self.hidden_size, device=x.device)
        mem_o = torch.zeros(B, self.fc_out.out_features, device=x.device)
        s_o = torch.zeros(B, self.fc_out.out_features, device=x.device)

        out_spikes = []
        hidden_mems = []

        for t in range(T):
            # Hidden LIF step with recurrent input
            # I_h(t) = W_in * x(t) + W_rec * s_h(t-1)
            i_h = self.fc_in(x[t]) + self.fc_rec(s_h)
            mem_h = self.tau_decay * mem_h * (1.0 - s_h) + i_h
            s_h = self.spike_fn(mem_h, self.v_th)

            # Output LIF step (feedforward only)
            i_o = self.fc_out(s_h)
            mem_o = self.tau_decay * mem_o * (1.0 - s_o) + i_o
            s_o = self.spike_fn(mem_o, self.v_th)

            out_spikes.append(s_o)
            if return_hidden_mem:
                hidden_mems.append(mem_h.clone())

        out_spikes = torch.stack(out_spikes, dim=0)   # [T, B, n_classes]

        if return_hidden_mem:
            return out_spikes, torch.stack(hidden_mems, dim=0)  # [T, B, hidden_size]

        return out_spikes


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    T, B = 100, 32
    model = RecurrentSNN(input_size=700, hidden_size=128, n_classes=20).to(device)
    dummy = torch.zeros(T, B, 700, device=device)
    dummy[10, :, 42] = 1.0  # inject a spike at t=10, neuron 42

    out, mem = model(dummy, return_hidden_mem=True)
    print(f"Output spikes : {out.shape}")   # [100, 32, 20]
    print(f"Hidden mem    : {mem.shape}")   # [100, 32, 128]

    loss = out.sum()
    loss.backward()
    print("Backward pass: OK")
    print(f"fc_in grad norm : {model.fc_in.weight.grad.norm().item():.4f}")
    print(f"fc_rec grad norm: {model.fc_rec.weight.grad.norm().item():.4f}")
