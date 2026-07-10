---

The guidelines request a summary of your method, results, and limitations

# Technical Note: Information Maximization on Temporal Datasets

## 1. Method
We implemented a 2-layer Multi-Layer Perceptron (MLP) Spiking Neural Network (128 hidden neurons) trained on the synthetic, highly temporal **Randman** dataset (5,000 samples, 70/15/15 split, 50 timesteps). To evaluate readout paradigms, we implemented a dynamic output layer capable of both **Spiking Rate-Coding** (using LIF neurons) and **Non-Spiking Continuous Integration** (using Leaky Integrators with Max-Over-Time evaluation). 

Furthermore, we decoupled the membrane decay constants ($\tau$), assigning a slow decay ($\tau_{hidden} = 0.85$) to the hidden layer for temporal feature integration, and a very slow decay ($\tau_{output} = 0.95$) to the output layer to preserve integrated evidence until the end of the temporal sequence.

To test the Information Maximization (IM) theory proposed at NeurIPS 2022, we applied the IM-Loss to the hidden layer. Crucially, while the original authors' code utilized a global mean across all neurons, we implemented a mathematically rigorous **Per-Neuron** IM-Loss. This forces every individual neuron to approach the optimal sub-threshold voltage ($V_{th}$), preventing the network from artificially inflating global entropy by turning "dead" neurons into pure noise generators.

## 2. Main Results
Our benchmarking yielded two highly significant insights regarding SNNs on temporal data:

1. **Equivalence of Spiking vs. Non-Spiking Readouts:** We observed no significant accuracy difference between the baseline Spiking model and the Non-Spiking Max-Over-Time model. This indicates that as long as the hidden layer successfully extracts temporal coincidence features via spiking dynamics, the format of the output readout layer is not a severe bottleneck for performance.
2. **The Temporal Flaw of Information Maximization:** The original IM-Loss paper, tested on static images (CIFAR-10) over 4 timesteps, claims heavy penalties (e.g., $\lambda=2.0$) optimize information flow by forcing high firing rates. However, on the Randman temporal sequence, we found that performance severely degrades at $\lambda=2.0$. We only observed stable/positive effects at very low values ($\lambda=0.01$ to $0.1$). 
   * **Conclusion:** In static datasets, neurons merely need to pass pixel intensity forward. However, in temporal datasets, sparsity is a feature, not a bug; neurons act as precise coincidence detectors. Enforcing a heavy IM-Loss destroys this precision, turning precise temporal detectors into noisy metronomes, thereby destroying the network's ability to classify sequences.

## 3. Limitations
* **Dataset Complexity:** While Randman is a robust synthetic temporal dataset, testing this phenomenon on real-world neuromorphic audio (e.g., Spiking Heidelberg Digits) with Recurrent SNNs (RSNNs) would further validate whether the IM-Loss flaw holds true across all temporal sequence processing.
* **Network Depth:** The conclusions drawn here utilize a shallow 2-layer MLP. In deep networks (e.g., 5+ layers), the vanishing information bottleneck might naturally become severe enough that a heavier IM-Loss yields benefits that outweigh the loss of temporal precision.