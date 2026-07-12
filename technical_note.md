---

The guidelines request a summary of your method, results, and limitations

# Technical Note: Information Maximization on Temporal Datasets

## 1. Method
### 1.1 Architecture
- Multi-Layer Perceptron (MLP) Spiking Neural Network (128 hidden neurons) trained on **Randman** dataset (5,000 samples, 70/15/15 split for training,validation and test, 50 timesteps).
  - Input size:
  - Hidden layer number: 1
  - Hidden size: 128
  - Output size: 10
- Recurrent SNN (RSNN) trained on SHD dataset.
  - Input size: 700
  - Hidden layer number: 1
  - Hidden size: 128
  - Output size: 20
  
To evaluate readout paradigms, we implemented a dynamic output layer capable of both **Spiking Rate-Coding** (using LIF neurons) and **Non-Spiking Continuous Integration** (using Leaky Integrators with Max-Over-Time evaluation). 

### 1.2 Training Dataset / Benchmark
- We use **Randman[[2]](#2)** dataset for the simple architecture MLP.
- We use **Spiking Heidelberg Digits (SHD)[[3]](#3)** dataset for the RSNN.

### 1.3 Models??
All models use LIF neuron as units.
- SNN with non-spiking output (Leaky Integrator)

- SNN with spiking output
  - decoupled the membrane decay constants ($\tau$), assigning a slow decay ($\tau_{hidden} = 0.85$) to the hidden layer for temporal feature integration, and a very slow decay ($\tau_{output} = 0.95$) to the output layer to preserve integrated evidence until the end of the temporal sequence.
- SNN with spiking output and IM loss
  - The original authors' code[[4]](#4) utilized a global mean across all neurons, we implemented a mathematically rigorous **Per-Neuron** IM-Loss. This forces every individual neuron to approach the optimal sub-threshold voltage ($V_{th}$), preventing the network from artificially inflating global entropy by turning "dead" neurons into pure noise generators. However, the result of the original methode which provided by the paper[[1]](#1) is also shown in the result section as reference.

### 1.4 Pipeline
This section discribs how our benchmarking pipeline works. We devide the pipeline according to the two datasets we are using (Randman and SHD),  because due to the different feature of datasets, the pipelines are slitly different.

The work was inplemented by folloging enumerated sequence. The implementation of the main.py script also follow the following pipeline.
#### 1.4.1 MLP Randman Pipline

1. Data Generation (Randman Manifold):
   - n
   - D
   - alpha (smoothness paremeter): 2.0
   - classes: 10

2. Network: 2 layer multi layer perceptron
   - Furthermore, we decoupled the membrane decay constants ($\tau$), assigning a slow decay ($\tau_{hidden} = 0.85$) to the hidden layer for temporal feature integration, and a very slow decay ($\tau_{output} = 0.95$) to the output layer to preserve integrated evidence until the end of the temporal sequence.
3. Experimental Modes
   1. Non Spiking
   2. Spiking
   3. Spiking + IM loss
4. Training
   - Adam optimizer with standard learning rate of 1x10^-3
   - Patience Mechanism: max 200 epochs 
5. Diagnostics & Multi-Seed Benchmarking
   - 5 randomely generated seeds.
     - despite the most used seeds like "42" or "1234".
6. Plot Output
   - Test accuracy with standard diviation
     - HOW WAS IT CALCULATED??
   - Convergence speed curves 
     - HOW WAS IT CALCULATED??
   - Spiking rate curves
   - Shannon entropy curve
   - Hidden layer spiking rate curves

#### 1.4.2 RSNN SHD Pipeline

1. Data Generation (SHD):
   - 
   - 
   - 
   - 

2. Network: 2 layer recurrent SNN
3. Experimental Modes
   1. Non Spiking
   2. Spiking
   3. Spiking + IM loss
4. Training
   - Adam optimizer???
   - Patience Mechanism: max 200 epochs 
5. Diagnostics & Multi-Seed Benchmarking
   - 5 randomely generated seeds.
     - despite the most used seeds like "42" or "1234".
6. Plot Output
   - Test accuracy with standard diviation
     - HOW WAS IT CALCULATED??
   - Convergence speed curves 
     - HOW WAS IT CALCULATED??
   - Spiking rate curves
   - Shannon entropy curve
   - Hidden layer spiking rate curves


## 2. Main Results
Our benchmarking yielde insights regarding SNNs on **temporal** data:

### 2.1 Outcome Metrics
   - 
### 2.2 Result of MLP on Randman
1. **Equivalence of Spiking vs. Non-Spiking Readouts:** We observed no significant accuracy difference between the baseline Spiking model and the Non-Spiking Max-Over-Time model. This indicates that as long as the hidden layer successfully extracts temporal coincidence features via spiking dynamics, the format of the output readout layer is not a severe bottleneck for performance.
2. **The Temporal Flaw of Information Maximization:** The original IM-Loss paper, tested on static images (CIFAR-10) over 4 timesteps, claims heavy penalties (e.g., $\lambda=2.0$) optimize information flow by forcing high firing rates. However, on the Randman temporal sequence, we found that performance severely degrades at $\lambda=2.0$. We only observed stable/positive effects at very low values ($\lambda=0.01$ to $0.1$). 
   * **Conclusion:** In static datasets, neurons merely need to pass pixel intensity forward. However, in temporal datasets, sparsity is a feature, not a bug; neurons act as precise coincidence detectors. Enforcing a heavy IM-Loss destroys this precision, turning precise temporal detectors into noisy metronomes, thereby destroying the network's ability to classify sequences.

### 2.3 Result of RSNN on SHD

## 3. Limitations
* **Dataset Complexity:** While Randman is a robust synthetic temporal dataset, testing this phenomenon on real-world neuromorphic audio (e.g., Spiking Heidelberg Digits) with Recurrent SNNs (RSNNs) would further validate whether the IM-Loss flaw holds true across all temporal sequence processing.
* **Network Depth:** The conclusions drawn here utilize a shallow 2-layer MLP. In deep networks (e.g., 5+ layers), the vanishing information bottleneck might naturally become severe enough that a heavier IM-Loss yields benefits that outweigh the loss of temporal precision.
* **Limited Temperal benchmark**: 

## 4. References

<a id="1">[1]</a> 
Yufei Guo, Yuanpei Chen. (NeurIPS 2022). 
IM-Loss: Information Maximization Loss for Spiking Neural Networks, DOI:10.52202/068431-0012.

<a id="2">[2]</a> 
Zenke, F., and Vogels, T.P. (2021). The Remarkable Robustness of Surrogate Gradient Learning for Instilling Complex Function in Spiking Neural Networks. Neural Computation 1–27. url: https://doi.org/10.1162/neco_a_01367

<a id="3">[3]</a> 
Cramer, B., Stradmann, Y., Schemmel, J., and Zenke, F. (2022).
The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks.
IEEE Transactions on Neural Networks and Learning Systems 33, 2744–2757.
https://doi.org/10.1109/TNNLS.2020.3044364.

<a id="4">[4]</a>
IM-Loss: Information Maximization Loss for Spiking Neural Networks
https://github.com/yfguo91/IM-Loss-Information-Maximization-Loss-for-Spiking-Neural-Networks