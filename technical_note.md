# Technical Note: NeuroAI Project Group 10 (Z.Duan, Y.Perstat) Information Maximization on Temporal Datasets

## 1. Method
### 1.1 Training Dataset / Benchmark
To evaluate the models across different levels of complexity, we utilized two distinct datasets:
- **Randman[[2]](#2)**: A synthetic benchmark consisting of smooth, random non-linear manifolds embedded in a high-dimensional space.

- **Spiking Heidelberg Digits (SHD)[[3]](#3):** A neuromorphic, spatio-temporal auditory dataset featuring spoken digits (0–9) in English and German. The data is encoded as spike events across 700 frequency channels, generated via a physiological model of the human cochlea. The dataset comprises 10,420 samples (8,156 training and 2,264 test) from 12 distinct speakers, with two speakers reserved exclusively for the test set.

### 1.2 Architecture
To match the temporal and spatial demands of the datasets, two different network topologies were employed. Both models share standard Leaky Integrate-and-Fire (LIF) dynamics (following Guo et al.) and scaled normal weight initialization[[5]](#5), differing only in their connectivity:

- Multi-Layer Perceptron (MLP) Spiking Network: Trained on the Randman classification task, this model uses a strictly feedforward, single hidden layer topology with LIF neurons:
  - Input Layer: 10 units (receiving the synthetic manifold features).
  - Hidden layer: 128 fully connected feedforward LIF neurons ($\tau_{hidden} = 0.85$).
  - Output layer: 10 units representing the distinct dataset classes ($\tau_{out}=0.95$).
- Recurrent Spiking Neural Netwok (RSNN): Trained on the Spiking Heidelberg Digits (SHD) dataset, this model uses one single hidden layer: 
  - Input layer: 700 units (receiving cochlear channel spike trains).
  - Hidden layer: 128 fully connected recurrent LIF neurons. ($\tau_{hidden} = 0.85$).
  - Output layer: 20 units (representing the spoken digit classes) ($\tau_{out}=0.99$).


### 1.3 Experimental Conditions and Model Variants
All models use LIF-neurons as uIn all models the hidden layers and overall architectures stayed the same. nits.
- SNN with non-spiking output (Leaky Integrator)
  - Employs an output layer of continuous Leaky Integrators evaluated via a Max-over-time reduction (peak voltage). Optimized via standard Cross-Entropy (CE) loss 

- SNN with spiking output
  - Utilizes LIF neurons with a Sum-over-time rate-coded readout that aggregates discrete binary spike counts. Optimized via surrogate-gradient Cross Entropy-loss 
- SNN with spiking output and IM loss
  - Identical architectural framework and sum-over-time readout as the Spiking Baseline, but regularized via an augmented objective function ($L_{Total} =L_{CE} +\lambda * L_{IM}$ ). Regularization intensity is evaluated using mild ($\lambda=0.1$) and strong ($\lambda=2.0$) penalty coefficients.


<!-- The original authors' code[[4]](#4) utilized a global mean across all neurons, we implemented a mathematically rigorous **Per-Neuron** IM-Loss. This forces every individual neuron to approach the optimal sub-threshold voltage ($V_{th}$), preventing the network from artificially inflating global entropy by turning "dead" neurons into pure noise generators. However, the result of the original methode which provided by the paper[[1]](#1) is also shown in the result section as reference. -->
  
### 1.4 Pipeline
This section discribes how our benchmarking pipeline works. We devide the pipeline according to the two datasets we are using (Randman and SHD),  because due to the different feature of datasets, the pipelines are slitly different.

The work was inplemented by folloging enumerated sequence. The implementation of the main.py script also follow the following pipeline.

#### 1.4.1 MLP Randman Pipline

1. Data Generation (Randman Manifold):
   - Sample Size: 5000
   - classes: 10
   - Manifold Dimension: 2
   - Embedding Dimension: 10
   - Smoothness $\alpha$: 2.0
   - Data Split: 70% Training, 15% Validation, and 15% Testing.
   - Batch Size: 64.
   - Time steps: 50
2. Network: MLP
3. Experimental Modes
   1. Non Spiking
   2. Spiking
   3. Spiking + IM loss
4. Training
   - Adam optimizer with standard learning rate of $1*10^{-3}$
   - Patience Mechanism: max 200 epochs 
5. Diagnostics & Multi-Seed Benchmarking
   - 5 randomely generated seeds.
6. Plot Output
   - Test accuracy with standard diviation
     - HOW WAS IT CALCULATED??
   - Convergence speed curves 
     - HOW WAS IT CALCULATED??
   - Spiking rate curves
   - Shannon entropy curve
   - Hidden layer spiking rate curves

#### 1.4.2 RSNN SHD Pipeline

 1. Data Preprocessing:   
      - The original event-based SHD spike trains were discretized into 10 ms temporal bins, resulting in a fixed input tensor of shape [100, batch_size, 700] (representing [time_steps, batch_size, frequency_channels]).

      - We performed a 90/10 training/validation split on the official training set using a fixed random seed (manual_seed(96)) to ensure a deterministic distribution. The original test set remained reserved as a held-out benchmark
1. Training
   - Optimizer: Adamax ("Learning Rate" $= 2×10^{-4},\space β_1=0.9,\space β_2=0.999$). 
   - Learning Rate Schedule: ReduceLROnPlateau scheduler; factor = 0.5, patience = 8 epochs. 
   - 	SNN Dynamics Parameters:
     - Surrogate Gradient: SuperSpike ($α=100.0$). 
     - Hidden Layer: Membrane decay ($τ_{decay} = 0.85$), threshold ($V_{th} = 1.0$ ). 
     - Output Layer: Passive integration decay ($τ_{out\_decay}= 0.99$). 
     - Training Parameters: Max 200 epochs; early stopping patience = 20 epochs monitored via validation accuracy. 
     - Experimental Modes: We evaluated 4 distinct configurations as detailed in ----- (Non-Spiking Baseline, Spiking Baseline, Mild IM-Regularization, and Strong IM-Regularization).
2. Operational Pipeline Workflow
   - Batch Ingestion: Frame tensors transferred asynchronously to hardware via PyTorch DataLoaders using pin_memory=True. 
   - Temporal Forward Propagation: 3D input unrolled sequentially over 100 time steps; hidden states aggregate feedforward and recurrent currents per step to update membrane potentials and generate binary spikes via a Heaviside step function. 
   - Readout Logit Reduction: 3D tensor history [Time, Batch, Classes] collapsed into 2D representations: 
   - Spiking Modes: Sum-over-time rate-code accumulation. 
   - Non-Spiking Mode: Max-over-time passive peak voltage extraction. 
   - Error Backpropagation: Evaluation via standard Cross-Entropy ($L_{CE}$). Regularized configurations append an Information Maximization penalty ($L_{IM}$) yielding $L_{Total} =L_{CE}+λL_{IM}$. Parameters optimized through Backpropagation Through Time (BPTT) using continuous surrogate derivatives. 
   - Patience Mechanism: max 200 epochs 
3. Diagnostics & Benchmarking Protocol
   - 	Statistical Robustness: Model execution across 5 independent random seeds ($[3129, 1337, 67, 5892, 9060]$); metrics reported as "Mean $±$ Standard Deviation". 
   - Accuracy Metrics:
     - Calculation: Derived by applying an argmax operation over the reduced 2D output logits to identify the predicted class, computing a direct boolean comparison against true target labels, and dividing total correct matches by total sample count. 
     - Tracking: Logged per epoch for training and validation sets; final test accuracy evaluated on the held-out test split using the peak  validation checkpoint. 
     - Convergence Speed: Total epoch count required to achieve or cross a target validation accuracy baseline of $70.0\%$.
     - Spiking Diagnostics: Global hidden layer average firing probability per time bin, calculated via mathematical tensor reduction (total actual spikes divided by total tensor elements). 
     - Logged Performance Trajectories: Epoch-by-epoch historical tracking curves recording training/validation accuracy, Information Maximization regularization loss ($L_{IM}$), and hidden layer spiking probability density.
4. Plot Output
   - Test accuracy with standard diviation
     - $Accuracy = \frac{N_{correct}}{N{total}} \times 100$
   - Convergence speed curves 
     - How many epochs does a certain model need to reach the target validation accuracy.
   - Spiking rate curves
   - Shannon entropy:
     - $H = - \sum p \log_2(p)$ with $p =$  Firing Probability
     - $H_{norm}=\frac{H}{\log_2(N)}$
   - Hidden layer spiking rate curves


## 2. Main Results
Our benchmarking yielde insights regarding SNNs on **temporal** data:

### 2.1 Outcome Metrics
   - 
### 2.2 Result of MLP on Randman
Randman MLP 
Accuracy: 
Add the standard deviation values + the plot 
Configuration	

| Model / Configuration          | Train Accuracy (%) | Validation Accuracy (%) | Test Accuracy (%) |
|--------------------------------|--------------------|-------------------------|-------------------|
| Non-Spiking Baseline           | 86.4 ± SD          | 83.2 ± SD               | 81.6 ± SD         |
| Spiking Baseline               | 84.8 ± SD          | 81.2 ± SD               | 80.9 ± SD         |
| IM-Loss (λ = 0.1)              | 88.8 ± SD          | 86.5 ± SD               | 85.6 ± SD         |
| IM-Loss (λ = 2.0)              | 87.4 ± SD          | 84.2 ± SD               | 83.6 ± SD         |

While configurations with IM loss reached higher mean test accuracies than the baselines, with the mild penalty (λ=0.1) achieving the highest mean at 85.6%. However, their standard deviations overlap significantly. Because formal statistical testing was not performed, no statements regarding mathematical significance can be made.
1. **Equivalence of Spiking vs. Non-Spiking Readouts:** We observed no significant accuracy difference between the baseline Spiking model and the Non-Spiking Max-Over-Time model. This indicates that as long as the hidden layer successfully extracts temporal coincidence features via spiking dynamics, the format of the output readout layer is not a severe bottleneck for performance.
2. **The Temporal Flaw of Information Maximization:** The original IM-Loss paper, tested on static images (CIFAR-10) over 4 timesteps, claims heavy penalties (e.g., $\lambda=2.0$) optimize information flow by forcing high firing rates. However, on the Randman temporal sequence, we found that performance severely degrades at $\lambda=2.0$. We only observed stable/positive effects at very low values ($\lambda=0.01$ to $0.1$). 
   * **Conclusion:** In static datasets, neurons merely need to pass pixel intensity forward. However, in temporal datasets, sparsity is a feature, not a bug; neurons act as precise coincidence detectors. Enforcing a heavy IM-Loss destroys this precision, turning precise temporal detectors into noisy metronomes, thereby destroying the network's ability to classify sequences.

### 2.3 Result of RSNN on SHD

## 3. Limitations
### 3.1 Statistical and Parameter Constraints: 
No statistical tests were performed to evaluate the significance of the results. Due to time limitations, only a limited number of IM loss strength coefficient ($λ$) values were evaluated executing a sweep using the MLP on the randman dataset. A more comprehensive sweep of this coefficient is necessary, as the optimal value likely depends on the network depth and overall architecture. Using a static IM loss coefficient forces the network to maintain a rigid firing rate throughout the entire training process. Implementing a dynamic schedule, where a strong initial IM penalty decays over time, could allow the network to prioritize task accuracy later in training and naturally settle into a sparser, more energy efficient state.

Furthermore, the efficacy of the Information Maximization (IM) loss is likely sensitive to other hyperparameters, such as the learning rate and the steepness of the surrogate gradient ($α$). A systematic sweep of the gradient steepness is required to obtain definitive conclusions. Additionally, because the original paper paired the IM loss with evolutionary surrogate gradients, the accuracy improvements reported in their study might stem from the evolutionary optimization technique rather than the IM loss itself.

### 3.2 Dataset constraints: 
Because IM loss inherently encourages a broader distribution of neural activity, it may prove redundant if a model already fires at an optimal rate for a given task. To verify this, more complex datasets must be investigated. While the Spiking Heidelberg Digits (SHD) dataset serves as a temporal benchmark, the temporal dimension is not strictly necessary to solve many of its classes; high accuracy can still be achieved without deep temporal processing. Testing on a truly temporal dataset would offer a superior baseline for training spiking neural networks. Ultimately, because this project only evaluated the IM loss on two datasets, a generalized conclusion regarding its effectiveness cannot be drawn. 

### 3.3 Architectural constraints: 
The network capacity was fixed, restricting hidden layers to 128 neurons and focused exclusively on shallow topologies. Consequently, the scalability of Information Maximization (IM) loss across overparameterized or underparameterized regimes remains unexplored. Because the original IM formulation was designed to stabilize deep architectures, its regularizing effects may be marginal in compact networks. In deep models (e.g., 5+ layers), the vanishing information bottleneck and dead neuron problems worsen exponentially with depth; thus, the information-theoretic benefits of IM loss would likely outweigh any degradation in temporal precision.

### 3.4 Neuron dynamics and Implementation Factors: 
The membrane potential decay ($\tau$)  for both the hidden and output layers were treated as fixed hyperparameters rather than learnable parameters. This constraint forces the network to adapt its weights to a rigid temporal memory window, which might interact poorly with the IM loss regularization. Additionally, because the IM loss is calculated using batch level statistics to estimate entropy over the batch, a constrained batch size limits the accuracy of the underlying probability distributions used in the calculation. 

Finally, the choice of hard reset leaky integrate and fire neurons acts as a limiting factor. The IM loss directly targets the membrane potentials of the hidden layer. However, a hard reset mechanism forces the membrane potential exactly to zero immediately after a spike occurs. By forcing this reset, the model discards valuable temporal information, potentially requiring the IM loss to work harder to sustain network activity and ultimately confounding the true capabilities of the architecture.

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

<a id="5">[5]</a>
Friedemann Zenke. (2019). SpyTorch (Version v0.3) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.3724018