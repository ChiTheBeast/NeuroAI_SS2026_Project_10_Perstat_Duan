# NeuroAI_Group_10



<!-- ## Feature Description:
### lif_neuron.py
This is the leaky integrate-and-fire neuron implementation with integrate test function. For test purpose, uncomment the test function below. -->


# IM-Loss: Information Maximization Loss for Spiking Neural Networks

## 1. Project Summary
This project investigates whether the Information Maximization (IM) Loss, originally proposed to solve information bottlenecks in SNNs on static images, generalizes to highly temporal classification tasks. We hypothesize that while IM-Loss forces high entropy, heavy application ($\lambda$) on temporal data degrades performance by turning precise temporal coincidence detectors into noisy, over-active neurons. We compare non-spiking (Leaky Integrator) and spiking (LIF) 2-layer MLPs on the Randman dataset, applying a mathematically strict per-neuron IM-Loss to evaluate temporal feature retention.

## 2. Repository Structure
The repository is structured as follows:
* `src/`: Contains all source code for the models, metrics, and training loops.
  * `MLP/`: Contains the core models (`two_layer_MLP.py`, `lif_neuron.py`), dataset loaders (`randman_dataset.py`), and the main execution script (`main_baseline.py`).
  * `loss_functions.py`: Contains the implementation of Cross-Entropy and the Per-Neuron IM-Loss.
  * `evaluation_metrics.py`: Contains the `NetworkDiagnostics` class for tracking sparsity, entropy, and dead neurons.
  * `plot_results.py`: Handles the generation of all academic plots (accuracy, convergence, traces).
* `results_chi/`: Auto-generated folder where JSON execution logs, terminal summaries, and `.png` plots are saved.
* `technical_note.md`: Summarizes the scientific methods, key findings, and limitations of this project.
* `requirements.txt`: Python dependencies required to run the environment.

## 3. How to Run
**Prerequisites:** Python 3.9+ is recommended. 
1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt