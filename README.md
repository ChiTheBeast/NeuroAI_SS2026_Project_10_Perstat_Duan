# NeuroAI_Group_10



<!-- ## Feature Description:
### lif_neuron.py
This is the leaky integrate-and-fire neuron implementation with integrate test function. For test purpose, uncomment the test function below. -->


# IM-Loss: Information Maximization Loss for Spiking Neural Networks

## 1. Project Summary
To address the information loss in spiking neural networks (SNNs) caused by binary spike quantization in the forward pass, Guo et al. proposed Information Maximization (IM) loss. This project investigates whether IM loss used as a regularizer in SNNs can improve classification accuracy on temporal tasks. To test this, a feedforward SNN was trained on the Randman toy task, and a recurrent SNN was trained on the Spiking Heidelberg Digits (SHD) dataset. For each model, we compared three configurations: a nonspiking leaky integrator output, a spiking leaky integrate and fire output, and a spiking output configuration trained with IM-loss regularization.

## 2. Repository Structure
The repository is structured as follows:

* `results_MLP/` & `results_recurrent/`: Output directories where JSON experiment logs, text summaries, and generated matplotlib figures are automatically saved. Also manually generated custom plots are saved in these directories.
* `src/`: Core source code directory:
  * `MLP/`: Repository for 2_layer_MLP 
    * `eval_acc_and_speed.py`, `plot_results.py`: Universal utilities for tracking convergence, calculating sparsity/entropy, and generating publication plots.
    * `train_baseline.py` & `main_baseline.py`: The execution engines for the 2-layer MLP on the Randman dataset.
    * `lif_neuron.py` & `two_layer_MLP.py`: The feedforward network architectures.
    * `loss_functions.py`: Contains our implemented Cross-Entropy and mathematically rigorous Per-Neuron IM-Loss.
  * `randman/`: Contains the standalone dataset generation logic.
  * `recurrent/`: Contains the isolated logic for the Recurrent SNNs trained on the SHD dataset, including specialized RSNN LIF neurons (`lif_neuron_rsnn.py`) and temporal sequence batching.
  * `evaluation_metrics.py`: provids the `NetworkDiagnostics` class designed to evaluate and profile Spiking Neural Networks. It is fully compatible with both Feedforward Spiking MLPs and Recurrent SNNs
  * `surrogate_gradient.py`: provides basic surrogate gradient function for snn.
  

## 3. How to Run
The project requires **Python 3.12**. You can recreate the environment using either Conda or pip.
1. Install the required dependencies:
```bash
# Using pip (Recommended for quick setup):
pip install -r requirements.txt

# Alternatively, using Conda:
conda create --name neuroai_snn python=3.12
conda activate neuroai_snn
pip install -r requirements.txt
```

## 4. Author Contribution:
- **Zhaocong Duan** wrote the data generation pipelines for the Randman dataset, the Readme, part of the technical note, implemented the lambda sweep, built the automated plotting/evaluation suite, implemented the feedforward Spiking MLP baseline architectures and generated the results plots.
- **Yona Perstat** implemented the Recurrent SNN architecture, integrated the Spiking Heidelberg Digits (SHD) dataset, structured the evaluation matrices for sequence processing, and explored Continuous Linear vs. Leaky Integrator readouts, wrote the code for the LIF neuron and the loss functions 
- All authors contributed to the code debbuging, modification, refactoring and refining.
- All authors contributed to the project planning, debugging, and the final presentation design.
## 5. Documantation of LLM Usage
We mainly used Google Gemini (3.1 Pro/Extended thinking) to assist in codebase debugging, refactoring repetitive boilerplate code, generating the matplotlib visualization scripts, and verifying the mathematical derivatives. It was also used to analyze the theoretical implications of applying static-image IM-Loss to temporal coincidence detection networks. We manually reviewed, tested, and validated all generated code.