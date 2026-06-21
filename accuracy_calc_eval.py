"""
Universal Network Evaluation Utility
====================================
This utility provides a standardized evaluation loop compatible with both
Artificial Neural Networks (ANNs) and Spiking Neural Networks (SNNs).

Compatible Datasets:
    - Static Images (e.g., MNIST, CIFAR) -> Input shape: [Batch, Channels, H, W]
    - Neuromorphic/Spike Trains (e.g., SHD, Randman, DVS) -> Input shape: [Batch, Time, Features]

Requirements for Models:
    - Standard ANNs: Must output raw logits of shape [Batch, Classes].
    - SNNs (LIF): Must internally simulate over time steps and return an
      aggregated output (e.g., total spike counts or final membrane potentials)
      with shape [Batch, Classes].
"""

import torch


def evaluate_model(model, test_loader, device):
    """
    Evaluates any compatible PyTorch ANN or SNN model.

    Args:
        model (torch.nn.Module): The network model (ANN or SNN).
        test_loader (torch.utils.data.DataLoader): Test dataset loader.
        device (torch.device): 'cuda' or 'cpu'.

    Returns:
        float: The final accuracy percentage.
    """
    model.eval()  # tells PyTorch model that we are in evaluation mode
    correct = 0  # init the score to keep track how many questions the model got right
    total = 0  # init the score to keep track how many questions the model answered in total

    with torch.no_grad():
        for inputs, labels in test_loader:  # gives the data to the model in chunks
            inputs, labels = inputs.to(device), labels.to(device)  # moves the data so Pytorch does not crash

            # Forward pass: SNNs must return time-aggregated predictions here
            outputs = model(inputs)

            # Find the index of the highest score/spike count along class dimension
            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()  # calculates how many predictions were correct

    acc = 100. * correct / total  # this gives us the percentage of correct guesses
    return acc

