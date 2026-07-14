"""
Universal Evaluation Utility for snnTorch & PyTorch
===================================================
This module provides a robust evaluation function that automatically handles
different model outputs (tensors or snnTorch tuples) and aggregates time dimensions
based on the research benchmark requirements.
"""

import torch


def evaluate_model(model, test_loader, device, output_type='spiking', time_dim=0):
    """
    Evaluates any PyTorch or snnTorch model dynamically.

    Args:
        model (torch.nn.Module): The model to evaluate.
        test_loader (DataLoader): The test dataset loader.
        device (torch.device): 'cuda' or 'cpu'.
        output_type (str):
            - 'spiking': For binary spiking outputs (sums spikes over time).
            - 'linear': For non-spiking readouts (averages continuous voltage over time).
            - 'static': For standard non-spiking ANNs (no time dimension).
        time_dim (int): The dimension where time is located.
                        Default 0 means [Time, Batch, Classes].
                        Set to 1 if they used [Batch, Time, Classes].
    """
    model.eval()  # tells PyTorch model that we are in evaluation mode
    correct = 0  # init the score to keep track how many questions the model got right
    total = 0  # init the score to keep track how many questions the model answered in total

    with torch.no_grad():
        for inputs, labels in test_loader:  # gives the data to the model in chunks
            inputs, labels = inputs.to(device), labels.to(device)  # moves the data so Pytorch does not crash

            # 1. Run the model forward pass
            raw_outputs = model(inputs)

            # 2. Automatically handle snnTorch tuples (spk_rec, mem_rec)
            # If they returned a tuple, we grab the first element (spikes or logits)
            if isinstance(raw_outputs, tuple):
                outputs = raw_outputs[0]
            else:
                outputs = raw_outputs

            # 3. Dynamic Time Aggregation based on your Research Question
            if outputs.dim() == 3:  # The model output contains a Time dimension
                if output_type == 'spiking':
                    # Research Variant A: Sum binary spikes over time
                    outputs = outputs.sum(dim=time_dim)
                elif output_type == 'linear':
                    # Research Variant B: Average the accumulated continuous voltage over time
                    outputs = outputs.mean(dim=time_dim)

            # 4. Standard Accuracy Math (Now guaranteed to be [Batch, Classes])
            # Find the index of the highest score/spike count along class dimension
            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()  # calculates how many predictions were correct

    acc = 100. * correct / total  # this gives us the percentage of correct guesses
    return acc

