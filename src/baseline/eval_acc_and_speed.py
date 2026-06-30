import torch
import time
import random
import numpy as np

def set_seed(seed: int):
    """
    Forces Python, NumPy, and PyTorch to be completely deterministic.
    This guarantees that every run with the same seed gets the exact same
    dataset, initial weights, and data splits.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # These two lines force cuDNN to use deterministic algorithms
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# def evaluate_model(model, test_loader, device, output_type='spiking', time_dim=0):
#     model.eval()
#     correct = 0
#     total = 0

#     with torch.no_grad():
#         for inputs, labels in test_loader:
#             inputs, labels = inputs.to(device), labels.to(device)
            
#             # FIX 1: Transpose the inputs to match [Time_steps, Batch_size, Features]
#             inputs = inputs.transpose(0, 1)

#             raw_outputs = model(inputs)

#             # FIX 2: Grab spikes [0] for spiking eval, or mem [1] for non-spiking eval
#             if isinstance(raw_outputs, tuple):
#                 if output_type == 'spiking':
#                     outputs = raw_outputs[0] # Evaluate using spikes
#                 else:
#                     outputs = raw_outputs[1] # Evaluate using membrane potential
#             else:
#                 outputs = raw_outputs

#             if outputs.dim() == 3:
#                 if output_type == 'spiking':
#                     outputs = outputs.sum(dim=time_dim)
#                 elif output_type == 'linear_mean':
#                     outputs = outputs.mean(dim=time_dim)
#                 elif output_type == 'linear_max':
#                     outputs, _ = outputs.max(dim=time_dim)

#             _, predicted = outputs.max(1)
#             total += labels.size(0)
#             correct += predicted.eq(labels).sum().item()

#     return 100. * correct / total

def evaluate_model(model, loader, device, output_type='spiking', time_dim=0):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.transpose(0, 1)

            # Pass the spiking flag dynamically based on evaluation type
            is_spiking = True if output_type == 'spiking' else False
            spikes2, mem2, _, _ = model(inputs, spiking_output=is_spiking)

            if output_type == 'spiking':
                outputs = spikes2.sum(dim=time_dim)
            elif output_type == 'linear_mean':
                outputs = mem2.mean(dim=time_dim)
            # elif output_type == 'linear_sum':  # <--- CHANGED
            #     outputs = mem2.sum(dim=time_dim) # <--- CHANGED
            elif output_type == 'linear_max':
                outputs, _ = mem2.max(dim=time_dim)
            else:
                # Safety net to catch typos in the output_type string
                raise ValueError(f"Unknown output_type provided: {output_type}")

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total


class ConvergenceSpeedTracker:
    def __init__(self, target_accuracy=80.0):
        self.target_accuracy = target_accuracy
        self.accuracy_history = []
        self.time_history = []
        self.converged_epoch = None
        self.total_training_time_to_target = 0.0
        self.start_time = None

    def start_epoch(self):
        self.start_time = time.time()

    def end_epoch(self, epoch_number, current_validation_accuracy):
        epoch_duration = time.time() - self.start_time
        self.accuracy_history.append(current_validation_accuracy)
        self.time_history.append(epoch_duration)

        if current_validation_accuracy >= self.target_accuracy and self.converged_epoch is None:
            self.converged_epoch = epoch_number
            self.total_training_time_to_target = sum(self.time_history)

    def get_benchmark_report(self):
        report = {
            "Target Accuracy Set": f"{self.target_accuracy}%",
            "Reached Target": self.converged_epoch is not None,
            "Epochs to Converge": self.converged_epoch if self.converged_epoch is not None else "Did not converge",
            "Total Time to Target": f"{self.total_training_time_to_target:.2f} seconds" if self.converged_epoch is not None else "N/A",
            "Peak Accuracy Achieved": f"{max(self.accuracy_history):.2f}%" if self.accuracy_history else "0.0%",
            "Total Training Duration": f"{sum(self.time_history):.2f} seconds"
        }
        return report