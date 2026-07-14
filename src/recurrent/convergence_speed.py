"""
Convergence Speed Utility for SNN Benchmarking
===================================================
This module measures how quickly a model learns across training epochs
to evaluate the convergence speed of our spiking vs. non-spiking models.
"""

import time


class ConvergenceSpeedTracker:
    def __init__(self, target_accuracy=80.0):   # the value for target_accuracy has to be changed
        """
        Args:
            target_accuracy (float): The goal accuracy score we want the model to hit.
        """
        self.target_accuracy = target_accuracy  # the goal accuracy score we want the model to hit
        self.accuracy_history = []  # a list to store the accuracy of every single epoch
        self.time_history = []  # tracks the clock time taken per epoch

        self.converged_epoch = None  # tracks the exact epoch number when the model crossed the finish line
        self.total_training_time_to_target = 0.0  # measures cumulative seconds spent before hit target
        self.start_time = None  # internal anchor to time the epochs

    def start_epoch(self):
        """Call this right before the training loop of an epoch begins."""
        self.start_time = time.time()  # grabs the current wall-clock time

    def end_epoch(self, epoch_number, current_validation_accuracy):
        """
        Call this right after evaluating the model at the end of an epoch.
        """
        epoch_duration = time.time() - self.start_time  # calculates how many seconds this epoch took

        self.accuracy_history.append(current_validation_accuracy)  # save the score of this round
        self.time_history.append(epoch_duration)  # save the duration of this round

        # Check if the model has officially hit the target accuracy we want!
        if current_validation_accuracy >= self.target_accuracy and self.converged_epoch is None:
            self.converged_epoch = epoch_number  # log the winning epoch number
            self.total_training_time_to_target = sum(self.time_history)  # adds up total seconds spent to get here

    def get_benchmark_report(self):
        """
        Generates the final metrics dictionary for your team's comparison tables.
        """
        report = {
            "Target Accuracy Set": f"{self.target_accuracy}%",
            "Reached Target": self.converged_epoch is not None,
            "Epochs to Converge": self.converged_epoch if self.converged_epoch is not None else "Did not converge",
            "Total Time to Target": f"{self.total_training_time_to_target:.2f} seconds" if self.converged_epoch is not None else "N/A",
            "Peak Accuracy Achieved": max(self.accuracy_history) if self.accuracy_history else 0.0,
            "Total Training Duration": f"{sum(self.time_history):.2f} seconds"
        }
        return report

