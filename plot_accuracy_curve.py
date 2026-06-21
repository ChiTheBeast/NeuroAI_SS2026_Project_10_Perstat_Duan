"""
Visualization Utility
=====================
Contains functions for plotting training metrics, accuracy curves,
and SNN-specific visualizations.
"""

import matplotlib.pyplot as plt
import os


def plot_accuracy_curve(train_acc_list, test_acc_list, save_path='accuracy_curve.png'):
    """
    Plots training and testing accuracy over epochs and saves the figure.

    Args:
        train_acc_list (list): List of training accuracies per epoch.
        test_acc_list (list): List of testing accuracies per epoch.
        save_path (str): The file path where the image will be saved.
    """
    epochs = range(1, len(train_acc_list) + 1)

    plt.figure(figsize=(10, 6))

    # Plot both training and testing curves
    if train_acc_list:
        plt.plot(epochs, train_acc_list, label='Train Accuracy', marker='o', color='blue')
    if test_acc_list:
        plt.plot(epochs, test_acc_list, label='Test Accuracy', marker='s', color='orange')

    plt.title('Model Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # Ensure the directory exists if you specify a nested path
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None

    plt.savefig(save_path, bbox_inches='tight')
    plt.close()  # Close the figure to free up memory
    print(f"Accuracy curve saved to: {save_path}")



    # this code will be later needed in main when you want to evaluate
    # whichever  model u want to use

    # from utils.metrics import evaluate_model
    # from utils.plotting import plot_accuracy_curve
    #
    # # Create the "clipboards" (empty lists) before training starts
    # train_accuracies = []
    # test_accuracies = []
    # epochs = 50
    #
    # for epoch in range(epochs):
    #     # ... [Your training code goes here] ...
    #
    #     # 2. Use your evaluation code to get the number for this specific epoch
    #     train_acc = evaluate_model(model, train_loader, device)
    #     test_acc = evaluate_model(model, test_loader, device)
    #
    #     # 3. Save the numbers to your lists
    #     train_accuracies.append(train_acc)
    #     test_accuracies.append(test_acc)
    #
    #     print(f"Epoch {epoch} finished! Test Acc: {test_acc}%")
    #
    # # 4. Training is entirely finished!
    # # Now, hand the lists over to your plotting code
    # plot_accuracy_curve(train_accuracies, test_accuracies, save_path='my_model_results.png')