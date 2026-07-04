import torch
import torch.nn as nn

"""
Surrogate Gradient Functions for Spiking Neural Networks.

This module contains classes for surrogate gradients used to approximate 
the derivative of the spiking step function during backpropagation.

Available gradients:
- Arctangent (ATan): Mathematically smooth with a heavy-tailed distribution. 
  Highly accurate for preserving gradient flow, but computationally heavier 
  due to power and trigonometric operations.
- SuperSpike (Fast-Sigmoid): A highly popular, computationally lightweight 
  alternative. It is slightly less mathematically precise because it uses a 
  fast algebraic approximation (absolute values), but it significantly speeds 
  up training while maintaining strong performance.
"""


class ATanSurrogate(torch.autograd.Function):
    """
    Arctangent surrogate gradient.
    Smooth, bell-shaped derivative. Great for preserving gradient flow.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        # I will update this later, so we can toggle the spiking behavior easier on and off
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, = ctx.saved_tensors
        alpha = ctx.alpha

        # dO/dx = (alpha / 2) / (1 + (alpha * pi/2 * x)^2)
        surrogate_grad = (alpha / 2.0) / (1.0 + (alpha * (torch.pi / 2.0) * x).pow(2))
        return grad_output * surrogate_grad, None


class SuperSpikeSurrogate(torch.autograd.Function):
    """
    SuperSpike (Fast-Sigmoid) surrogate gradient.
    Computationally cheaper as it relies on absolute values instead of powers/trig.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, = ctx.saved_tensors
        alpha = ctx.alpha

        # dO/dx = 1 / (1 + alpha * |x|)^2
        surrogate_grad = 1.0 / (1.0 + alpha * x.abs()).pow(2)
        return grad_output * surrogate_grad, None


class SpikingActivation(nn.Module):
    """
    Module wrapper that allows easy switching between surrogate gradient methods. Alpha can be changed here as well!
    """

    def __init__(self, method: str = 'superspike', alpha: float = 10.00):
        super().__init__()
        self.alpha = alpha
        self.method = method.lower()

        # Map the string to the specific apply function
        if self.method == 'atan':
            self.sg_fn = ATanSurrogate.apply
        elif self.method == 'superspike':
            self.sg_fn = SuperSpikeSurrogate.apply
        else:
            raise ValueError(f"Unknown surrogate method: {method}. Choose 'atan' or 'superspike'.")

    def forward(self, mem: torch.Tensor, v_th: float) -> torch.Tensor:
        """
        Args:
            mem (torch.Tensor): The current membrane potential.
            v_th (float): The spiking threshold.
        Returns:
            torch.Tensor: Spikes (0.0 or 1.0).
        """
        centered_mem = mem - v_th
        return self.sg_fn(centered_mem, self.alpha)