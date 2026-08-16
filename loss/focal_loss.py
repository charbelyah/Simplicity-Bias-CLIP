import torch
import torch.nn as nn
from typing import Optional

from .abstract_loss_func import AbstractLossClass
from metrics.registry import LOSSFUNC


def _focal_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    weight: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Multi-class focal loss based on:
    https://github.com/clcarwin/focal_loss_pytorch/blob/master/focalloss.py

    Args:
        input: logits of shape (N, C)
        target: class indices of shape (N,)
        gamma: focusing parameter
        weight: optional per-class weight tensor of shape (C,)

    Returns:
        Tensor of per-sample losses (N,)
    """
    assert input.dim() == 2, "input must be (N, C)"
    assert target.dim() == 1, "target must be (N,)"

    target = target.unsqueeze(1)  # (N, 1)
    logpt = torch.log_softmax(input, dim=-1)
    logpt = torch.clamp(logpt, min=-5.0, max=-0.01)  # for stability
    logpt = logpt.gather(1, target).view(-1)         # select true-class log prob
    pt = logpt.detach().exp()                        # p_t = exp(log(p_t))

    if weight is not None:
        # ensure tensor and device match
        weight = weight.to(device=input.device, dtype=input.dtype)
        at = weight.gather(0, target.view(-1))
    else:
        at = 1.0

    # Apply weighting and focal modulation
    logpt = logpt * at
    loss = -1.0 * (1.0 - pt) ** gamma * logpt

    return loss


@LOSSFUNC.register_module(module_name="focal_loss")
class FocalLoss(AbstractLossClass):
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        """
        Args:
            gamma: focusing parameter (default 2.0)
            alpha: optional list/tuple/tensor of per-class weights
        """
        super().__init__()
        self.gamma = gamma
        if isinstance(alpha, (list, tuple)):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.register_buffer('alpha', alpha if isinstance(alpha, torch.Tensor) else None)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.alpha if hasattr(self, 'alpha') else None
        losses = _focal_loss(inputs, targets, gamma=self.gamma, weight=weight)
        return losses.mean()
