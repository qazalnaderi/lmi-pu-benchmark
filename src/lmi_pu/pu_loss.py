import torch
import torch.nn.functional as F


def nnpu_risk(
    positive_logits: torch.Tensor,
    unlabeled_logits: torch.Tensor,
    class_prior: float,
    beta: float = 0.0,
    gamma: float = 1.0,
):
    if not 0.0 < class_prior < 1.0:
        raise ValueError("class_prior must be between 0 and 1")

    # Positive examples treated as positive
    positive_risk = (
        class_prior
        * F.softplus(-positive_logits).mean()
    )

    # Negative-class risk estimated from U and P
    negative_risk = (
        F.softplus(unlabeled_logits).mean()
        - class_prior
        * F.softplus(positive_logits).mean()
    )

    # Non-negative correction from nnPU
    if negative_risk < -beta:
        objective = -gamma * negative_risk
    else:
        objective = positive_risk + negative_risk

    return objective, negative_risk.detach()