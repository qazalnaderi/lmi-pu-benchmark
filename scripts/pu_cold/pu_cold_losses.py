"""Logit losses for labeled positives P and conditional-unlabeled U (S=0).

Conventions (shared with the existing SPMLMI benchmark):
    rho = annotation_rate = N_P / (N_P + N_U), the OBSERVED labeled fraction;
    pi  = assumed all-pairs biological positive prevalence, rho <= pi < 1.
    ratio_U_to_P = N_U / N_P = (1-rho)/rho (NOT rho).

Under SCAR, with P sampled from biological positives and U conditioned on S=0:
    R = pi * E_P[softplus(-f)] + (1-rho) * E_U[softplus(f)]
        - (pi-rho) * E_P[softplus(f)].
SCAR and pi are assumptions, not established by SPMLMI. Under SAR the risk may be biased.

The negative-risk correction uses Kiryo-style gradient ascent on the negative
term when it is < -beta. Loss values in that branch are optimization surrogates.
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x)))


def softplus(x):
    return np.logaddexp(0.0, x)


def check_pi(pi, annotation_rate):
    if not (np.isfinite(annotation_rate) and 0.0 < annotation_rate < 1.0):
        raise ValueError("annotation_rate must be finite and in (0,1)")
    if not (np.isfinite(pi) and annotation_rate - 1e-12 <= pi < 1.0):
        raise ValueError(f"pi={pi} must satisfy annotation_rate={annotation_rate:.6g} <= pi < 1")
    return float(annotation_rate)


class CorrectedConditionalUnnPU:
    """Corrected nonnegative PU risk, with P and U minibatch means separated."""
    def __init__(self, pi, annotation_rate, gamma=1.0, beta=0.0):
        self.pi = float(pi)
        self.annotation_rate = check_pi(self.pi, float(annotation_rate))
        if not (np.isfinite(gamma) and gamma > 0 and np.isfinite(beta) and beta >= 0):
            raise ValueError("gamma must be positive and beta nonnegative")
        self.gamma, self.beta = float(gamma), float(beta)

    def parts(self, lp, lu):
        lp, lu = np.asarray(lp), np.asarray(lu)
        if not len(lp) or not len(lu):
            raise ValueError("P and U logits must both be nonempty")
        rho = self.annotation_rate
        pos = self.pi * softplus(-lp).mean()
        neg = (1.0 - rho) * softplus(lu).mean() - (self.pi - rho) * softplus(lp).mean()
        return pos, neg

    def __call__(self, lp, lu):
        lp, lu = np.asarray(lp), np.asarray(lu)
        n_p, n_u = len(lp), len(lu)
        pos, neg = self.parts(lp, lu)
        gp_pos = self.pi * (sigmoid(lp) - 1.0) / n_p
        gp_neg = -(self.pi - self.annotation_rate) * sigmoid(lp) / n_p
        gu_neg = (1.0 - self.annotation_rate) * sigmoid(lu) / n_u
        clipped = neg < -self.beta
        if clipped:
            loss = -self.gamma * neg
            return loss, -self.gamma * gp_neg, -self.gamma * gu_neg, {"clipped": True, "pos": pos, "neg": neg}
        return pos + neg, gp_pos + gp_neg, gu_neg, {"clipped": False, "pos": pos, "neg": neg}


def uncorrected_unnpu_risk(lp, lu, pi):
    """Classic PU risk with U interpreted as full pool marginal; synthetic control."""
    return pi * softplus(-lp).mean() + softplus(lu).mean() - pi * softplus(lp).mean()


def _bce_logits(x, y):
    return np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))


class WeightedBCE:
    """U-as-negative loss with EXPLICIT positive weight w_pos.

    w_pos=.5 is RN/BALANCED BCE, not the prior-weighted comparator.
    w_pos=rho (or predeclared .05) is the prior-weighted comparator.
    """
    def __init__(self, w_pos):
        if not (np.isfinite(w_pos) and 0.0 < w_pos < 1.0):
            raise ValueError("w_pos must be finite and in (0,1)")
        self.w = float(w_pos)

    def __call__(self, lp, lu):
        lp, lu = np.asarray(lp), np.asarray(lu)
        if not len(lp) or not len(lu):
            raise ValueError("P and U logits must both be nonempty")
        loss = self.w * _bce_logits(lp, 1.0).mean() + (1.0 - self.w) * _bce_logits(lu, 0.0).mean()
        gp = self.w * (sigmoid(lp) - 1.0) / len(lp)
        gu = (1.0 - self.w) * sigmoid(lu) / len(lu)
        return loss, gp, gu, {"clipped": False}


def make_objective(arm, annotation_rate, pi=0.05):
    """Named arms match SPMLMI benchmark; explicit comparator prevents w=.5 confusion.

    - rn_balanced: RN benchmark, w=.5.
    - weighted_rho: observation-rate-weighted BCE, w=rho.
    - weighted_pi: prior-weighted BCE control, w=pi (e.g. predeclared .05).
    - corrected_pi: PU corrected risk for conditional U and assumed pi.
    """
    if arm == "rn_balanced":
        return WeightedBCE(0.5)
    if arm == "weighted_rho":
        return WeightedBCE(check_pi(annotation_rate, annotation_rate))
    if arm == "weighted_pi":
        check_pi(pi, annotation_rate)
        return WeightedBCE(pi)
    if arm == "corrected_pi":
        return CorrectedConditionalUnnPU(pi, annotation_rate)
    raise ValueError(f"unknown objective: {arm}")
