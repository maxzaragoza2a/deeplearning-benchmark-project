"""Shrinkage Mahalanobis distance as a whitening of the embeddings.

Mahalanobis(x, y) = ||W x - W y|| with W = Sigma_a^(-1/2), where Sigma is the covariance
shared by all classes (within-class: each embedding centered on its class mean, as in LDA)
and Sigma_a = (1 - a) Sigma + a tr(Sigma)/d I its shrinkage toward the identity: with 640-d
embeddings and few images per class, the small eigenvalues of Sigma are badly estimated and
1/lambda would amplify that noise.

W is rescaled by sqrt(tr(Sigma)/d) so that the mean variance is unchanged: a = 1 gives an
orthogonal W (the Euclidean distance exactly), and the logit scale of the Euclidean runs
stays valid.
"""

from __future__ import annotations

import numpy as np
import torch


def within_class_covariance(embeddings: torch.Tensor, labels) -> torch.Tensor:
    """Shared within-class covariance (d, d), in float64."""
    x = embeddings.double()
    labels = np.asarray(labels)
    centered = x.clone()
    for label in np.unique(labels):
        rows = torch.from_numpy(np.flatnonzero(labels == label))
        centered[rows] -= x[rows].mean(dim=0, keepdim=True)
    return centered.T @ centered / max(len(x) - 1, 1)


def shrinkage_whitening(sigma: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """W (d, d) such that ||W(x - y)|| is the shrinkage Mahalanobis distance (mean variance kept)."""
    if not 0.0 < shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in (0, 1], got {shrinkage}")
    eigenvalues, eigenvectors = torch.linalg.eigh(sigma.double())
    eigenvalues = eigenvalues.clamp_min(0.0)
    mean_variance = eigenvalues.mean().clamp_min(1e-12)
    shrunk = (1 - shrinkage) * eigenvalues + shrinkage * mean_variance
    return (eigenvectors / shrunk.sqrt()).T * mean_variance.sqrt()
