"""Compute the weighted cross-entropy of the query records."""
from __future__ import annotations

import torch


def weighted_query_loss(logits: torch.Tensor, y_query: torch.Tensor,
                        weights: torch.Tensor) -> torch.Tensor:
    """Sample-weighted cross-entropy over the query rows of one fine-tuning step."""
    assert logits.ndim == 3, f"logits must be (batch, n_classes, n_query), got {tuple(logits.shape)}"
    assert logits.shape[0] == 1, f"only batch size 1 is supported, got {logits.shape[0]}"
    target = y_query.reshape(1, -1).long().to(logits.device)
    n_query = target.shape[1]
    assert logits.shape[2] == n_query, f"logits carry {logits.shape[2]} query rows, labels {n_query}"
    w = weights.reshape(-1).to(dtype=logits.dtype, device=logits.device)
    assert w.shape[0] == n_query, f"weights carry {w.shape[0]} rows, query {n_query}"
    assert float(w.sum()) > 0.0, "the query rows of a step must carry positive total weight"
    per_record = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    return (per_record.reshape(-1) * w).sum() / w.sum()
