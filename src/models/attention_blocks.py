"""Spatio-temporal attention blocks for graph-shaped building features."""

from __future__ import annotations

import torch
from torch import nn


class SpatioTemporalAttentionBlock(nn.Module):
    """Apply temporal attention per entity, then spatial attention per timestep."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be positive and divisible by num_heads.")

        self.temporal_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.spatial_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 4 or valid.shape != tokens.shape[:3]:
            raise ValueError("Expected tokens [B,H,E,D] and valid mask [B,H,E].")

        batch, steps, entities, width = tokens.shape
        temporal = tokens.permute(0, 2, 1, 3).reshape(batch * entities, steps, width)
        temporal_valid = valid.permute(0, 2, 1).reshape(batch * entities, steps)
        temporal_key_padding = _safe_key_padding_mask(temporal_valid)
        temporal_update, _ = self.temporal_attention(
            temporal,
            temporal,
            temporal,
            key_padding_mask=temporal_key_padding,
            need_weights=False,
        )
        temporal = self.temporal_norm(temporal + self.dropout(temporal_update))
        temporal = temporal.masked_fill(~temporal_valid.unsqueeze(-1), 0.0)
        tokens = temporal.reshape(batch, entities, steps, width).permute(0, 2, 1, 3)

        spatial = tokens.reshape(batch * steps, entities, width)
        spatial_valid = valid.reshape(batch * steps, entities)
        spatial_update, _ = self.spatial_attention(
            spatial,
            spatial,
            spatial,
            key_padding_mask=_safe_key_padding_mask(spatial_valid),
            need_weights=False,
        )
        spatial = self.spatial_norm(spatial + self.dropout(spatial_update))
        spatial = self.feed_forward_norm(
            spatial + self.dropout(self.feed_forward(spatial))
        )
        spatial = spatial.masked_fill(~spatial_valid.unsqueeze(-1), 0.0)
        return spatial.reshape(batch, steps, entities, width)


def _safe_key_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    """Keep attention defined for batches containing fully padded sequences."""
    padding = ~valid
    empty_rows = padding.all(dim=1)
    if empty_rows.any():
        padding = padding.clone()
        padding[empty_rows, 0] = False
    return padding
