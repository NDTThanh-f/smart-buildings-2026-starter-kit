"""Student policies with continuous, discrete, and auxiliary physics heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.features.graph_parser import (
    AHU_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
)
from src.models.attention_blocks import SpatioTemporalAttentionBlock


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.layers(self.norm(values))


class StudentPolicyNet(nn.Module):
    """Encode H-step building history and predict actions in entity order.

    ``cont_pred`` concatenates two actions per zone, three per AHU, then three
    plant actions (two water setpoints and the optional pump-pressure setpoint).
    ``disc_logits`` contains one logit per AHU and one pump logit.
    ``mlp_ctx`` and ``gru_ctx`` add masked cross-entity context at each timestep;
    ``gru_ctx`` also uses ``num_layers`` stacked recurrent cells.
    ``attention_pe`` adds a learned temporal position embedding to the attention
    tokens before applying the spatio-temporal blocks. ``attention_pe_ctx`` also
    adds masked cross-entity context before attention.
    """

    def __init__(
        self,
        arch_type: str = "attention",
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_history: int = 16,
    ) -> None:
        super().__init__()
        architecture = arch_type.casefold().replace("-", "_")
        aliases = {
            "spatio_temporal_attention": "attention",
            "temporal_gru": "gru",
            "residual_mlp": "mlp",
        }
        architecture = aliases.get(architecture, architecture)
        if architecture not in {
            "attention",
            "attention_pe",
            "attention_pe_ctx",
            "gru",
            "mlp",
            "gru_ctx",
            "mlp_ctx",
        }:
            raise ValueError(f"Unsupported architecture: {arch_type}.")
        if hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("hidden_dim and num_layers must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if architecture in {"attention_pe", "attention_pe_ctx"} and max_history <= 0:
            raise ValueError(
                f"max_history must be positive for {architecture}."
            )

        self.arch_type = architecture
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.max_history = max_history

        self.zone_encoder = nn.Linear(len(ZONE_FEATURE_NAMES), hidden_dim)
        self.ahu_encoder = nn.Linear(len(AHU_FEATURE_NAMES), hidden_dim)
        self.plant_encoder = nn.Linear(len(PLANT_FEATURE_NAMES), hidden_dim)
        self.entity_type_embedding = nn.Parameter(torch.empty(3, hidden_dim))
        nn.init.normal_(self.entity_type_embedding, std=0.02)

        if architecture in {"gru_ctx", "mlp_ctx", "attention_pe_ctx"}:
            self.context_projection = nn.Linear(hidden_dim * 5, hidden_dim)
        if architecture in {"attention_pe", "attention_pe_ctx"}:
            self.temporal_pos_embedding = nn.Parameter(
                torch.zeros(1, max_history, 1, hidden_dim)
            )
        if architecture in {"attention", "attention_pe", "attention_pe_ctx"}:
            self.blocks = nn.ModuleList(
                [
                    SpatioTemporalAttentionBlock(hidden_dim, num_heads, dropout)
                    for _ in range(num_layers)
                ]
            )
        elif architecture == "gru":
            self.temporal_cell = nn.GRUCell(hidden_dim, hidden_dim)
        elif architecture == "gru_ctx":
            self.gru_cells = nn.ModuleList(
                nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)
            )
            self.gru_inter_layer_dropout = nn.Dropout(dropout)
        else:
            self.mlp_blocks = nn.Sequential(
                *(ResidualMLPBlock(hidden_dim * 2, dropout) for _ in range(num_layers))
            )
            self.mlp_projection = nn.Linear(hidden_dim * 2, hidden_dim)

        self.zone_action_head = nn.Linear(hidden_dim, 2)
        self.ahu_action_head = nn.Linear(hidden_dim, 3)
        self.plant_action_head = nn.Linear(hidden_dim, 3)
        self.ahu_discrete_head = nn.Linear(hidden_dim, 1)
        self.pump_discrete_head = nn.Linear(hidden_dim, 1)
        self.physics_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x_zone: torch.Tensor,
        x_ahu: torch.Tensor,
        x_plant: torch.Tensor,
        mask: torch.Tensor,
        ahu_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Supply a [B,N_ahu] mask for padded batches. Otherwise all AHUs are real."""
        x_zone, x_ahu, x_plant, mask = _validate_inputs(x_zone, x_ahu, x_plant, mask)
        batch, _, zones, _ = x_zone.shape
        ahus = x_ahu.shape[2]
        time_valid = mask.any(dim=-1)
        zone_valid = mask
        if ahu_mask is None:
            ahu_valid = time_valid.unsqueeze(-1).expand(-1, -1, ahus)
        else:
            if ahu_mask.shape != (batch, ahus) or ahu_mask.dtype != torch.bool:
                raise ValueError("ahu_mask must be boolean with shape [B,N_ahu].")
            ahu_valid = time_valid.unsqueeze(-1) & ahu_mask.unsqueeze(1)
        plant_valid = time_valid.unsqueeze(-1)

        zone_tokens = self.zone_encoder(x_zone) + self.entity_type_embedding[0]
        ahu_tokens = self.ahu_encoder(x_ahu) + self.entity_type_embedding[1]
        plant_tokens = self.plant_encoder(x_plant) + self.entity_type_embedding[2]
        tokens = torch.cat((zone_tokens, ahu_tokens, plant_tokens), dim=2)
        valid = torch.cat((zone_valid, ahu_valid, plant_valid), dim=2)

        if self.arch_type in {"attention_pe", "attention_pe_ctx"}:
            history_steps = tokens.shape[1]
            if history_steps > self.max_history:
                raise ValueError(
                    f"Input history ({history_steps}) exceeds configured "
                    f"max_history ({self.max_history})."
                )
            tokens = tokens + self.temporal_pos_embedding[:, -history_steps:]

        if self.arch_type in {"gru_ctx", "mlp_ctx", "attention_pe_ctx"}:
            tokens = self._add_cross_entity_context(tokens, valid, zones, ahus)

        if self.arch_type in {"attention", "attention_pe", "attention_pe_ctx"}:
            for block in self.blocks:
                tokens = block(tokens, valid)
            final_tokens = tokens[:, -1]
        elif self.arch_type == "gru":
            final_tokens = self._run_gru(tokens, valid)
        elif self.arch_type == "gru_ctx":
            final_tokens = self._run_stacked_gru(tokens, valid)
        else:
            final_tokens = self._run_mlp(tokens, valid)

        zone_embedding = final_tokens[:, :zones]
        ahu_embedding = final_tokens[:, zones : zones + ahus]
        plant_embedding = final_tokens[:, zones + ahus :].squeeze(1)
        zone_actions = self.zone_action_head(zone_embedding).reshape(batch, -1)
        ahu_actions = self.ahu_action_head(ahu_embedding).reshape(batch, -1)
        plant_actions = self.plant_action_head(plant_embedding)
        cont_pred = torch.cat(
            (
                torch.tanh(zone_actions),
                torch.tanh(ahu_actions),
                torch.tanh(plant_actions),
            ),
            dim=-1,
        )
        disc_logits = torch.cat(
            (
                self.ahu_discrete_head(ahu_embedding).squeeze(-1),
                self.pump_discrete_head(plant_embedding),
            ),
            dim=-1,
        )
        if self.training:
            next_zone_temp_pred = self.physics_head(zone_embedding).squeeze(-1)
            return cont_pred, disc_logits, next_zone_temp_pred
        return cont_pred, disc_logits

    def _run_gru(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, steps, entities, width = tokens.shape
        hidden = tokens.new_zeros((batch, entities, width))
        for step in range(steps):
            candidate = self.temporal_cell(
                tokens[:, step].reshape(batch * entities, width),
                hidden.reshape(batch * entities, width),
            ).reshape(batch, entities, width)
            hidden = torch.where(valid[:, step].unsqueeze(-1), candidate, hidden)
        return hidden

    def _run_stacked_gru(
        self, tokens: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        batch, steps, entities, width = tokens.shape
        hidden = [
            tokens.new_zeros((batch, entities, width)) for _ in self.gru_cells
        ]
        for step in range(steps):
            step_valid = valid[:, step].unsqueeze(-1)
            layer_input = tokens[:, step]
            for layer_index, cell in enumerate(self.gru_cells):
                previous = hidden[layer_index]
                candidate = cell(
                    layer_input.reshape(batch * entities, width),
                    previous.reshape(batch * entities, width),
                ).reshape(batch, entities, width)
                current = torch.where(step_valid, candidate, previous)
                hidden[layer_index] = current
                layer_input = current
                if layer_index < len(self.gru_cells) - 1:
                    layer_input = self.gru_inter_layer_dropout(layer_input)
        return hidden[-1]

    def _add_cross_entity_context(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        zones: int,
        ahus: int,
    ) -> torch.Tensor:
        zone_mean, zone_max = _masked_mean_max(
            tokens[:, :, :zones], valid[:, :, :zones]
        )
        ahu_mean, ahu_max = _masked_mean_max(
            tokens[:, :, zones : zones + ahus],
            valid[:, :, zones : zones + ahus],
        )
        plant_index = zones + ahus
        plant = tokens[:, :, plant_index]
        plant = plant.masked_fill(~valid[:, :, plant_index].unsqueeze(-1), 0.0)
        context = self.context_projection(
            torch.cat((zone_mean, zone_max, ahu_mean, ahu_max, plant), dim=-1)
        )
        context = context.masked_fill(~valid.any(dim=2).unsqueeze(-1), 0.0)
        return (tokens + context.unsqueeze(2)).masked_fill(
            ~valid.unsqueeze(-1), 0.0
        )

    def _run_mlp(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        last = tokens[:, -1]
        weights = valid.to(tokens.dtype)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(
            dim=1
        ).clamp_min(1.0).unsqueeze(-1)
        combined = torch.cat((last, pooled), dim=-1)
        return self.mlp_projection(self.mlp_blocks(combined))


def _masked_mean_max(
    values: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.shape[2] == 0:
        empty = values.new_zeros((*values.shape[:2], values.shape[-1]))
        return empty, empty

    pool_values = values.float()
    pool_valid = valid.unsqueeze(-1)
    weights = pool_valid.to(pool_values.dtype)
    count = weights.sum(dim=2).clamp_min(1.0)
    mean = (pool_values * weights).sum(dim=2) / count
    maximum = pool_values.masked_fill(
        ~pool_valid, torch.finfo(pool_values.dtype).min
    ).amax(dim=2)
    maximum = maximum.masked_fill(~valid.any(dim=2).unsqueeze(-1), 0.0)
    return mean.to(values.dtype), maximum.to(values.dtype)


def build_model(config: dict[str, Any]) -> StudentPolicyNet:
    """Build a network from the serializable model section of a run config."""
    model_config = config.get("model", config)
    if not isinstance(model_config, dict):
        raise TypeError("Model configuration must be a mapping.")
    data_config = config.get("data", {})
    if not isinstance(data_config, dict):
        raise TypeError("data config section must be a mapping.")
    return StudentPolicyNet(
        arch_type=str(model_config.get("arch_type", "attention")),
        hidden_dim=int(model_config.get("hidden_dim", 256)),
        num_layers=int(model_config.get("num_layers", 3)),
        num_heads=int(model_config.get("num_heads", 4)),
        dropout=float(model_config.get("dropout", 0.1)),
        max_history=int(
            model_config.get("max_history", data_config.get("history_size", 16))
        ),
    )


def _validate_inputs(
    x_zone: torch.Tensor,
    x_ahu: torch.Tensor,
    x_plant: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_zone.ndim == 3:
        x_zone = x_zone.unsqueeze(0)
    if x_ahu.ndim == 3:
        x_ahu = x_ahu.unsqueeze(0)
    if x_plant.ndim == 3:
        x_plant = x_plant.unsqueeze(0)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    expected = (
        (x_zone, 4, len(ZONE_FEATURE_NAMES), "x_zone"),
        (x_ahu, 4, len(AHU_FEATURE_NAMES), "x_ahu"),
        (x_plant, 4, len(PLANT_FEATURE_NAMES), "x_plant"),
    )
    for values, ndim, features, name in expected:
        if values.ndim != ndim or values.shape[-1] != features:
            raise ValueError(f"{name} must have shape [B,H,N,{features}].")
        if not torch.is_floating_point(values):
            raise TypeError(f"{name} must have a floating-point dtype.")
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values.")
    if x_zone.shape[:2] != x_ahu.shape[:2] or x_zone.shape[:2] != x_plant.shape[:2]:
        raise ValueError("All feature tensors must share batch and history dimensions.")
    if x_plant.shape[2] != 1:
        raise ValueError("x_plant must have exactly one plant entity.")
    if mask.shape != x_zone.shape[:3] or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with shape [B,H,N_zone].")
    if x_zone.shape[0] != mask.shape[0]:
        raise ValueError("Feature tensors and mask must share a batch dimension.")
    return x_zone, x_ahu, x_plant, mask
