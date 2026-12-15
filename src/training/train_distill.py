#!/usr/bin/env python3
"""Train StudentPolicyNet from sharded multi-teacher rollout archives."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import re
import tempfile
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.features.graph_parser import (
    AHU_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
    BuildingGraphParser,
)
from src.models.policy_net import StudentPolicyNet, build_model
from src.training.collect_multiteacher_data import (
    BC_ARCHIVE_SCHEMA_VERSION,
    DAGGER_ARCHIVE_SCHEMA_VERSION,
)
from src.utils.manifest import RunTimer, save_manifest

FEATURE_SCHEMA_VERSION = "student_graph_v1"
TEMPERATURE_CENTER_K = 293.0
TEMPERATURE_SCALE_K = 10.0


@dataclass
class EpisodeFeatures:
    scenario_id: str
    building_id: str
    x_zone: np.ndarray
    x_ahu: np.ndarray
    x_plant: np.ndarray
    zone_actions: np.ndarray
    ahu_actions: np.ndarray
    plant_actions: np.ndarray
    plant_action_mask: np.ndarray
    discrete_actions: np.ndarray
    discrete_action_mask: np.ndarray

    @property
    def steps(self) -> int:
        return int(self.x_zone.shape[0])


@dataclass(frozen=True)
class _NormalizedEpisode:
    """Episode with pre-normalized inputs and physics targets for collation."""

    x_zone: np.ndarray
    x_ahu: np.ndarray
    x_plant: np.ndarray
    next_zone_temp: np.ndarray
    zone_actions: np.ndarray
    ahu_actions: np.ndarray
    plant_actions: np.ndarray
    plant_action_mask: np.ndarray
    discrete_actions: np.ndarray
    discrete_action_mask: np.ndarray
    steps: int


EpisodeSample = EpisodeFeatures | _NormalizedEpisode


class StepDataset(Dataset[tuple[EpisodeSample, int]]):
    def __init__(self, episodes: list[EpisodeSample]) -> None:
        self.episodes = episodes
        self.indices = [
            (episode_index, step)
            for episode_index, episode in enumerate(episodes)
            for step in range(episode.steps)
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[EpisodeSample, int]:
        episode_index, step = self.indices[index]
        return self.episodes[episode_index], step


def load_rollout_archives(dataset_path: Path) -> list[EpisodeFeatures]:
    """Load a complete raw shard set or one merged rollout archive."""
    paths = _archive_paths(dataset_path)
    if not paths:
        raise FileNotFoundError(f"No rollout .npz archives found under {dataset_path}.")
    episodes: list[EpisodeFeatures] = []
    scenario_ids: set[str] = set()
    run_id: str | None = None
    owner: str | None = None
    total_shards: int | None = None
    shard_indices: set[int] = set()
    session_ids: set[str] = set()
    merged_archive: bool | None = None
    archive_schema: int | None = None
    for archive_path in paths:
        with np.load(archive_path, allow_pickle=False) as archive:
            schema_version = int(archive["schema_version"].item())
            if schema_version not in (
                BC_ARCHIVE_SCHEMA_VERSION,
                DAGGER_ARCHIVE_SCHEMA_VERSION,
            ):
                raise ValueError(f"Unsupported rollout schema in {archive_path}.")
            shard_run_id = str(archive["run_id"].item())
            if schema_version == BC_ARCHIVE_SCHEMA_VERSION and (
                archive_path.name.startswith("dagger_") or "_dagger_" in shard_run_id
            ):
                raise ValueError(
                    f"Legacy DAgger archive has no executed actions: {archive_path}. "
                    "Collect the DAgger rollout again."
                )
            if archive_schema is not None and archive_schema != schema_version:
                raise ValueError(f"Rollout shard schema mismatch in {archive_path}.")
            archive_schema = schema_version
            has_executed_actions = schema_version == DAGGER_ARCHIVE_SCHEMA_VERSION
            shard_owner = str(archive["owner"].item())
            shard_index = int(archive["shard_index"].item())
            shard_total = int(archive["total_shards"].item())
            is_merged_archive = shard_index == -1
            session_id = (
                str(archive["session_id"].item())
                if "session_id" in archive.files
                else ""
            )
            if is_merged_archive and len(paths) != 1:
                raise ValueError("A merged rollout archive must be loaded alone.")
            if merged_archive is None:
                merged_archive = is_merged_archive
            elif merged_archive != is_merged_archive:
                raise ValueError(
                    "Do not mix merged rollout archives with raw rollout shards."
                )
            if not shard_run_id or not shard_owner or (
                not is_merged_archive and not session_id
            ):
                raise ValueError(f"Incomplete shard identity in {archive_path}.")
            if shard_total <= 0 or (
                not is_merged_archive and not 0 <= shard_index < shard_total
            ):
                raise ValueError(f"Invalid shard index metadata in {archive_path}.")
            if run_id is None:
                run_id, owner, total_shards = shard_run_id, shard_owner, shard_total
            elif (shard_run_id, shard_owner, shard_total) != (
                run_id,
                owner,
                total_shards,
            ):
                raise ValueError(
                    f"Rollout shard identity mismatch in {archive_path}; "
                    "do not mix runs, owners, or shard counts."
                )
            if not is_merged_archive:
                if shard_index in shard_indices:
                    raise ValueError(f"Duplicate shard index {shard_index}.")
                if session_id in session_ids:
                    raise ValueError(f"Duplicate shard session_id {session_id!r}.")
                shard_indices.add(shard_index)
                session_ids.add(session_id)
            records = json.loads(str(archive["episodes_json"].item()))
            if not isinstance(records, list) or not records:
                raise ValueError(f"Archive has no episode records: {archive_path}.")
            for episode_index, record in enumerate(records):
                if not isinstance(record, dict):
                    raise TypeError(f"Invalid episode metadata in {archive_path}.")
                scenario_id = str(record.get("scenario_id", ""))
                if not scenario_id or scenario_id in scenario_ids:
                    raise ValueError(
                        f"Missing or duplicate scenario_id {scenario_id!r} in "
                        f"{archive_path}."
                    )
                scenario_ids.add(scenario_id)
                prefix = f"episode_{episode_index:03d}_"
                required = (
                    "observations",
                    "continuous_actions",
                    "discrete_actions",
                )
                if has_executed_actions:
                    required += (
                        "executed_continuous_actions",
                        "executed_discrete_actions",
                    )
                missing = [key for key in required if prefix + key not in archive]
                if missing:
                    raise ValueError(
                        f"Archive {archive_path} is missing arrays for episode "
                        f"{episode_index}: {missing}."
                    )
                metadata = record.get("parser_metadata")
                if not isinstance(metadata, dict):
                    raise TypeError(f"Episode {scenario_id} has no parser metadata.")
                episode = _encode_episode(
                    scenario_id=scenario_id,
                    building_id=str(record.get("building_id", "")),
                    metadata=metadata,
                    observations=np.asarray(archive[prefix + "observations"]),
                    continuous_actions=np.asarray(
                        archive[prefix + "continuous_actions"]
                    ),
                    discrete_actions=np.asarray(archive[prefix + "discrete_actions"]),
                    executed_continuous_actions=(
                        archive[prefix + "executed_continuous_actions"]
                        if has_executed_actions
                        else None
                    ),
                    executed_discrete_actions=(
                        archive[prefix + "executed_discrete_actions"]
                        if has_executed_actions
                        else None
                    ),
                )
                if int(record.get("steps", episode.steps)) != episode.steps:
                    raise ValueError(
                        f"Episode {scenario_id} step metadata does not match its arrays."
                    )
                episodes.append(episode)
    if total_shards is None:
        raise ValueError("Rollout archive set has no shard metadata.")
    if not merged_archive and shard_indices != set(range(total_shards)):
        missing = (
            sorted(set(range(total_shards)) - shard_indices)
            if total_shards > 0
            else []
        )
        raise ValueError(
            f"Incomplete rollout shard set; missing shard indices {missing}."
        )
    return episodes


def _encode_episode(
    scenario_id: str,
    building_id: str,
    metadata: dict[str, Any],
    observations: np.ndarray,
    continuous_actions: np.ndarray,
    discrete_actions: np.ndarray,
    *,
    executed_continuous_actions: np.ndarray | None = None,
    executed_discrete_actions: np.ndarray | None = None,
) -> EpisodeFeatures:
    if not building_id:
        raise ValueError(f"Episode {scenario_id} has no building_id.")
    observations = _finite_array(observations, "observations", ndim=2)
    continuous_actions = _finite_array(continuous_actions, "continuous_actions", ndim=2)
    discrete_actions = _finite_array(discrete_actions, "discrete_actions", ndim=2)
    steps = observations.shape[0]
    if (
        steps == 0
        or continuous_actions.shape[0] != steps
        or discrete_actions.shape[0] != steps
    ):
        raise ValueError(f"Episode {scenario_id} has inconsistent step counts.")

    parser = BuildingGraphParser()
    graph = parser.parse_metadata(metadata)
    if observations.shape[1] != len(graph.observation_field_names):
        raise ValueError(f"Episode {scenario_id} observation width is invalid.")
    if continuous_actions.shape[1] != graph.n_continuous_action:
        raise ValueError(f"Episode {scenario_id} continuous action width is invalid.")
    if discrete_actions.shape[1] != graph.n_discrete_action:
        raise ValueError(f"Episode {scenario_id} discrete action width is invalid.")
    if np.any(np.abs(continuous_actions) > 1.0 + 1e-6):
        raise ValueError(
            f"Episode {scenario_id} has continuous actions outside [-1, 1]."
        )
    if not np.all(np.isin(discrete_actions, (0.0, 1.0))):
        raise ValueError(
            f"Episode {scenario_id} has discrete actions outside {{0, 1}}."
        )

    history_actions = continuous_actions
    if executed_continuous_actions is not None:
        history_actions = _finite_array(
            executed_continuous_actions, "executed_continuous_actions", ndim=2
        )
        if history_actions.shape != continuous_actions.shape or np.any(
            np.abs(history_actions) > 1.0 + 1e-6
        ):
            raise ValueError(
                f"Episode {scenario_id} has invalid executed continuous actions."
            )
    if executed_discrete_actions is not None and (
        executed_discrete_actions.shape != discrete_actions.shape
        or not np.all(np.isin(executed_discrete_actions, (0, 1)))
    ):
        raise ValueError(
            f"Episode {scenario_id} has invalid executed discrete actions."
        )

    zone_features: list[np.ndarray] = []
    ahu_features: list[np.ndarray] = []
    plant_features: list[np.ndarray] = []
    zone_actions = np.zeros((steps, len(graph.zone_ids), 2), dtype=np.float32)
    ahu_actions = np.zeros((steps, len(graph.ahu_ids), 3), dtype=np.float32)
    plant_actions = np.zeros((steps, 3), dtype=np.float32)
    plant_action_mask = np.zeros((steps, 3), dtype=np.bool_)
    ahu_count = len(graph.ahu_ids)
    if graph.n_discrete_action not in (ahu_count, ahu_count + 1):
        raise ValueError(
            f"Episode {scenario_id} must have one discrete action per AHU "
            "and at most one pump action."
        )
    # Reserve the final column even when the building has no pump command.
    discrete_targets = np.zeros((steps, ahu_count + 1), dtype=np.float32)
    discrete_action_mask = np.zeros_like(discrete_targets, dtype=np.bool_)
    discrete_targets[:, : graph.n_discrete_action] = discrete_actions
    discrete_action_mask[:, : graph.n_discrete_action] = True

    if len(graph.pressure_indices) not in (ahu_count, ahu_count + 1):
        raise ValueError(
            f"Episode {scenario_id} must have one pressure action per AHU "
            "and at most one plant pressure action."
        )
    if len(graph.water_indices) > 2:
        raise ValueError(
            f"Episode {scenario_id} has more than two water actions; "
            "the student output contract supports at most two."
        )
    for step in range(steps):
        previous = (
            None if step == 0 else {"continuous_action": history_actions[step - 1]}
        )
        tensors = parser.encode_step(observations[step], previous)
        zone_features.append(tensors.x_zone)
        ahu_features.append(tensors.x_ahu)
        plant_features.append(tensors.x_plant)

        zone_actions[step] = continuous_actions[step, graph.zone_action_indices]
        ahu_actions[step, :, 0] = continuous_actions[step, graph.temp_indices]
        ahu_actions[step, :, 1] = continuous_actions[
            step, graph.pressure_indices[:ahu_count]
        ]
        ahu_actions[step, :, 2] = continuous_actions[step, graph.recirculation_indices]
        water_count = len(graph.water_indices)
        plant_actions[step, :water_count] = continuous_actions[
            step, graph.water_indices
        ]
        plant_action_mask[step, :water_count] = True
        if len(graph.pressure_indices) > ahu_count:
            plant_actions[step, 2] = continuous_actions[
                step, graph.pressure_indices[-1]
            ]
            plant_action_mask[step, 2] = True

    return EpisodeFeatures(
        scenario_id=scenario_id,
        building_id=building_id,
        x_zone=np.stack(zone_features),
        x_ahu=np.stack(ahu_features),
        x_plant=np.stack(plant_features),
        zone_actions=zone_actions,
        ahu_actions=ahu_actions,
        plant_actions=plant_actions,
        plant_action_mask=plant_action_mask,
        discrete_actions=discrete_targets,
        discrete_action_mask=discrete_action_mask,
    )


def compute_normalization(
    episodes: list[EpisodeFeatures],
) -> dict[str, dict[str, list[float]]]:
    """Compute per-feature population statistics over real training entities."""
    result: dict[str, list[float]] = {}
    for name in ("zone", "ahu", "plant"):
        arrays = [getattr(episode, f"x_{name}") for episode in episodes]
        flattened = np.concatenate(
            [array.reshape(-1, array.shape[-1]) for array in arrays]
        )
        mean = flattened.mean(axis=0)
        std = flattened.std(axis=0)
        std[std < 1e-6] = 1.0
        result[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return result


def _validate_checkpoint_normalization(
    checkpoint: dict[str, Any],
    expected_history_size: int,
) -> dict[str, dict[str, list[float]]]:
    feature_spec = checkpoint.get("feature_spec")
    if not isinstance(feature_spec, dict):
        raise TypeError("Initial checkpoint 'feature_spec' must be a mapping.")
    expected_spec = {
        "history_size": expected_history_size,
        "zone_features": list(ZONE_FEATURE_NAMES),
        "ahu_features": list(AHU_FEATURE_NAMES),
        "plant_features": list(PLANT_FEATURE_NAMES),
        "continuous_layout": "zone_2_then_ahu_3_then_plant_3",
        "discrete_layout": "ahu_then_pump",
        "temperature_target_center_k": TEMPERATURE_CENTER_K,
        "temperature_target_scale_k": TEMPERATURE_SCALE_K,
    }
    for key, expected_value in expected_spec.items():
        if feature_spec.get(key) != expected_value:
            raise ValueError(
                f"Initial checkpoint feature_spec mismatch for {key!r}: "
                f"got {feature_spec.get(key)!r}, expected {expected_value!r}."
            )

    raw_stats = checkpoint.get("norm_stats")
    if not isinstance(raw_stats, dict):
        raise TypeError("Initial checkpoint 'norm_stats' must be a mapping.")
    expected_dimensions = {
        "zone": len(ZONE_FEATURE_NAMES),
        "ahu": len(AHU_FEATURE_NAMES),
        "plant": len(PLANT_FEATURE_NAMES),
    }
    validated: dict[str, dict[str, list[float]]] = {}
    for group, dimension in expected_dimensions.items():
        group_stats = raw_stats.get(group)
        if not isinstance(group_stats, dict):
            raise TypeError(
                f"Initial checkpoint norm_stats group {group!r} must be a mapping."
            )
        try:
            mean = np.asarray(group_stats.get("mean"), dtype=np.float32)
            std = np.asarray(group_stats.get("std"), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Initial checkpoint norm_stats[{group!r}] must contain "
                "numeric mean and std arrays."
            ) from exc
        if mean.shape != (dimension,) or std.shape != (dimension,):
            raise ValueError(
                f"Initial checkpoint norm_stats[{group!r}] shape mismatch: "
                f"mean={mean.shape}, std={std.shape}, expected=({dimension},)."
            )
        if (
            not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(std))
            or np.any(std <= 0.0)
        ):
            raise ValueError(
                f"Initial checkpoint norm_stats[{group!r}] has non-finite "
                "values or a non-positive std."
            )
        validated[group] = {"mean": mean.tolist(), "std": std.tolist()}
    return validated


def _pre_normalize_episodes(
    episodes: list[EpisodeFeatures],
    norm_stats: dict[str, dict[str, list[float]]],
) -> list[_NormalizedEpisode]:
    """Normalize feature arrays once instead of repeating it in each collate."""
    mean = {
        key: np.asarray(value["mean"], dtype=np.float32)
        for key, value in norm_stats.items()
    }
    std = {
        key: np.asarray(value["std"], dtype=np.float32)
        for key, value in norm_stats.items()
    }
    normalized = []
    for episode in episodes:
        next_zone_temp = np.asarray(
            (episode.x_zone[:, :, 0] - TEMPERATURE_CENTER_K)
            / TEMPERATURE_SCALE_K,
            dtype=np.float32,
        )
        normalized.append(
            _NormalizedEpisode(
                x_zone=_normalize(episode.x_zone, mean["zone"], std["zone"]),
                x_ahu=_normalize(episode.x_ahu, mean["ahu"], std["ahu"]),
                x_plant=_normalize(episode.x_plant, mean["plant"], std["plant"]),
                next_zone_temp=next_zone_temp,
                zone_actions=episode.zone_actions,
                ahu_actions=episode.ahu_actions,
                plant_actions=episode.plant_actions,
                plant_action_mask=episode.plant_action_mask,
                discrete_actions=episode.discrete_actions,
                discrete_action_mask=episode.discrete_action_mask,
                steps=episode.steps,
            )
        )
    return normalized


class _BatchCollator:
    """Picklable collator for pre-normalized episodes."""

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size

    def __call__(
        self, samples: list[tuple[EpisodeSample, int]]
    ) -> dict[str, torch.Tensor]:
        return _assemble_batch(samples, self.window_size)


def collate_batch(
    samples: list[tuple[EpisodeSample, int]],
    window_size: int,
    norm_stats: dict[str, dict[str, list[float]]],
) -> dict[str, torch.Tensor]:
    return _assemble_batch(samples, window_size, norm_stats=norm_stats)


def _assemble_batch(
    samples: list[tuple[EpisodeSample, int]],
    window_size: int,
    norm_stats: dict[str, dict[str, list[float]]] | None = None,
) -> dict[str, torch.Tensor]:
    batch_size = len(samples)
    max_zones = max(episode.x_zone.shape[1] for episode, _ in samples)
    max_ahus = max(episode.x_ahu.shape[1] for episode, _ in samples)
    x_zone = np.zeros(
        (batch_size, window_size, max_zones, len(ZONE_FEATURE_NAMES)), np.float32
    )
    x_ahu = np.zeros(
        (batch_size, window_size, max_ahus, len(AHU_FEATURE_NAMES)), np.float32
    )
    x_plant = np.zeros(
        (batch_size, window_size, 1, len(PLANT_FEATURE_NAMES)), np.float32
    )
    mask = np.zeros((batch_size, window_size, max_zones), dtype=np.bool_)
    ahu_mask = np.zeros((batch_size, max_ahus), dtype=np.bool_)
    target_zone = np.zeros((batch_size, max_zones, 2), dtype=np.float32)
    target_ahu = np.zeros((batch_size, max_ahus, 3), dtype=np.float32)
    target_plant = np.zeros((batch_size, 3), dtype=np.float32)
    target_plant_mask = np.zeros((batch_size, 3), dtype=np.bool_)
    target_discrete = np.zeros((batch_size, max_ahus + 1), dtype=np.float32)
    target_discrete_mask = np.zeros_like(target_discrete, dtype=np.bool_)
    next_zone_temp = np.zeros((batch_size, max_zones), dtype=np.float32)
    physics_mask = np.zeros((batch_size, max_zones), dtype=np.bool_)
    mean = (
        {
            key: np.asarray(value["mean"], dtype=np.float32)
            for key, value in norm_stats.items()
        }
        if norm_stats is not None
        else None
    )
    std = (
        {
            key: np.asarray(value["std"], dtype=np.float32)
            for key, value in norm_stats.items()
        }
        if norm_stats is not None
        else None
    )

    for batch_index, (episode, step) in enumerate(samples):
        zone_count = episode.x_zone.shape[1]
        ahu_count = episode.x_ahu.shape[1]
        first_step = max(0, step - window_size + 1)
        count = step - first_step + 1
        output_start = window_size - count
        zone_window = episode.x_zone[first_step : step + 1]
        ahu_window = episode.x_ahu[first_step : step + 1]
        plant_window = episode.x_plant[first_step : step + 1]

        if mean is not None and std is not None:
            zone_window = _normalize(zone_window, mean["zone"], std["zone"])
            ahu_window = _normalize(ahu_window, mean["ahu"], std["ahu"])
            plant_window = _normalize(plant_window, mean["plant"], std["plant"])
        x_zone[batch_index, output_start:, :zone_count] = zone_window
        x_ahu[batch_index, output_start:, :ahu_count] = ahu_window
        x_plant[batch_index, output_start:] = plant_window
        mask[batch_index, output_start:, :zone_count] = True
        ahu_mask[batch_index, :ahu_count] = True

        target_zone[batch_index, :zone_count] = episode.zone_actions[step]
        target_ahu[batch_index, :ahu_count] = episode.ahu_actions[step]
        target_plant[batch_index] = episode.plant_actions[step]
        target_plant_mask[batch_index] = episode.plant_action_mask[step]
        # Match the model layout: real AHUs, AHU padding, then the pump.
        labels = episode.discrete_actions[step]
        label_mask = episode.discrete_action_mask[step]
        target_discrete[batch_index, :ahu_count] = labels[:ahu_count]
        target_discrete_mask[batch_index, :ahu_count] = label_mask[:ahu_count]
        target_discrete[batch_index, -1] = labels[-1]
        target_discrete_mask[batch_index, -1] = label_mask[-1]

        if step + 1 < episode.steps:
            if isinstance(episode, _NormalizedEpisode):
                next_zone_temp[batch_index, :zone_count] = episode.next_zone_temp[
                    step + 1
                ]
            else:
                raw_next_temp = episode.x_zone[step + 1, :, 0]
                next_zone_temp[batch_index, :zone_count] = (
                    raw_next_temp - TEMPERATURE_CENTER_K
                ) / TEMPERATURE_SCALE_K
            physics_mask[batch_index, :zone_count] = True

    return {
        "x_zone": torch.from_numpy(x_zone),
        "x_ahu": torch.from_numpy(x_ahu),
        "x_plant": torch.from_numpy(x_plant),
        "mask": torch.from_numpy(mask),
        "ahu_mask": torch.from_numpy(ahu_mask),
        "target_zone": torch.from_numpy(target_zone),
        "target_ahu": torch.from_numpy(target_ahu),
        "target_plant": torch.from_numpy(target_plant),
        "target_plant_mask": torch.from_numpy(target_plant_mask),
        "target_discrete": torch.from_numpy(target_discrete),
        "target_discrete_mask": torch.from_numpy(target_discrete_mask),
        "next_zone_temp": torch.from_numpy(next_zone_temp),
        "physics_mask": torch.from_numpy(physics_mask),
    }


def compute_loss(
    outputs: tuple[torch.Tensor, ...],
    batch: dict[str, torch.Tensor],
    physics_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cont_pred, disc_logits = outputs[:2]
    zone_count = batch["target_zone"].shape[1]
    ahu_count = batch["target_ahu"].shape[1]
    zone_pred = cont_pred[:, : zone_count * 2].reshape(-1, zone_count, 2)
    ahu_start = zone_count * 2
    ahu_pred = cont_pred[:, ahu_start : ahu_start + ahu_count * 3].reshape(
        -1, ahu_count, 3
    )
    plant_pred = cont_pred[:, ahu_start + ahu_count * 3 :]

    zone_mask = batch["mask"][:, -1]
    ahu_mask = batch["ahu_mask"]
    zone_loss = _masked_smooth_l1(zone_pred, batch["target_zone"], zone_mask)
    ahu_loss = _masked_smooth_l1(ahu_pred, batch["target_ahu"], ahu_mask)
    plant_loss = _masked_smooth_l1(
        plant_pred,
        batch["target_plant"],
        batch["target_plant_mask"],
    )
    continuous_loss = (zone_loss + ahu_loss + plant_loss) / 3.0

    discrete_element_loss = nn.functional.binary_cross_entropy_with_logits(
        disc_logits, batch["target_discrete"], reduction="none"
    )
    discrete_mask = batch["target_discrete_mask"]
    discrete_loss = (discrete_element_loss * discrete_mask).sum() / (
        discrete_mask.sum().clamp_min(1)
    )
    if len(outputs) == 3:
        physics_element_loss = nn.functional.mse_loss(
            outputs[2], batch["next_zone_temp"], reduction="none"
        )
        physics_mask = batch["physics_mask"]
        physics_loss = (physics_element_loss * physics_mask).sum() / (
            physics_mask.sum().clamp_min(1)
        )
    else:
        physics_loss = continuous_loss.new_zeros(())
    total_loss = continuous_loss + discrete_loss + physics_weight * physics_loss
    return total_loss, {
        "continuous": continuous_loss,
        "discrete": discrete_loss,
        "physics": physics_loss,
    }


def run_overfit_gate(
    model: StudentPolicyNet,
    batch: dict[str, torch.Tensor],
    physics_weight: float,
    steps: int,
    minimum_improvement: float,
    device: torch.device,
) -> tuple[float, float]:
    if steps <= 0:
        raise ValueError("overfit_steps must be positive.")
    probe = _copy_model(model).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    probe_batch = _move_batch(batch, device)
    probe.eval()
    with torch.no_grad():
        initial_loss = float(
            compute_loss(
                probe(*_model_inputs(probe_batch)), probe_batch, physics_weight
            )[0]
        )
    probe.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = compute_loss(
            probe(*_model_inputs(probe_batch)), probe_batch, physics_weight
        )
        loss.backward()
        optimizer.step()
    probe.eval()
    with torch.no_grad():
        final_loss = float(
            compute_loss(
                probe(*_model_inputs(probe_batch)), probe_batch, physics_weight
            )[0]
        )
    if not math.isfinite(final_loss) or final_loss >= initial_loss * (
        1.0 - minimum_improvement
    ):
        raise RuntimeError(
            "Student failed the overfit-batch sanity gate: "
            f"initial={initial_loss:.6g}, final={final_loss:.6g}, "
            f"required improvement={minimum_improvement:.1%}."
        )
    return initial_loss, final_loss


def train(
    config: dict[str, Any],
    run_id: str,
    dataset_path: Path | Sequence[Path],
    output_dir: Path,
    device_name: str | None = None,
    resume_from: Path | None = None,
    overwrite: bool = False,
    init_checkpoint_path: Path | None = None,
    stage: str = "bc",
    round_index: int = 0,
) -> Path:
    timer = RunTimer()
    if not re.fullmatch(r"[a-z0-9_]+", run_id):
        raise ValueError("run_id must contain only lowercase letters, digits, and '_'.")
    if resume_from is not None and init_checkpoint_path is not None:
        raise ValueError(
            "Specify either resume_from or init_checkpoint_path, not both."
        )
    seed = int(config.get("seed", 0))
    _seed_everything(seed)
    data_config = config.get("data", {})
    train_config = config.get("training", {})
    model_config = config.get("model", {})
    if not all(
        isinstance(item, dict) for item in (data_config, train_config, model_config)
    ):
        raise TypeError("data, training, and model config sections must be mappings.")
    history_size = int(data_config.get("history_size", 16))
    batch_size = int(train_config.get("batch_size", 256))
    epochs = int(train_config.get("epochs", 20))
    physics_weight = float(train_config.get("physics_loss_weight", 0.1))
    val_fraction = float(train_config.get("validation_fraction", 0.1))
    if history_size <= 0 or batch_size <= 0 or epochs <= 0:
        raise ValueError("history_size, batch_size, and epochs must be positive.")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")
    manifest_dir = Path(config.get("manifest_dir", "artifacts/manifests"))
    if not overwrite and (manifest_dir / f"{run_id}.json").exists():
        raise FileExistsError(
            f"Run manifest already exists for {run_id}; choose a new run-id "
            "or pass --overwrite."
        )
    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    requested_use_amp = bool(train_config.get("use_amp", False))
    use_amp = requested_use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    if requested_use_amp and not use_amp:
        print(
            "[Distill] AMP requested but disabled because the selected device is not CUDA.",
            flush=True,
        )

    data_started = time.perf_counter()
    if isinstance(dataset_path, Path):
        episodes = load_rollout_archives(dataset_path)
    else:
        dataset_paths = list(dataset_path)
        if not dataset_paths:
            raise ValueError("dataset_path sequence must not be empty.")
        episodes = [
            episode
            for path in dataset_paths
            for episode in load_rollout_archives(path)
        ]
    data_load_seconds = time.perf_counter() - data_started
    print(
        f"[Distill] phase=data_load_encode seconds={data_load_seconds:.2f} "
        f"episodes={len(episodes)}",
        flush=True,
    )
    setup_started = time.perf_counter()
    scenario_ids = [episode.scenario_id for episode in episodes]
    building_ids = sorted({episode.building_id for episode in episodes})
    total_steps = sum(episode.steps for episode in episodes)
    train_episodes, validation_episodes = _split_episodes(
        episodes, seed=seed, validation_fraction=val_fraction
    )
    init_checkpoint: dict[str, Any] | None = None
    if init_checkpoint_path is not None:
        init_checkpoint = _load_checkpoint(init_checkpoint_path, device)
        norm_stats = _validate_checkpoint_normalization(
            init_checkpoint, expected_history_size=history_size
        )
    else:
        norm_stats = compute_normalization(train_episodes)
    train_normalized = _pre_normalize_episodes(train_episodes, norm_stats)
    validation_normalized = _pre_normalize_episodes(
        validation_episodes, norm_stats
    )
    del train_episodes, validation_episodes, episodes

    collate = _BatchCollator(history_size)
    default_workers = min(2, os.cpu_count() or 0) if device.type == "cuda" else 0
    configured_workers = train_config.get("num_workers")
    num_workers = (
        default_workers
        if configured_workers is None
        else int(configured_workers)
    )
    if num_workers < 0:
        raise ValueError("training.num_workers must be non-negative.")
    train_config["num_workers"] = num_workers
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": collate,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_dataset = StepDataset(train_normalized)
    validation_dataset = StepDataset(validation_normalized)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_model(config).to(device)
    model_config = _student_model_config(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 3e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history_path = output_dir / "history.csv"
    start_epoch = 0
    global_step = 0
    best_validation_loss = math.inf

    if resume_from is not None:
        checkpoint = _load_checkpoint(resume_from, device)
        if checkpoint.get("run_id") != run_id:
            raise ValueError(
                f"Checkpoint run_id {checkpoint.get('run_id')!r} does not match {run_id!r}."
            )
        if checkpoint.get("model_config") != model_config:
            raise ValueError("Resume checkpoint model_config does not match the run.")
        if checkpoint.get("norm_stats") != norm_stats:
            raise ValueError(
                "Resume dataset normalization changed; use the original dataset."
            )
        checkpoint_config = checkpoint.get("config", {})
        checkpoint_training_config = (
            checkpoint_config.get("training", {})
            if isinstance(checkpoint_config, dict)
            else {}
        )
        checkpoint_used_amp = bool(
            checkpoint_training_config.get("use_amp", False)
        )
        if checkpoint_used_amp != requested_use_amp:
            raise ValueError(
                "Resume checkpoint use_amp setting does not match the run config."
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None:
            scaler_state = checkpoint.get("amp_scaler_state_dict")
            if isinstance(scaler_state, dict):
                scaler.load_state_dict(scaler_state)
            else:
                warnings.warn(
                    "Resuming AMP training from a checkpoint without GradScaler "
                    "state; the scaler will start from its default scale.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])
        best_validation_loss = float(checkpoint.get("best_validation_loss", math.inf))
        _restore_rng_state(checkpoint["rng_state"])
    elif not overwrite and any(
        path.exists() for path in (best_path, last_path, history_path)
    ):
        raise FileExistsError(
            f"Training outputs already exist in {output_dir}; pass --resume-from "
            "or --overwrite."
        )
    if resume_from is None and init_checkpoint_path is not None:
        if init_checkpoint is None:
            raise RuntimeError("Initial checkpoint was not loaded for warm-start.")
        if init_checkpoint.get("model_config") != model_config:
            raise ValueError(
                "Initial checkpoint model_config does not match the run."
            )
        model.load_state_dict(init_checkpoint["model_state_dict"], strict=True)
    setup_seconds = time.perf_counter() - setup_started
    print(
        f"[Distill] phase=setup seconds={setup_seconds:.2f} "
        f"train_episodes={len(train_normalized)} "
        f"validation_episodes={len(validation_normalized)} "
        f"num_workers={num_workers} pin_memory={device.type == 'cuda'} "
        f"amp={use_amp}",
        flush=True,
    )

    gate_started = time.perf_counter()
    overfit_config = train_config.get("overfit_gate", {})
    if not isinstance(overfit_config, dict):
        raise TypeError("training.overfit_gate must be a mapping.")
    gate_batch_size = int(overfit_config.get("batch_size", 32))
    if gate_batch_size <= 0:
        raise ValueError("overfit_gate.batch_size must be positive.")
    gate_loader = DataLoader(
        train_dataset,
        batch_size=min(gate_batch_size, len(train_dataset)),
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    first_batch = next(iter(gate_loader))
    initial_loss, final_loss = run_overfit_gate(
        model=model,
        batch=first_batch,
        physics_weight=physics_weight,
        steps=int(overfit_config.get("steps", 100)),
        minimum_improvement=float(overfit_config.get("minimum_improvement", 0.8)),
        device=device,
    )
    gate_seconds = time.perf_counter() - gate_started
    print(
        f"[Distill] Overfit gate passed: {initial_loss:.6g} -> {final_loss:.6g}; "
        f"phase=overfit_gate seconds={gate_seconds:.2f}",
        flush=True,
    )

    history_fields = (
        "epoch",
        "train_loss",
        "train_continuous_loss",
        "train_discrete_loss",
        "train_physics_loss",
        "validation_loss",
        "validation_continuous_loss",
        "validation_discrete_loss",
        "learning_rate",
        "skipped_amp_updates",
    )
    history_mode = "a" if resume_from is not None and history_path.exists() else "w"
    if history_mode == "a":
        _upgrade_history_fields(history_path, history_fields)
    total_skipped_amp_updates = 0
    with history_path.open(history_mode, encoding="utf-8", newline="") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=history_fields)
        if history_mode == "w":
            writer.writeheader()
        for epoch in range(start_epoch, epochs):
            epoch_started = time.perf_counter()
            train_started = time.perf_counter()
            train_metrics, global_step, train_timing = _run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                physics_weight,
                global_step,
                training=True,
                gradient_clip=float(train_config.get("gradient_clip", 1.0)),
                scaler=scaler,
                use_amp=use_amp,
            )
            train_seconds = time.perf_counter() - train_started
            validation_started = time.perf_counter()
            validation_metrics, _, validation_timing = _run_epoch(
                model,
                validation_loader,
                optimizer=None,
                device=device,
                physics_weight=physics_weight,
                global_step=global_step,
                training=False,
                gradient_clip=0.0,
                use_amp=use_amp,
            )
            validation_seconds = time.perf_counter() - validation_started
            scheduler.step()
            validation_loss = validation_metrics["loss"]
            skipped_amp_updates = int(train_timing["skipped_amp_updates"])
            total_skipped_amp_updates += skipped_amp_updates
            checkpoint_payload = _checkpoint_payload(
                run_id=run_id,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                global_step=global_step,
                best_validation_loss=min(best_validation_loss, validation_loss),
                model_config=model_config,
                norm_stats=norm_stats,
                config=config,
                scaler=scaler,
            )
            _atomic_torch_save(checkpoint_payload, last_path)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                checkpoint_payload["best_validation_loss"] = best_validation_loss
                _atomic_torch_save(checkpoint_payload, best_path)

            row = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_continuous_loss": train_metrics["continuous"],
                "train_discrete_loss": train_metrics["discrete"],
                "train_physics_loss": train_metrics["physics"],
                "validation_loss": validation_metrics["loss"],
                "validation_continuous_loss": validation_metrics["continuous"],
                "validation_discrete_loss": validation_metrics["discrete"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "skipped_amp_updates": skipped_amp_updates,
            }
            writer.writerow(row)
            history_file.flush()
            epoch_seconds = time.perf_counter() - epoch_started
            print(
                f"[Distill] epoch={epoch + 1}/{epochs} "
                f"train={row['train_loss']:.5f} val={row['validation_loss']:.5f} "
                f"epoch_seconds={epoch_seconds:.2f} "
                f"train_seconds={train_seconds:.2f} "
                f"train_batch_fetch_seconds={train_timing['batch_fetch_seconds']:.2f} "
                f"train_batch_step_seconds={train_timing['batch_step_seconds']:.2f} "
                f"validation_seconds={validation_seconds:.2f} "
                f"validation_batch_fetch_seconds="
                f"{validation_timing['batch_fetch_seconds']:.2f} "
                f"validation_batch_step_seconds="
                f"{validation_timing['batch_step_seconds']:.2f} "
                f"skipped_amp_updates={skipped_amp_updates}",
                flush=True,
            )

    manifest_path = save_manifest(
        run_id=run_id,
        config={
            "owner": str(config.get("owner", "tv1")).lower(),
            "task": "train_dagger" if stage == "dagger" else "train_distill",
            "stage": stage,
            "round": round_index,
            "arch": model.arch_type,
            "arch_type": model.arch_type,
            "model_version": f"student_{model.arch_type}_v1",
            "teacher_version": "multi_teacher_oracle",
            "seed": seed,
            "split": "train",
            "quota_cycle": str(config.get("quota_cycle", "cycle_1_d1_d5")),
            "device": str(device),
            "status": "completed",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "init_checkpoint": (
                str(init_checkpoint_path) if init_checkpoint_path else None
            ),
            "resume_from": str(resume_from) if resume_from else None,
            "model_config": model_config,
        },
        stats={
            "split": "train",
            "building_ids": building_ids,
            "scenario_ids": scenario_ids,
            "total_episodes": len(scenario_ids),
            "total_steps": total_steps,
            "wall_time_minutes": timer.elapsed_minutes(),
            "metrics": {
                "best_validation_loss": best_validation_loss,
                "overfit_gate_initial_loss": initial_loss,
                "overfit_gate_final_loss": final_loss,
                "history_csv": str(history_path),
                "use_amp": use_amp,
                "skipped_amp_updates": total_skipped_amp_updates,
            },
        },
        out_dir=manifest_dir,
        overwrite=overwrite,
    )
    print(f"[Distill] Best checkpoint: {best_path}")
    print(f"[Distill] Manifest: {manifest_path}")
    return best_path


def _run_epoch(
    model: StudentPolicyNet,
    loader: DataLoader[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    physics_weight: float,
    global_step: int,
    training: bool,
    gradient_clip: float,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> tuple[dict[str, float], int, dict[str, float]]:
    model.train(training)
    totals = {"loss": 0.0, "continuous": 0.0, "discrete": 0.0, "physics": 0.0}
    batches = 0
    skipped_amp_updates = 0
    batch_fetch_seconds = 0.0
    batch_step_seconds = 0.0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        loader_iterator = iter(loader)
        while True:
            batch_fetch_started = time.perf_counter()
            try:
                raw_batch = next(loader_iterator)
            except StopIteration:
                break
            batch_fetch_elapsed = time.perf_counter() - batch_fetch_started
            batch_fetch_seconds += batch_fetch_elapsed
            if batches == 0:
                print(
                    f"[Distill] first batch fetched mode="
                    f"{'train' if training else 'validation'} "
                    f"rows={len(raw_batch['mask'])} "
                    f"fetch_seconds={batch_fetch_elapsed:.2f}",
                    flush=True,
                )
            batch_step_started = time.perf_counter()
            batch = _move_batch(raw_batch, device)
            if training:
                if optimizer is None:
                    raise ValueError("An optimizer is required in training mode.")
                optimizer.zero_grad(set_to_none=True)
            amp_context = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if use_amp and device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_context:
                outputs = model(*_model_inputs(batch))
                loss_outputs = tuple(output.float() for output in outputs)
                loss, components = compute_loss(
                    loss_outputs, batch, physics_weight
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite distillation loss.")
            if training:
                if optimizer is None:
                    raise ValueError("An optimizer is required in training mode.")
                if scaler is not None:
                    scale_before = scaler.get_scale()
                    scaler.scale(loss).backward()
                    if gradient_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < scale_before:
                        skipped_amp_updates += 1
                else:
                    loss.backward()
                    if gradient_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    optimizer.step()
                global_step += 1
            totals["loss"] += float(loss.detach())
            for name, value in components.items():
                totals[name] += float(value.detach())
            batches += 1
            batch_step_seconds += time.perf_counter() - batch_step_started
    if batches == 0:
        raise RuntimeError("Data loader yielded no batches.")
    return (
        {key: value / batches for key, value in totals.items()},
        global_step,
        {
            "batch_fetch_seconds": batch_fetch_seconds,
            "batch_step_seconds": batch_step_seconds,
            "skipped_amp_updates": float(skipped_amp_updates),
        },
    )


def _checkpoint_payload(
    run_id: str,
    model: StudentPolicyNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    model_config: dict[str, Any],
    norm_stats: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = {
        "run_id": run_id,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_loss": best_validation_loss,
        "arch_type": model.arch_type,
        "model_config": model_config,
        "feature_spec": {
            "history_size": int(config.get("data", {}).get("history_size", 16)),
            "zone_features": list(ZONE_FEATURE_NAMES),
            "ahu_features": list(AHU_FEATURE_NAMES),
            "plant_features": list(PLANT_FEATURE_NAMES),
            "continuous_layout": "zone_2_then_ahu_3_then_plant_3",
            "discrete_layout": "ahu_then_pump",
            "temperature_target_center_k": TEMPERATURE_CENTER_K,
            "temperature_target_scale_k": TEMPERATURE_SCALE_K,
        },
        "norm_stats": norm_stats,
        "config": config,
        "rng_state": _capture_rng_state(),
    }
    if scaler is not None:
        payload["amp_scaler_state_dict"] = scaler.state_dict()
    return payload


def _upgrade_history_fields(
    history_path: Path, required_fields: tuple[str, ...]
) -> None:
    with history_path.open("r", encoding="utf-8", newline="") as history_file:
        reader = csv.DictReader(history_file)
        existing_fields = reader.fieldnames or []
        if existing_fields == list(required_fields):
            return
        unexpected_fields = set(existing_fields).difference(required_fields)
        if unexpected_fields:
            raise ValueError(
                f"Cannot resume history with unsupported columns: "
                f"{sorted(unexpected_fields)}."
            )
        rows = list(reader)

    temporary_path = history_path.with_suffix(history_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as history_file:
            writer = csv.DictWriter(history_file, fieldnames=required_fields)
            writer.writeheader()
            writer.writerows(rows)
            history_file.flush()
            os.fsync(history_file.fileno())
        os.replace(temporary_path, history_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "name": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(tuple(state["python"]))
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["name"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid training checkpoint: {path}")
    return checkpoint


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _archive_paths(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.casefold() != ".npz":
            raise ValueError(f"Dataset file must be .npz: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    return sorted(path.rglob("*.npz"))


def _split_episodes(
    episodes: list[EpisodeFeatures], seed: int, validation_fraction: float
) -> tuple[list[EpisodeFeatures], list[EpisodeFeatures]]:
    grouped: dict[str, list[EpisodeFeatures]] = {}
    for episode in episodes:
        grouped.setdefault(episode.scenario_id, []).append(episode)
    scenarios = list(grouped)
    if len(scenarios) < 2:
        raise ValueError("At least two distinct scenarios are required for validation.")
    random.Random(seed).shuffle(scenarios)
    validation_count = min(
        len(scenarios) - 1,
        max(1, round(len(scenarios) * validation_fraction)),
    )
    validation_scenarios = set(scenarios[:validation_count])
    train_episodes = [
        episode
        for episode in episodes
        if episode.scenario_id not in validation_scenarios
    ]
    validation_episodes = [
        episode for episode in episodes if episode.scenario_id in validation_scenarios
    ]
    return train_episodes, validation_episodes


def _normalize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.asarray((values - mean) / std, dtype=np.float32)


def _finite_array(values: np.ndarray, name: str, ndim: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != ndim or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {ndim}-D array.")
    return array


def _masked_smooth_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    element_loss = nn.functional.smooth_l1_loss(prediction, target, reduction="none")
    expanded_mask = mask
    while expanded_mask.ndim < element_loss.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    expanded_mask = expanded_mask.expand_as(element_loss)
    return (element_loss * expanded_mask).sum() / expanded_mask.sum().clamp_min(1)


def _model_inputs(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    return (
        batch["x_zone"],
        batch["x_ahu"],
        batch["x_plant"],
        batch["mask"],
        batch["ahu_mask"],
    )


def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _student_model_config(model: StudentPolicyNet) -> dict[str, Any]:
    model_config = {
        "arch_type": model.arch_type,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "num_heads": model.num_heads,
        "dropout": model.dropout_rate,
    }
    if model.arch_type in {"attention_pe", "attention_pe_ctx"}:
        model_config["max_history"] = model.max_history
    return model_config


def _copy_model(model: StudentPolicyNet) -> StudentPolicyNet:
    copied = build_model(
        {
            "model": _student_model_config(model)
        }
    )
    copied.load_state_dict(model.state_dict(), strict=True)
    return copied


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_config.yaml")
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.config.is_file():
        raise FileNotFoundError(f"Training config not found: {args.config}")
    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise TypeError("Training config must contain a YAML mapping.")
    configured_run_id = config.get("run_id")
    if configured_run_id and configured_run_id != args.run_id:
        raise ValueError("--run-id does not match config.run_id.")
    output_dir = args.output_dir or Path("checkpoints") / args.run_id
    train(
        config=config,
        run_id=args.run_id,
        dataset_path=args.dataset_path,
        output_dir=output_dir,
        device_name=args.device,
        resume_from=args.resume_from,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
