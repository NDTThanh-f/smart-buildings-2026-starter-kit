"""Parse building metadata and flat observations into graph features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
import re
from typing import Any

import numpy as np


LOGGER = logging.getLogger(__name__)

ZONE_FEATURE_NAMES = (
    "air_temperature_k",
    "heating_setpoint_k",
    "cooling_setpoint_k",
    "airflow_setpoint",
    "damper_position",
    "reheat_position",
    "area_m2",
    "ua_prior",
    "previous_damper_action",
    "previous_reheat_action",
)
AHU_FEATURE_NAMES = (
    "supply_temperature_k",
    "supply_temperature_setpoint_k",
    "static_pressure",
    "static_pressure_setpoint",
    "airflow",
    "airflow_setpoint",
    "outside_temperature_k",
    "cooling_request_count",
    "recirculation",
    "supply_fan_run_command",
    "previous_temperature_action",
    "previous_pressure_action",
    "previous_recirculation_action",
)
PLANT_FEATURE_NAMES = (
    "water_temperature_k",
    "comfort_now",
    "comfort_soon",
    "occupancy",
    "hour_cos",
    "hour_sin",
    "day_cos",
    "day_sin",
    "previous_water_action",
    "previous_pressure_action",
    "is_first_step",
)

ZONE_ACTION_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)
ZONE_OBSERVATION_FIELDS = (
    "zone_air_temperature_sensor",
    "zone_air_heating_temperature_setpoint_sensor",
    "zone_air_cooling_temperature_setpoint_sensor",
    "supply_air_flowrate_setpoint",
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)
AHU_OBSERVATION_FIELDS = (
    "supply_air_temperature_sensor",
    "supply_air_temperature_setpoint",
    "supply_air_static_pressure_sensor",
    "supply_air_static_pressure_setpoint",
    "supply_air_flowrate_sensor",
    "supply_air_flowrate_setpoint",
    "outside_air_temperature_sensor",
    "cooling_request_count",
    "recirculation_percentage_command",
    "supply_fan_run_command",
)


@dataclass(frozen=True)
class GraphMeta:
    n_continuous_action: int
    n_discrete_action: int
    observation_field_names: tuple[str, ...]
    zone_ids: tuple[str, ...]
    ahu_ids: tuple[str, ...]
    zone_ahu_indices: np.ndarray
    zone_area: np.ndarray
    zone_ua: np.ndarray
    temp_indices: np.ndarray
    pressure_indices: np.ndarray
    recirculation_indices: np.ndarray
    water_indices: np.ndarray
    zone_action_indices: np.ndarray
    zone_observation_indices: np.ndarray
    ahu_observation_indices: np.ndarray
    plant_observation_indices: np.ndarray
    observation_normalization_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class StepTensors:
    """Encoded building features with an explicit unit contract.

    Temperature features (``air_temperature_k``, ``heating_setpoint_k``,
    ``cooling_setpoint_k``, ``supply_temperature_k``,
    ``supply_temperature_setpoint_k``, ``outside_temperature_k``, and
    ``water_temperature_k``) are always denormalized to Kelvin in
    ``[150.0, 450.0]``. Geometry priors ``area_m2`` and ``ua_prior`` are in
    physical units of m^2 and W/K. Other sensor and command features retain
    the native or normalized observation values emitted in ``obs``.
    ``previous_*_action`` features are normalized to ``[-1.0, 1.0]``.
    """

    x_zone: np.ndarray
    x_ahu: np.ndarray
    x_plant: np.ndarray
    mask: np.ndarray


class BuildingGraphParser:
    """Build per-zone, per-AHU, and plant features for one building."""

    def __init__(self) -> None:
        self.graph_meta: GraphMeta | None = None
        self._field_index: dict[str, int] = {}
        self._action_normalization_metadata: Mapping[str, Any] = {}

    def parse_metadata(self, meta: Mapping[str, Any]) -> GraphMeta:
        fields = tuple(meta["observation_field_names"])
        self._field_index = {name.casefold(): i for i, name in enumerate(fields)}
        self._action_normalization_metadata = meta.get(
            "action_normalization_metadata", {}
        )

        zone_actions = meta["zone_action_indices"]
        raw_zone_ids = sorted(zone_actions, key=_natural_key)
        zone_ids = tuple(_vav_id(zone_id) for zone_id in raw_zone_ids)
        zone_action_by_id = dict(zip(zone_ids, raw_zone_ids))

        assignments = meta.get("ahu_zone_assignments", meta.get("aha_zone_assignments"))
        if not assignments:
            raise ValueError("Missing ahu_zone_assignments.")
        ahu_ids = tuple(sorted(assignments, key=_natural_key))
        zone_lookup = {_zone_key(zone): i for i, zone in enumerate(zone_ids)}
        zone_ahu = np.full(len(zone_ids), -1, dtype=np.int64)
        for ahu_index, ahu_id in enumerate(ahu_ids):
            for room_id in assignments[ahu_id]:
                zone_index = zone_lookup.get(_zone_key(room_id))
                if zone_index is None or zone_ahu[zone_index] >= 0:
                    raise ValueError(f"Invalid or duplicate AHU zone assignment: {room_id}")
                zone_ahu[zone_index] = ahu_index
        if np.any(zone_ahu < 0):
            raise ValueError("Every VAV must belong to exactly one AHU.")

        n_continuous = int(meta["n_continuous_action"])
        temp = np.asarray(meta["temp_indices"], dtype=np.int64)
        pressure = np.asarray(meta["pressure_indices"], dtype=np.int64)
        recirculation = np.asarray(meta["recirculation_indices"], dtype=np.int64)
        water = np.asarray(meta["water_indices"], dtype=np.int64)
        zone_action = np.asarray(
            [
                [
                    zone_actions[zone_action_by_id[zone_id]][field]
                    for field in ZONE_ACTION_FIELDS
                ]
                for zone_id in zone_ids
            ],
            dtype=np.int64,
        )
        all_indices = np.concatenate((temp, pressure, recirculation, water, zone_action.ravel()))
        if sorted(all_indices.tolist()) != list(range(n_continuous)):
            raise ValueError("Action indices must partition continuous actions exactly once.")
        if len(temp) != len(ahu_ids) or len(recirculation) != len(ahu_ids):
            raise ValueError("AHU action indices do not match the number of AHUs.")
        if len(pressure) < len(ahu_ids) or not len(water):
            raise ValueError("Missing AHU pressure or water action indices.")

        zone_obs = np.asarray(
            [
                [
                    _device_field_index(
                        self._field_index,
                        _zone_aliases(zone_id),
                        field,
                        required=True,
                    )
                    for field in ZONE_OBSERVATION_FIELDS
                ]
                for zone_id in zone_ids
            ],
            dtype=np.int64,
        )
        ahu_obs = np.asarray(
            [
                [
                    _device_field_index(
                        self._field_index,
                        (ahu_id, f"ahs_{ahu_id}"),
                        field,
                        required=field
                        not in ("outside_air_temperature_sensor", "supply_fan_run_command"),
                    )
                    for field in AHU_OBSERVATION_FIELDS
                ]
                for ahu_id in ahu_ids
            ],
            dtype=np.int64,
        )
        plant_obs = np.asarray(
            [
                _global_field_index(self._field_index, "supply_water_temperature_sensor"),
                *(
                    self._field_index.get(name, -1)
                    for name in (
                        "comfort_mode_now",
                        "comfort_mode_soon",
                        "num_occupants",
                        "hod_cos_000",
                        "hod_sin_000",
                        "dow_cos_000",
                        "dow_sin_000",
                    )
                ),
            ],
            dtype=np.int64,
        )
        area, ua = _geometry_priors(meta.get("zone_map"), zone_ids)

        self.graph_meta = GraphMeta(
            n_continuous_action=n_continuous,
            n_discrete_action=int(meta["n_discrete_action"]),
            observation_field_names=fields,
            zone_ids=zone_ids,
            ahu_ids=ahu_ids,
            zone_ahu_indices=zone_ahu,
            zone_area=area,
            zone_ua=ua,
            temp_indices=temp,
            pressure_indices=pressure,
            recirculation_indices=recirculation,
            water_indices=water,
            zone_action_indices=zone_action,
            zone_observation_indices=zone_obs,
            ahu_observation_indices=ahu_obs,
            plant_observation_indices=plant_obs,
            observation_normalization_metadata=meta.get(
                "observation_normalization_metadata", {}
            ),
        )
        return self.graph_meta

    def encode_step(
        self,
        obs: Sequence[float] | np.ndarray,
        prev_act: Mapping[str, Any] | Sequence[float] | np.ndarray | None,
    ) -> StepTensors:
        meta = self.graph_meta
        if meta is None:
            raise RuntimeError("Call parse_metadata(meta) before encode_step(...).")

        values = np.asarray(obs, dtype=np.float32)
        if values.shape != (len(meta.observation_field_names),):
            raise ValueError(
                f"obs has shape {values.shape}; expected "
                f"({len(meta.observation_field_names)},)."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Observation contains non-finite values.")

        if prev_act is None:
            previous = self._initial_previous_actions(values, meta)
        elif isinstance(prev_act, Mapping):
            previous = np.asarray(prev_act["continuous_action"], dtype=np.float32)
        else:
            previous = np.asarray(prev_act, dtype=np.float32)
        if previous.shape != (meta.n_continuous_action,):
            raise ValueError("Previous continuous action has the wrong length.")
        if not np.all(np.isfinite(previous)):
            raise ValueError("Previous continuous action contains non-finite values.")

        zone = np.zeros((len(meta.zone_ids), len(ZONE_FEATURE_NAMES)), np.float32)
        for i, indices in enumerate(meta.zone_observation_indices):
            zone[i, :6] = [
                self._read(values, index, meta, temperature=column < 3)
                for column, index in enumerate(indices)
            ]
            zone[i, 6:8] = (meta.zone_area[i], meta.zone_ua[i])
            zone[i, 8:] = previous[meta.zone_action_indices[i]]

        ahu = np.zeros((len(meta.ahu_ids), len(AHU_FEATURE_NAMES)), np.float32)
        for i, indices in enumerate(meta.ahu_observation_indices):
            ahu[i, :10] = [
                self._read(values, index, meta, temperature=column in (0, 1, 6))
                for column, index in enumerate(indices)
            ]
            ahu[i, 10:] = previous[
                [
                    meta.temp_indices[i],
                    meta.pressure_indices[i],
                    meta.recirculation_indices[i],
                ]
            ]

        plant = np.zeros((1, len(PLANT_FEATURE_NAMES)), np.float32)
        plant[0, :8] = [
            self._read(values, index, meta, temperature=i == 0)
            for i, index in enumerate(meta.plant_observation_indices)
        ]
        plant[0, 8] = float(np.mean(previous[meta.water_indices]))
        if len(meta.pressure_indices) > len(meta.ahu_ids):
            plant[0, 9] = previous[meta.pressure_indices[-1]]
        plant[0, 10] = float(prev_act is None)
        return StepTensors(zone, ahu, plant, np.ones(len(meta.zone_ids), dtype=bool))

    def _initial_previous_actions(
        self, values: np.ndarray, meta: GraphMeta
    ) -> np.ndarray:
        previous = np.zeros(meta.n_continuous_action, dtype=np.float32)

        for i, action_indices in enumerate(meta.zone_action_indices):
            zone_id = meta.zone_ids[i]
            for action_index, observation_column, action_field in zip(
                action_indices, (4, 5), ZONE_ACTION_FIELDS
            ):
                previous[action_index] = self._normalize_initial_action(
                    self._native_observation_value(
                        values,
                        meta.zone_observation_indices[i, observation_column],
                        meta,
                    ),
                    action_field,
                    (zone_id,),
                )

        for i, action_index in enumerate(meta.temp_indices):
            previous[action_index] = self._normalize_initial_action(
                self._native_observation_value(
                    values, meta.ahu_observation_indices[i, 1], meta
                ),
                "supply_air_temperature_setpoint",
                (meta.ahu_ids[i],),
            )
        for i, action_index in enumerate(meta.pressure_indices):
            if i < len(meta.ahu_ids):
                observation_index = meta.ahu_observation_indices[i, 3]
                action_field = "supply_air_static_pressure_setpoint"
                devices = (meta.ahu_ids[i],)
            else:
                observation_index = _differential_pressure_observation_index(
                    self._field_index
                )
                action_field = "differential_pressure_setpoint"
                devices = ()
            if observation_index >= 0:
                previous[action_index] = self._normalize_initial_action(
                    self._native_observation_value(values, observation_index, meta),
                    action_field,
                    devices,
                )

        for i, action_index in enumerate(meta.recirculation_indices):
            previous[action_index] = self._normalize_initial_action(
                self._native_observation_value(
                    values, meta.ahu_observation_indices[i, 8], meta
                ),
                "recirculation_percentage_command",
                (meta.ahu_ids[i],),
            )
        for action_index in meta.water_indices:
            previous[action_index] = self._normalize_initial_action(
                self._native_observation_value(
                    values, meta.plant_observation_indices[0], meta
                ),
                "supply_water_temperature_setpoint",
                ("hws", "boiler", "hot_water_system"),
            )
        return previous

    @staticmethod
    def _native_observation_value(
        values: np.ndarray, index: int, meta: GraphMeta
    ) -> float:
        if index < 0:
            return 0.0
        value = float(values[index])
        field = meta.observation_field_names[index].casefold()
        return _denormalize_observation_value(
            value, field, meta.observation_normalization_metadata
        )

    def _normalize_initial_action(
        self, native_value: float, action_field: str, devices: Sequence[str]
    ) -> float:
        normalization = _action_normalization(
            self._action_normalization_metadata, action_field, devices
        )
        if normalization is None:
            return 0.0
        try:
            native_min = float(normalization["min_native_value"])
            native_max = float(normalization["max_native_value"])
            normalized_min = float(normalization["min_normalized_value"])
            normalized_max = float(normalization["max_normalized_value"])
        except (KeyError, TypeError, ValueError):
            return 0.0
        if (
            not all(
                math.isfinite(value)
                for value in (native_min, native_max, normalized_min, normalized_max)
            )
            or native_max == native_min
        ):
            return 0.0
        normalized = normalized_min + (
            (float(native_value) - native_min)
            / (native_max - native_min)
            * (normalized_max - normalized_min)
        )
        return float(np.clip(normalized, -1.0, 1.0))

    @staticmethod
    def _read(
        values: np.ndarray,
        index: int,
        meta: GraphMeta,
        temperature: bool = False,
    ) -> float:
        if index < 0:
            return 0.0
        value = float(values[index])
        if not temperature or 150.0 <= value <= 450.0:
            return value

        field = meta.observation_field_names[index].casefold()
        value = _denormalize_observation_value(
            value, field, meta.observation_normalization_metadata
        )
        if not 150.0 <= value <= 450.0:
            raise ValueError(f"Cannot convert {field} to Kelvin.")
        return value


def _natural_key(value: str) -> tuple[Any, ...]:
    return tuple(int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(value)))


def _number(value: str) -> int | None:
    match = re.search(r"(\d+)$", str(value))
    return int(match.group(1)) if match else None


def _vav_id(value: str) -> str:
    number = _number(value)
    return f"VAV_{number}" if number is not None else str(value)


def _zone_key(value: str) -> int | str:
    number = _number(value)
    return number if number is not None else str(value).casefold()


def _zone_aliases(zone_id: str) -> tuple[str, ...]:
    number = _number(zone_id)
    if number is None:
        return (zone_id,)
    return (zone_id, f"vav_{number}", f"vav_id_{number}", f"room_{number}")


def _device_field_index(
    fields: Mapping[str, int],
    devices: Sequence[str],
    field: str,
    required: bool = False,
) -> int:
    for device in devices:
        index = fields.get(f"{device}_{field}".casefold())
        if index is not None:
            return index
    matches = [
        index
        for name, index in fields.items()
        if name.endswith(f"_{field}".casefold())
        and any(f"_{device.casefold()}_" in f"_{name}_" for device in devices)
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous observation field {field}.")
    if matches:
        return matches[0]
    if required:
        raise ValueError(f"Missing observation field {field} for {devices[0]}.")
    LOGGER.warning(
        "Optional observation field %s for %s is missing; its feature will be zero.",
        field,
        devices[0],
    )
    return -1


def _global_field_index(fields: Mapping[str, int], field: str) -> int:
    matches = [index for name, index in fields.items() if name.endswith(field)]
    if len(matches) == 1:
        return matches[0]
    for prefix in ("hws_", "boiler_", "hot_water_system_"):
        preferred = [
            index
            for name, index in fields.items()
            if name.startswith(prefix) and name.endswith(field)
        ]
        if len(preferred) == 1:
            return preferred[0]
    raise ValueError(f"Missing or ambiguous plant observation field {field}.")


def _action_normalization(
    metadata: Mapping[str, Any], action_field: str, devices: Sequence[str]
) -> Mapping[str, Any] | None:
    normalized_metadata = {
        str(key).casefold(): value for key, value in metadata.items()
    }
    field_aliases = {
        "supply_air_static_pressure_setpoint": (
            "supply_air_static_pressure_setpoint",
            "static_pressure_setpoint",
        ),
        "supply_water_temperature_setpoint": (
            "supply_water_temperature_setpoint",
            "supply_water_setpoint",
        ),
        "differential_pressure_setpoint": (
            "differential_pressure_setpoint",
            "differential_pressure",
        ),
    }.get(action_field, (action_field,))

    for device in devices:
        for field in field_aliases:
            value = normalized_metadata.get(f"{device}_{field}".casefold())
            if value is not None:
                return value
    for field in field_aliases:
        value = normalized_metadata.get(field.casefold())
        if value is not None:
            return value

    if devices:
        return None
    matches = [
        value
        for key, value in normalized_metadata.items()
        if any(key.endswith(f"_{field}".casefold()) for field in field_aliases)
    ]
    return matches[0] if len(matches) == 1 else None


def _denormalize_observation_value(
    value: float, field: str, normalization_metadata: Mapping[str, Any]
) -> float:
    matches = [
        key for key in normalization_metadata if field.endswith(key.casefold())
    ]
    if not matches:
        return value
    stats = normalization_metadata[max(matches, key=len)]
    value *= float(
        stats.get("sample_std", math.sqrt(stats.get("sample_variance", 1.0)))
    )
    return value + float(stats.get("sample_mean", 0.0))


def _differential_pressure_observation_index(fields: Mapping[str, int]) -> int:
    for suffix in ("differential_pressure_sensor", "differential_pressure_setpoint"):
        matches = [index for name, index in fields.items() if name.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
    return -1


def _geometry_priors(
    zone_map: Any, zone_ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    fallback = np.full(len(zone_ids), 55.0, np.float32), np.full(
        len(zone_ids), 18.0, np.float32
    )
    if zone_map is None:
        LOGGER.warning("zone_map is missing; using default geometry priors.")
        return fallback

    grid = np.asarray(zone_map)
    if grid.ndim != 2 or not np.all(np.isin(grid, (0, 1, 2))):
        raise ValueError("zone_map must be 2-D and contain only 0, 1, and 2.")
    labels = np.full(grid.shape, -1, dtype=np.int32)
    counts: list[int] = []
    edges: list[int] = []
    for row, col in np.argwhere(grid == 0):
        if labels[row, col] >= 0:
            continue
        label, size, perimeter = len(counts), 0, 0
        labels[row, col] = label
        stack = [(int(row), int(col))]
        while stack:
            r, c = stack.pop()
            size += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]):
                    continue
                if grid[nr, nc] == 0 and labels[nr, nc] < 0:
                    labels[nr, nc] = label
                    stack.append((nr, nc))
                elif grid[nr, nc] == 2:
                    perimeter += 1
                elif grid[nr, nc] == 1:
                    rr, cc = r + 2 * dr, c + 2 * dc
                    perimeter += int(
                        0 <= rr < grid.shape[0]
                        and 0 <= cc < grid.shape[1]
                        and grid[rr, cc] == 2
                    )
        counts.append(size)
        edges.append(perimeter)

    if len(counts) != len(zone_ids):
        LOGGER.warning(
            "zone_map has %d connected rooms for %d VAVs; "
            "using default geometry priors.",
            len(counts),
            len(zone_ids),
        )
        return fallback
    parsed_nums = [_number(zid) for zid in zone_ids]
    if any(number is None for number in parsed_nums):
        LOGGER.warning(
            "Cannot map non-numbered VAV IDs to zone_map; "
            "using default geometry priors."
        )
        return fallback
    base_idx = 0 if any(n == 0 for n in parsed_nums if n is not None) else 1
    components = [number - base_idx for number in parsed_nums if number is not None]
    if sorted(components) != list(range(len(counts))):
        LOGGER.warning(
            "VAV IDs do not map one-to-one to zone_map components; "
            "using default geometry priors."
        )
        return fallback

    area, ua = np.empty(len(zone_ids), np.float32), np.empty(len(zone_ids), np.float32)
    for i, (zone_id, num) in enumerate(zip(zone_ids, parsed_nums)):
        component = (num - base_idx) if num is not None else i
        if not 0 <= component < len(counts):
            LOGGER.warning("Cannot map %s to zone_map; using default priors.", zone_id)
            return fallback
        area[i] = max(1.0, counts[component] * 0.04)
        ua[i] = max(0.5, edges[component] * 0.78)
    return area, ua
