"""Starting point for your own policy. Edit this file.

This is the template a submission is built from. As shipped it returns the zero
action on every step, which is a valid action but a poor controller: it does
nothing at all. It exists so `python -m smart_buildings.evaluate` runs out of
the box and so you have a working shape to edit rather than a blank file.

Run it with:

    python -m smart_buildings.evaluate --policies transfer \\
        --buildings building_train_1 --weathers fairbanks_1

A policy needs exactly two things: ``__init__(building_meta_data, action_spec)``
and ``get_action(obs)``. Nothing else is required, there is no base class to
subclass, and nothing needs registering unless you rename the class -- in which
case update ``POLICY_MAP`` in ``evaluate.py``.

## The action

Hybrid, and its shape depends on the building. For a building with ``K`` air
handlers and ``V`` VAV boxes (one per zone):

    discrete_action    int32,   shape (K + 1,)       on/off per AHU, plus the pump
    continuous_action  float32, shape (3K + 2 + 2V,) three setpoints per AHU, two
                                                     for the hot-water system, and
                                                     two per VAV box

Continuous values are normalised to ``[-1, 1]`` and the environment maps them to
physical units. Discrete values are ``{0, 1}``.

**The continuous layout is interleaved, not grouped.** The plant entries run
``[temp_0, pressure_0, recirculation_0, temp_1, ...]`` with the two water-system
entries appended, and the zone entries follow those. Do not assume the ordering:
read ``building_meta_data["temp_indices"]``, ``["pressure_indices"]``,
``["recirculation_indices"]``, ``["water_indices"]`` and
``["zone_action_indices"]`` and scatter into those positions. A policy that
hardcodes the layout will appear to work and quietly drive the wrong actuator.

The first four are positional lists in AHU order. ``zone_action_indices`` is not:
it maps VAV id (``"VAV_7"``) to setpoint name to index, because a zone decision is
about one particular box and there is no order to count along.
``building_meta_data["ahu_zone_assignments"]`` tells you which zones each AHU
serves, in ``room_N`` form -- the matching box is ``VAV_N``.

## What the continuous setpoints do

Per air handler:

| setpoint | effect |
|---|---|
| supply air temperature | how cold or hot the air arriving at the zones is |
| supply air static pressure | how hard the fan pushes, so how much air moves |
| recirculation | fraction of return air reused instead of drawn from outside |

Per VAV box, so per zone:

| setpoint | effect |
|---|---|
| supply air damper | this zone's share of the air the fan is moving |
| reheat valve | hot water to this zone's coil, to temper air that is too cold |

And for the hot-water system:

| setpoint | effect |
|---|---|
| supply water temperature | how hot the heating loop runs |
| differential pressure | how hard the pump pushes water round the loop |

The air side is what moves zone temperature quickly. The water side sets how much
heating capacity is available for the air side to use. The AHU picks one supply
air temperature for every zone it serves, so the dampers and reheat valves are
the only place a per-zone decision can be made at all -- that is where the
headroom over the shipped baselines mostly is.

**The air handler can only cool. All heat in this building comes from the VAV
reheat coils, fed by the hot-water loop.** The AHU mixes return air with outside
air and then cools that mixture down to your setpoint, so what actually leaves it
is::

    supply air = min(mixed air temperature, your setpoint)

Read that formula before you tune the supply air temperature action, because it
means the action goes dead whenever the mixed air is already colder than the
coldest value you are allowed to command. That is not a rare corner.

Work out when it happens. Mixing gives ``mixed = r*return + (1-r)*outside``
with ``r`` capped at 0.70, the coldest setpoint you can command is 285 K, and
return air from a building in band is about 293 K. So the setpoint is inert
whenever outside air is below **-6.8 C**, whatever you command. Over the scored
window of the shipped strips that works out as:

| station | ambient range | hours the setpoint is inert |
|---|---|---|
| singapore | 22.9 to 34.0 C | 0.0% |
| phoenix | 0.4 to 45.6 C | 0.0% |
| atlanta | -3.9 to 35.0 C | 0.0% |
| denver | -21.1 to 37.2 C | 3.8% |
| fairbanks | -42.0 to 28.9 C | 31.5% |

So in the cold the real levers are the hot-water temperature and the reheat
valves, and the supply air temperature action is mostly along for the ride. In
the heat it is one of the strongest levers you have. This is a property of the
plant, stated here so you do not have to discover it by ablation.

**Ventilation floors are enforced by the simulator, not by you.** A running AHU
holds a minimum static pressure, cannot recirculate more than 70%, and every VAV
damper is floored at 10% open. Commanding below a floor is not an error; you
simply get the floor. Occupied zones have to keep receiving outside air, so
"close everything" is not available as an energy strategy.

## The observation

One flat float vector whose length varies by building: 352 for
``building_train_1``, 271 for ``building_train_8``.
``building_meta_data["observation_field_names"]`` gives a name per element, so
build an index table once in ``__init__`` and slice with it, rather than
assuming offsets.

It contains, per zone: air temperature, current heating and cooling setpoints,
damper position, reheat valve position, airflow setpoint. Per air handler: supply
air temperature and setpoint, static pressure and setpoint, airflow and setpoint,
outside air temperature, recirculation, cooling request count, fan status. Plus
the hot-water system, building occupancy, comfort-schedule flags, and cyclically
encoded time of day and day of week.

The damper and reheat positions are what the boxes actually took, which is not
always what you asked for: a command below the ventilation floor is reported back
at the floor.

**There is no weather label, month, station name or building id.** Which climate
you are in has to be inferred from ``outside_air_temperature_sensor``, building
state and time of day. This is deliberate: hardcoding a reference to a held-out
config or weather seed is disqualifying under the competition rules.

## What you are scored on

Per step, a weighted trade-off: 0.6 occupant comfort, 0.2 energy cost, 0.2
carbon. Comfort is judged against a band that widens outside comfort hours, and
the penalty is **unbounded** -- it grows quadratically once a zone is more than
5 K outside the band, so one badly neglected zone can dominate a whole episode.

Doing nothing is not safe, and the zero action is not "nothing". Zero is the
*middle* of each normalised range, so leaving this file as shipped commands every
damper half open and every valve half shut, not off. Look at the shipped
baselines in this directory for reference points. The four that define the
score are ``bang_bang``, ``fixed_setpoint``, ``pid`` and ``pid_water``, and the
two weak ones fail in opposite climates: ``bang_bang`` is the worst of the four
in the cold, ``fixed_setpoint`` the worst of the four in the heat. So the
bottom of the scale is not one controller's bad day, and a policy that beats
the floor everywhere has to be good in both. ``all_off`` is runnable too, as a
sense of what an actually-off building costs, but it is not one of the four.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.policies.v28_base import ApexZeroRegretV28


class TransferPolicy:
    """Thin Starter Kit wrapper around the V28 policy."""

    name = "transfer"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        checkpoint_path: Path | None = None,
        device_name: str | None = None,
    ) -> None:
        """Set up whatever your policy needs, once per building.

        Args:
            building_meta_data: Action indices, observation field names,
                zone-to-AHU assignment, floor plan, comfort schedule and
                normalisation constants for this building. Build any index
                tables here, not in ``get_action`` -- this runs once, that runs
                8640 times.
            action_spec: The hybrid action spec for this building.
            checkpoint_path: Explicit student checkpoint for this instance.
            device_name: Explicit device for running the student.
        """
        if checkpoint_path is None:
            checkpoint_path = os.environ.get("SMART_BUILDINGS_STUDENT_CHECKPOINT")
        self.policy = None
        self.student = None
        if checkpoint_path:
            self._load_student(
                Path(checkpoint_path),
                building_meta_data,
                device_name or os.environ.get("SMART_BUILDINGS_STUDENT_DEVICE", "cpu"),
            )
        else:
            self.policy = ApexZeroRegretV28(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if self.student is None:
            if self.policy is None:
                raise RuntimeError("TransferPolicy has no active policy.")
            return self.policy.get_action(obs)
        return self._get_student_action(obs)

    def record_executed_action(self, action: Mapping[str, np.ndarray]) -> None:
        """Use the applied action as the history input during mixed rollouts."""
        if self.student is None:
            raise RuntimeError("Student policy is not initialized.")
        self.student["previous_action"] = action

    def _load_student(
        self,
        checkpoint_path: Path,
        building_meta_data: Mapping[str, Any],
        device_name: str,
    ) -> None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Student checkpoint not found: {checkpoint_path}")
        import torch

        from src.features.graph_parser import BuildingGraphParser
        from src.features.history_buffer import HistoryBuffer
        from src.models.policy_net import StudentPolicyNet

        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for TransferPolicy but is unavailable."
            )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Invalid student checkpoint: {checkpoint_path}")
        model_config = checkpoint.get("model_config")
        feature_spec = checkpoint.get("feature_spec")
        norm_stats = checkpoint.get("norm_stats")
        if not isinstance(model_config, dict) or not isinstance(feature_spec, dict):
            raise TypeError("Student checkpoint is missing model or feature config.")
        if not isinstance(norm_stats, dict) or not checkpoint.get("run_id"):
            raise ValueError("Student checkpoint is missing normalization or run_id.")
        if feature_spec.get("continuous_layout") != "zone_2_then_ahu_3_then_plant_3":
            raise ValueError("Student checkpoint has an unsupported continuous layout.")
        if feature_spec.get("discrete_layout") != "ahu_then_pump":
            raise ValueError("Student checkpoint has an unsupported discrete layout.")

        model = StudentPolicyNet(**model_config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device)
        model.eval()

        parser = BuildingGraphParser()
        graph = parser.parse_metadata(building_meta_data)
        if len(graph.water_indices) > 2:
            raise ValueError("Student policy supports at most two water actions.")
        if len(graph.pressure_indices) not in (
            len(graph.ahu_ids),
            len(graph.ahu_ids) + 1,
        ):
            raise ValueError(
                "Student policy supports at most one plant pressure action."
            )
        if graph.n_discrete_action not in (
            len(graph.ahu_ids),
            len(graph.ahu_ids) + 1,
        ):
            raise ValueError(
                "Student discrete action count must be AHUs plus optional pump."
            )
        history_size = int(feature_spec.get("history_size", 0))
        if history_size <= 0:
            raise ValueError("Student checkpoint has an invalid history_size.")
        self.student = {
            "model": model,
            "device": device,
            "parser": parser,
            "graph": graph,
            "history": HistoryBuffer(history_size),
            "norm_stats": norm_stats,
            "previous_action": None,
            "run_id": str(checkpoint["run_id"]),
        }

    def _get_student_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        student = self.student
        if student is None:
            raise RuntimeError("Student policy is not initialized.")
        parser = student["parser"]
        graph = student["graph"]
        encoded = parser.encode_step(obs, student["previous_action"])
        history = student["history"]
        history.append(encoded)
        tensors = history.as_tensors()
        normalized = {}
        for name, values in (
            ("zone", tensors.x_zone),
            ("ahu", tensors.x_ahu),
            ("plant", tensors.x_plant),
        ):
            stats = student["norm_stats"].get(name)
            if not isinstance(stats, dict) or "mean" not in stats or "std" not in stats:
                raise ValueError(f"Student checkpoint is missing {name} normalization.")
            mean = np.asarray(stats["mean"], dtype=np.float32)
            std = np.asarray(stats["std"], dtype=np.float32)
            if mean.shape != (values.shape[-1],) or std.shape != mean.shape:
                raise ValueError(
                    f"Student checkpoint has invalid {name} normalization."
                )
            if (
                not np.all(np.isfinite(mean))
                or not np.all(np.isfinite(std))
                or np.any(std <= 0.0)
            ):
                raise ValueError(f"Student checkpoint has invalid {name} statistics.")
            normalized[name] = (values - mean) / std
            normalized[name] = np.where(
                tensors.time_mask[:, None, None], normalized[name], 0.0
            )
        model_inputs = (
            torch.from_numpy(normalized["zone"]).unsqueeze(0).to(student["device"]),
            torch.from_numpy(normalized["ahu"]).unsqueeze(0).to(student["device"]),
            torch.from_numpy(normalized["plant"]).unsqueeze(0).to(student["device"]),
            torch.from_numpy(tensors.mask).unsqueeze(0).to(student["device"]),
        )
        with torch.inference_mode():
            cont_pred, disc_logits = student["model"](*model_inputs)
        continuous = cont_pred[0].detach().cpu().numpy()
        discrete_logits = disc_logits[0].detach().cpu().numpy()
        zone_count = len(graph.zone_ids)
        ahu_count = len(graph.ahu_ids)
        zone_actions = continuous[: zone_count * 2].reshape(zone_count, 2)
        ahu_start = zone_count * 2
        ahu_actions = continuous[ahu_start : ahu_start + ahu_count * 3].reshape(
            ahu_count, 3
        )
        plant_actions = continuous[ahu_start + ahu_count * 3 :]
        if plant_actions.shape != (3,):
            raise ValueError(
                "Student continuous output does not match the feature spec."
            )
        if not np.all(np.isfinite(continuous)) or not np.all(
            np.isfinite(discrete_logits)
        ):
            raise FloatingPointError("Student produced a non-finite action.")

        continuous_action = np.zeros(graph.n_continuous_action, dtype=np.float32)
        continuous_action[graph.zone_action_indices] = zone_actions
        continuous_action[graph.temp_indices] = ahu_actions[:, 0]
        continuous_action[graph.pressure_indices[:ahu_count]] = ahu_actions[:, 1]
        continuous_action[graph.recirculation_indices] = ahu_actions[:, 2]
        continuous_action[graph.water_indices] = plant_actions[
            : len(graph.water_indices)
        ]
        if len(graph.pressure_indices) > ahu_count:
            continuous_action[graph.pressure_indices[-1]] = plant_actions[2]
        continuous_action = np.clip(continuous_action, -1.0, 1.0).astype(np.float32)

        discrete_action = np.zeros(graph.n_discrete_action, dtype=np.int32)
        discrete_action[:ahu_count] = (discrete_logits[:ahu_count] >= 0.0).astype(
            np.int32
        )
        if graph.n_discrete_action > ahu_count:
            discrete_action[ahu_count] = int(discrete_logits[ahu_count] >= 0.0)
        action = {
            "continuous_action": continuous_action,
            "discrete_action": discrete_action,
        }
        student["previous_action"] = action
        return action
