"""Combine actions from trained student policies for one building scenario."""

from collections.abc import Mapping, Sequence
from operator import index
from typing import Protocol

import numpy as np


class StudentPolicy(Protocol):
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]: ...

    def record_executed_action(self, action: Mapping[str, np.ndarray]) -> None: ...


class EnsembleWrapper:
    """Blend continuous actions and take discrete actions from one member.

    Each member must be a distinct student policy initialized for the same
    building and scenario. Keep the member histories separate, and feed the
    applied ensemble action back into each history for the next step.
    """

    def __init__(
        self,
        members: Sequence[StudentPolicy],
        weights: Sequence[float],
        *,
        discrete_member: int = 0,
    ) -> None:
        self._members = tuple(members)
        if len(self._members) not in (2, 3):
            raise ValueError("An ensemble requires two or three student policies.")
        if len({id(member) for member in self._members}) != len(self._members):
            raise ValueError("Each ensemble member must be a separate policy instance.")

        weights_array = np.asarray(weights, dtype=np.float64)
        if weights_array.shape != (len(self._members),):
            raise ValueError("Provide one weight per ensemble member.")
        if not np.isfinite(weights_array).all() or (weights_array < 0).any():
            raise ValueError("Ensemble weights must be finite and nonnegative.")
        largest_weight = weights_array.max()
        if largest_weight == 0:
            raise ValueError("At least one ensemble weight must be positive.")
        scaled_weights = weights_array / largest_weight
        self._weights = scaled_weights / scaled_weights.sum()

        self._discrete_member = index(discrete_member)
        if not 0 <= self._discrete_member < len(self._members):
            raise ValueError("The discrete action member index is out of range.")

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Run each member once and return the combined action."""
        actions = [member.get_action(obs) for member in self._members]
        continuous = np.stack([action["continuous_action"] for action in actions])
        discrete = np.stack([action["discrete_action"] for action in actions])
        if continuous.ndim != 2 or discrete.ndim != 2:
            raise ValueError(
                "Ensemble members must return one-dimensional action arrays."
            )
        if not np.isfinite(continuous).all():
            raise FloatingPointError(
                "An ensemble member returned a non-finite continuous action."
            )
        selected_discrete = discrete[self._discrete_member]
        if not np.isin(selected_discrete, (0, 1)).all():
            raise ValueError("The discrete action member must return binary actions.")

        continuous_action = self._weights @ continuous
        action = {
            "continuous_action": np.clip(continuous_action, -1.0, 1.0).astype(
                np.float32
            ),
            "discrete_action": selected_discrete.astype(np.int32),
        }
        self.record_executed_action(action)
        return action

    def record_executed_action(self, action: Mapping[str, np.ndarray]) -> None:
        """Update all members if the caller overrides the proposed action."""
        for member in self._members:
            member.record_executed_action(
                {
                    "continuous_action": action["continuous_action"].copy(),
                    "discrete_action": action["discrete_action"].copy(),
                }
            )
