"""Fixed-window history for parsed observations and previous actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.features.graph_parser import StepTensors


@dataclass(frozen=True)
class HistoryTensors:
    """A left-padded sequence of graph features, oldest step first.

    The leading dimension of each feature array is the time dimension.
    ``time_mask`` marks real steps, while ``mask`` combines each step's zone
    mask with the time padding mask.
    """

    x_zone: np.ndarray
    x_ahu: np.ndarray
    x_plant: np.ndarray
    mask: np.ndarray
    time_mask: np.ndarray


class HistoryBuffer:
    """Keep a bounded, per-episode sequence of parsed graph features."""

    def __init__(self, window_size: int) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be a positive integer.")
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer.")

        self.window_size = window_size
        self._steps: deque[StepTensors] = deque(maxlen=window_size)
        self._step_shapes: tuple[tuple[int, ...], ...] | None = None

    def __len__(self) -> int:
        return len(self._steps)

    def clear(self) -> None:
        """Discard the current episode's history."""
        self._steps.clear()
        self._step_shapes = None

    def append(self, step: StepTensors) -> None:
        """Append one encoded step, keeping a defensive copy of its arrays."""
        if not isinstance(step, StepTensors):
            raise TypeError("step must be a StepTensors instance.")

        x_zone = self._as_feature_array(step.x_zone, "x_zone", ndim=2)
        x_ahu = self._as_feature_array(step.x_ahu, "x_ahu", ndim=2)
        x_plant = self._as_feature_array(step.x_plant, "x_plant", ndim=2)
        mask = np.asarray(step.mask)

        if x_plant.shape[0] != 1:
            raise ValueError("x_plant must have shape (1, n_features).")
        if mask.dtype != np.bool_:
            raise TypeError("mask must have boolean dtype.")
        if mask.shape != (x_zone.shape[0],):
            raise ValueError("mask must have one entry per zone.")

        shapes = (x_zone.shape, x_ahu.shape, x_plant.shape, mask.shape)
        if self._step_shapes is not None and shapes != self._step_shapes:
            raise ValueError(
                "Step tensor shapes changed; clear the buffer before switching buildings."
            )

        if self._step_shapes is None:
            self._step_shapes = shapes
        self._steps.append(
            StepTensors(
                x_zone=x_zone.copy(),
                x_ahu=x_ahu.copy(),
                x_plant=x_plant.copy(),
                mask=mask.copy(),
            )
        )

    def as_tensors(self) -> HistoryTensors:
        """Return the fixed-size window, left-padded with zeros.

        Raises:
            RuntimeError: If no steps have been appended since construction or
                the last call to :meth:`clear`.
        """
        if not self._steps:
            raise RuntimeError("Cannot build history tensors from an empty buffer.")

        first = self._steps[0]
        x_zone = np.zeros(
            (self.window_size, *first.x_zone.shape), dtype=np.float32
        )
        x_ahu = np.zeros(
            (self.window_size, *first.x_ahu.shape), dtype=np.float32
        )
        x_plant = np.zeros(
            (self.window_size, *first.x_plant.shape), dtype=np.float32
        )
        mask = np.zeros((self.window_size, first.mask.size), dtype=np.bool_)
        time_mask = np.zeros(self.window_size, dtype=np.bool_)

        first_valid_index = self.window_size - len(self._steps)
        for output_index, step in enumerate(self._steps, start=first_valid_index):
            x_zone[output_index] = step.x_zone
            x_ahu[output_index] = step.x_ahu
            x_plant[output_index] = step.x_plant
            mask[output_index] = step.mask
            time_mask[output_index] = True

        return HistoryTensors(x_zone, x_ahu, x_plant, mask, time_mask)

    @staticmethod
    def _as_feature_array(
        values: np.ndarray, name: str, ndim: int
    ) -> np.ndarray:
        array = np.asarray(values)
        if array.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-D.")
        if not np.issubdtype(array.dtype, np.number):
            raise TypeError(f"{name} must contain numeric values.")
        array = np.asarray(array, dtype=np.float32)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values.")
        return array
