import numpy as np
import pytest

from src.features.graph_parser import StepTensors
from src.features.history_buffer import HistoryBuffer


def _step(value):
    return StepTensors(
        x_zone=np.full((2, 3), value, dtype=np.float32),
        x_ahu=np.full((1, 2), value, dtype=np.float32),
        x_plant=np.full((1, 1), value, dtype=np.float32),
        mask=np.asarray([True, False]),
    )


def test_left_pads_chronologically_and_evicts_oldest_steps():
    buffer = HistoryBuffer(window_size=3)
    buffer.append(_step(1.0))
    buffer.append(_step(2.0))
    buffer.append(_step(3.0))
    buffer.append(_step(4.0))

    history = buffer.as_tensors()

    np.testing.assert_array_equal(history.x_zone[:, 0, 0], [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(history.x_ahu[:, 0, 0], [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(history.x_plant[:, 0, 0], [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(history.time_mask, [True, True, True])
    np.testing.assert_array_equal(
        history.mask,
        [[True, False], [True, False], [True, False]],
    )


def test_left_pads_initial_history_and_does_not_keep_input_aliases():
    buffer = HistoryBuffer(window_size=3)
    step = _step(5.0)
    buffer.append(step)
    step.x_zone[:] = 99.0

    history = buffer.as_tensors()

    np.testing.assert_array_equal(history.x_zone[:, 0, 0], [0.0, 0.0, 5.0])
    np.testing.assert_array_equal(history.time_mask, [False, False, True])
    np.testing.assert_array_equal(
        history.mask,
        [[False, False], [False, False], [True, False]],
    )


def test_clear_allows_new_building_shapes_and_empty_buffer_errors():
    buffer = HistoryBuffer(window_size=2)
    buffer.append(_step(1.0))
    buffer.clear()
    buffer.append(
        StepTensors(
            x_zone=np.ones((1, 3), dtype=np.float32),
            x_ahu=np.ones((2, 2), dtype=np.float32),
            x_plant=np.ones((1, 1), dtype=np.float32),
            mask=np.asarray([True]),
        )
    )

    assert len(buffer) == 1
    assert buffer.as_tensors().x_zone.shape == (2, 1, 3)

    buffer.clear()
    with pytest.raises(RuntimeError, match="empty buffer"):
        buffer.as_tensors()


def test_rejects_mixed_building_shapes_until_cleared():
    buffer = HistoryBuffer(window_size=2)
    buffer.append(_step(1.0))
    different_zone_count = StepTensors(
        x_zone=np.ones((1, 3), dtype=np.float32),
        x_ahu=np.ones((1, 2), dtype=np.float32),
        x_plant=np.ones((1, 1), dtype=np.float32),
        mask=np.asarray([True]),
    )

    with pytest.raises(ValueError, match="clear the buffer"):
        buffer.append(different_zone_count)


@pytest.mark.parametrize("window_size", [0, -1])
def test_rejects_non_positive_window_size(window_size):
    with pytest.raises(ValueError, match="positive integer"):
        HistoryBuffer(window_size)
