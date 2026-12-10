"""Multi-teacher oracle and independent V28 teacher adapters (TV2 / D2-1).

Implements:
- ``V28Reactive(ApexZeroRegretV28)``: 1-step adaptive reactive controller with
  dynamic RLS forgetting factor ``lambda_t in [0.985, 0.999]``, shortened
  hot-water reserve hold + 88% reheat-valve discharge cutoff, and zero
  circulation pump pressure when ``is_confirmed_empty`` is True.
- ``V28Lookahead(V28Reactive)``: 12-step (1-hour) pure NumPy/Python rollout
  over ``_free_drift`` for proactive pre-cooling and early charging (including
  occupied hours), automatically falling back to ``V28Reactive`` whenever
  ``_free_drift`` forecast error exceeds the confidence threshold.
- ``MultiTeacherOracle``: Independent wrapper owning ``V28Reactive`` and
  ``V28Lookahead`` with a strictly causal selector (never uses future rewards).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.policies.v28_base import ApexZeroRegretV28


class V28Reactive(ApexZeroRegretV28):
    """Reactive 1-step V28 teacher with adaptive forgetting and plant savings."""

    name = "v28_reactive"

    LAMBDA_MIN = 0.985
    LAMBDA_MAX = 0.999
    WATER_HOLD_STEPS = 12 * 12  # 12 hours (shortened from 72 hours in V28 base)
    VALVE_DISCHARGE_CUTOFF = 0.88

    def reset(self) -> None:
        super().reset()
        self.last_valve_max = 0.0
        self.reactive_forgetting = np.full(self.n_zones, 0.997, dtype=float)
        self.arx_forgetting = np.full(self.n_zones, 0.997, dtype=float)

    @classmethod
    def _adaptive_forgetting(cls, err: np.ndarray, prev_err: np.ndarray) -> np.ndarray:
        """Map prediction error & error jump to lambda_t in [0.985, 0.999]."""
        err_safe = np.where(np.isfinite(err), np.clip(err, 0.0, 2.0), 1.0)
        prev_safe = np.where(np.isfinite(prev_err), np.clip(prev_err, 0.0, 2.0), 1.0)
        jump = np.maximum(err_safe - prev_safe, 0.0)
        # High error (>= 0.25 K) or sudden jump pulls lambda down toward 0.985;
        # steady low error (<= 0.02 K) pushes lambda toward 0.999.
        stress = np.clip((err_safe - 0.02) / 0.23 + 2.0 * jump, 0.0, 1.0)
        return np.clip(
            cls.LAMBDA_MAX - stress * (cls.LAMBDA_MAX - cls.LAMBDA_MIN),
            cls.LAMBDA_MIN,
            cls.LAMBDA_MAX,
        )

    @staticmethod
    def _bounded_rls_adaptive(
        theta: np.ndarray,
        covariance: np.ndarray,
        x: np.ndarray,
        target: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        forgetting: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized bounded RLS supporting per-zone forgetting factors."""
        f = np.asarray(forgetting, dtype=float)
        px = np.einsum("nij,nj->ni", covariance, x)
        den = f + np.einsum("ni,ni->n", x, px)
        gain = px / np.maximum(den[:, None], 1e-9)
        innov = np.clip(target - np.einsum("ni,ni->n", theta, x), -2.0, 2.0)
        fitted = np.clip(theta + gain * innov[:, None], lower, upper)
        upd = (covariance - np.einsum("ni,nj->nij", gain, px)) / f[:, None, None]
        return fitted, 0.5 * (upd + upd.transpose(0, 2, 1))

    def _learn(self, observed: np.ndarray) -> None:
        old = self.previous_observed
        cur_delta = np.zeros(self.n_zones) if old is None else observed - old
        if old is not None and len(self.history) > 1:
            app = self.history[-2]
            feat_old = self._features(old, app["outside"], app["mode"], app["slow"])
            ref_drift = (
                np.einsum("ij,ij->i", self.ref_theta[:, :5], feat_old)
                + self.ref_residual
            )
            ref_g = self.ref_theta[:, 5] / 1000.0
            ref_pred = (
                old
                + ref_drift
                + ref_g * (app["conductance"] * app["supply"] + app["reheat"])
            ) / (1.0 + ref_g * app["conductance"])
            ref_err = np.where(
                np.isfinite(observed - ref_pred),
                np.minimum(np.abs(observed - ref_pred), 2.0),
                2.0,
            )
            prev_ref_err = self.ref_error.copy()
            lam_ref = self._adaptive_forgetting(ref_err, prev_ref_err)
            self.reactive_forgetting = lam_ref

            power = (
                app["conductance"] * (app["supply"] - observed) + app["reheat"]
            ) / 1000.0
            x_ref = np.column_stack((feat_old, power))
            valid_ref = (
                np.isfinite(x_ref).all(axis=1)
                & np.isfinite(cur_delta)
                & (np.abs(cur_delta) <= 3.0)
            )
            if np.any(valid_ref):
                lo = np.zeros_like(self.ref_theta)
                hi = np.ones_like(self.ref_theta) * np.array(
                    [2.0, 5.0, 2.0, 2.0, 2.0, 1.0]
                )
                lo[:, 0] = -2.0
                lo[:, 5] = 0.5 * self.ref_prior
                hi[:, 5] = 1.5 * self.ref_prior
                self.ref_theta[valid_ref], self.ref_cov[valid_ref] = (
                    self._bounded_rls_adaptive(
                        self.ref_theta[valid_ref],
                        self.ref_cov[valid_ref],
                        x_ref[valid_ref],
                        cur_delta[valid_ref] - self.ref_residual[valid_ref],
                        lo[valid_ref],
                        hi[valid_ref],
                        lam_ref[valid_ref],
                    )
                )
            rem_ref = np.clip(
                cur_delta - np.einsum("ni,ni->n", self.ref_theta, x_ref), -5.0, 5.0
            )
            self.ref_residual = np.clip(
                0.65 * self.ref_residual + 0.35 * rem_ref, -5.0, 5.0
            )
            self.ref_error = 0.94 * prev_ref_err + 0.06 * ref_err

            prev = self.history[-3] if len(self.history) > 2 else None
            prev_p = (
                (prev["conductance"] * (prev["supply"] - old) + prev["reheat"])
                if prev is not None
                else np.zeros(self.n_zones)
            )
            before = self._arx_features(
                old, app["outside"], app["mode"], self.arx_prev_delta, prev_p
            )
            mult = 1.0 + self.arx_theta[:, 1] / 20.0
            arx_g = self.arx_theta[:, 5] / 1000.0
            arx_drift = (
                np.einsum("ij,ij->i", self.arx_theta[:, :5], before) + self.arx_residual
            )
            arx_pred = (
                mult * old
                + arx_drift
                + arx_g * (app["conductance"] * app["supply"] + app["reheat"])
            ) / (mult + arx_g * app["conductance"])
            arx_err = np.where(
                np.isfinite(observed - arx_pred),
                np.minimum(np.abs(observed - arx_pred), 2.0),
                2.0,
            )
            prev_arx_err = self.arx_error.copy()
            lam_arx = self._adaptive_forgetting(arx_err, prev_arx_err)
            self.arx_forgetting = lam_arx
            self.arx_error = 0.94 * prev_arx_err + 0.06 * arx_err

            endp = self._arx_features(
                observed, app["outside"], app["mode"], self.arx_prev_delta, prev_p
            )
            x_arx = np.column_stack((endp, power))
            valid_arx = (
                np.isfinite(x_arx).all(axis=1)
                & np.isfinite(cur_delta)
                & (np.abs(cur_delta) <= 8.0)
            )
            if np.any(valid_arx):
                cov = self.arx_cov[valid_arx]
                mag = np.max(np.sum(np.abs(cov), axis=2), axis=1)
                cov *= np.minimum(1.0, 10.0 / np.maximum(mag, 1e-12))[:, None, None]
                px = np.einsum("nij,nj->ni", cov, x_arx[valid_arx])
                f_arx = lam_arx[valid_arx]
                den = f_arx + np.einsum("ni,ni->n", x_arx[valid_arx], px)
                kg = px / np.maximum(den[:, None], 1e-9)
                innov = np.clip(
                    cur_delta[valid_arx]
                    - self.arx_residual[valid_arx]
                    - np.einsum(
                        "ij,ij->i", self.arx_theta[valid_arx], x_arx[valid_arx]
                    ),
                    -2.0,
                    2.0,
                )
                prop = self.arx_theta[valid_arx] + kg * innov[:, None]
                lo = np.zeros_like(prop)
                hi = np.ones_like(prop) * np.array([2.0, 10.0, 0.99, 0.0, 2.0, 1.0])
                lo[:, 0], lo[:, 3] = -2.0, -4.0
                lo[:, 5], hi[:, 5] = (
                    0.25 * self.arx_prior[valid_arx],
                    4.0 * self.arx_prior[valid_arx],
                )
                prop = np.clip(prop, lo, hi)
                prop[:, 3] = np.maximum(prop[:, 3], -0.99 * prop[:, 5])
                self.arx_theta[valid_arx] = prop
                upd = (cov - np.einsum("ni,nj->nij", kg, px)) / f_arx[:, None, None]
                self.arx_cov[valid_arx] = 0.5 * (upd + upd.transpose(0, 2, 1))
            rem_arx = np.clip(
                cur_delta - np.einsum("ij,ij->i", self.arx_theta, x_arx), -5.0, 5.0
            )
            rem_arx = np.where(np.isfinite(rem_arx), rem_arx, self.arx_residual)
            self.arx_residual = np.clip(
                0.65 * self.arx_residual + 0.35 * rem_arx, -5.0, 5.0
            )

        self.arx_observed = observed.copy()
        self.arx_prev_delta = cur_delta.copy()
        self.arx_cur_delta = cur_delta.copy()
        raw_resp = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        ref_resp = self.ref_theta[:, 5]
        ratio = raw_resp / np.maximum(ref_resp, 0.01)
        self.storage_gate = (
            (self.step_count >= 24)
            & np.isfinite(raw_resp)
            & (raw_resp > 0.01)
            & np.isfinite(self.arx_error)
            & np.isfinite(self.ref_error)
            & (self.ref_error > 0.002)
            & (self.arx_error < 0.9 * self.ref_error)
            & (ratio >= 0.35)
            & (ratio <= 2.5)
        )
        self.theta = self.ref_theta.copy()
        self.residual = self.ref_residual.copy()
        self.model_error = self.ref_error.copy()

    def _water_target(self, water_obs: float, water_valid: bool) -> float:
        """Shortened 12h reserve hold and 88% valve discharge cutoff."""
        valve_saturated = self.last_valve_max > self.VALVE_DISCHARGE_CUTOFF

        if water_valid and self.dispatch_reheat_w > 10.0:
            if water_obs < self.HOT_STORAGE_LOW_K or valve_saturated:
                # Cut off tank discharge early when valve opening exceeds 88%
                self.hot_storage_charging = True
            elif water_obs >= self.HOT_STORAGE_HIGH_K:
                self.hot_storage_charging = False
            target = (
                self.HOT_STORAGE_HIGH_K
                if self.hot_storage_charging
                else self.DISPATCH_RELEASE_COMMAND_K
            )
            self.held_water_target = float(target)
            self.water_reserve_ever_qualified = True
            return float(target)

        cancel_thresh = 332.0 if self.is_confirmed_empty else 338.0
        if (
            water_valid
            and self.dispatch_reheat_w <= 10.0
            and water_obs >= cancel_thresh
            and not valve_saturated
        ):
            self.held_water_target = self.DISPATCH_RELEASE_COMMAND_K
            self.water_reserve_ever_qualified = True
            return self.DISPATCH_RELEASE_COMMAND_K

        if self.is_confirmed_empty:
            self.held_water_target = None
            return self.DISPATCH_RELEASE_COMMAND_K

        qual = (self.step_count - self.last_heating_step) < self.WATER_HOLD_STEPS
        obs_c = float(np.clip(water_obs, 150.0, 450.0))
        if qual:
            self.water_reserve_ever_qualified = True
            cur = float(
                np.clip(
                    self.required_water_target
                    if np.isfinite(self.required_water_target)
                    else 350.0,
                    310.0,
                    350.0,
                )
            )
            val = min(350.0, max(320.0, obs_c, cur))
            self.held_water_target = val
            return val

        self.held_water_target = None
        if self.water_reserve_ever_qualified and not valve_saturated:
            return float(np.clip(obs_c, 310.0, 350.0))
        return 310.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action = super().get_action(obs)
        continuous = action["continuous_action"].copy()
        discrete = action["discrete_action"].copy()

        # Track actual decoded valve opening for next step's 88% discharge cutoff.
        v_lim = self._normalization_limits("reheat_valve_percentage_command", 0.0, 1.0)
        if self.valve_indices.size:
            valves_dec = np.clip(
                self._decode_action(continuous[self.valve_indices], v_lim), 0.0, 1.0
            )
            self.last_valve_max = float(np.max(valves_dec))
        else:
            self.last_valve_max = 0.0

        # Force circulation pump pressure = 0.0 when building is confirmed empty
        # and no emergency reheat is actively needed.
        if self.is_confirmed_empty and self.dispatch_reheat_w <= 10.0:
            discrete[-1] = 0
            if self.valve_indices.size:
                continuous[self.valve_indices] = self._native_action(
                    "reheat_valve_percentage_command", 0.0, 0.0, 1.0
                )
            if len(self.pressure_indices) > self.num_ahus:
                continuous[self.pressure_indices[-1]] = self._native_action(
                    "differential_pressure_setpoint", 0.0, 0.0, 20.0
                )
            if self.history:
                self.history[-1]["reheat"][:] = 0.0
            self.last_valve_max = 0.0

        return {
            "continuous_action": np.clip(
                np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0
            ).astype(np.float32),
            "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
        }


class V28Lookahead(V28Reactive):
    """12-step (1-hour) free-drift lookahead teacher with safe fallback to V28Reactive."""

    name = "v28_lookahead"

    LOOKAHEAD_STEPS = 12
    ERROR_TRUST_THRESHOLD_K = 0.12
    MAX_PRECOOL_SHIFT_K = 0.35
    MAX_PREHEAT_SHIFT_K = 0.15

    def reset(self) -> None:
        super().reset()
        self.lookahead_active_last_step = False
        self.last_forecast_error_k = float("inf")
        self.forecast_12_error = float("inf")
        self._pending_12_step_hindcasts: deque[dict[str, Any]] = deque(maxlen=16)

    def _lookahead_trusted(self, temp: np.ndarray, outside: np.ndarray) -> bool:
        if self.step_count < 24:
            return False
        if not (np.all(np.isfinite(temp)) and np.all(np.isfinite(outside))):
            return False
        if not np.isfinite(self.forecast_12_error):
            return False
        self.last_forecast_error_k = self.forecast_12_error
        return self.forecast_12_error <= self.ERROR_TRUST_THRESHOLD_K

    def _start_12_step_hindcast(self, temp: np.ndarray) -> None:
        if (
            self.slow_temperature is None
            or not np.all(np.isfinite(temp))
            or not np.all(np.isfinite(self.ref_theta))
            or not np.all(np.isfinite(self.ref_residual))
        ):
            return

        self._pending_12_step_hindcasts.append(
            {
                "predicted": temp.copy(),
                "theta": self.ref_theta.copy(),
                "residual": self.ref_residual.copy(),
                "elapsed": 0,
            }
        )

    def _advance_12_step_hindcasts(
        self,
        applied_action: dict[str, Any],
        observed: np.ndarray,
    ) -> None:
        pending: deque[dict[str, Any]] = deque(maxlen=16)
        for hindcast in self._pending_12_step_hindcasts:
            features = self._features(
                hindcast["predicted"],
                applied_action["outside"],
                applied_action["mode"],
                applied_action["slow"],
            )
            drift = (
                np.einsum("ij,ij->i", hindcast["theta"][:, :5], features)
                + hindcast["residual"]
            )
            gain = hindcast["theta"][:, 5] / 1000.0
            conductance = applied_action["conductance"]
            predicted = (
                hindcast["predicted"]
                + drift
                + gain
                * (conductance * applied_action["supply"] + applied_action["reheat"])
            ) / (1.0 + gain * conductance)
            hindcast["predicted"] = predicted
            hindcast["elapsed"] += 1

            if hindcast["elapsed"] == self.LOOKAHEAD_STEPS:
                error = float(np.mean(np.abs(observed - predicted)))
                if np.isfinite(error):
                    if np.isfinite(self.forecast_12_error):
                        self.forecast_12_error = (
                            0.8 * self.forecast_12_error + 0.2 * error
                        )
                    else:
                        self.forecast_12_error = error
                    self.last_forecast_error_k = self.forecast_12_error
                else:
                    self.forecast_12_error = float("inf")
                    self.last_forecast_error_k = float("inf")
            else:
                pending.append(hindcast)
        self._pending_12_step_hindcasts = pending

    def _learn(self, observed: np.ndarray) -> None:
        applied_action = (
            self.history[-2]
            if self.previous_observed is not None and len(self.history) > 1
            else None
        )
        if applied_action is not None:
            self._advance_12_step_hindcasts(applied_action, observed)
        super()._learn(observed)

    def _rollout_free_drift_12(
        self,
        temp: np.ndarray,
        outside: np.ndarray,
        hour: float,
        now: bool = True,
        soon: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure NumPy/Python 12-step rollout assuming HVAC is off."""
        t_sim = temp.copy()
        t_min = np.full_like(temp, np.inf)
        t_max = np.full_like(temp, -np.inf)
        for step in range(1, self.LOOKAHEAD_STEPS + 1):
            future_hour = (hour + step / 12.0) % 24.0
            mode_k = self.start_hour <= future_hour < self.end_hour
            drift_k = self._free_drift(t_sim, outside, mode_k, observer_mode=False)
            drift_k = np.where(np.isfinite(drift_k), np.clip(drift_k, -2.5, 2.5), 0.0)
            t_sim = np.clip(t_sim + drift_k, 250.0, 330.0)
            collect_step = mode_k
            if not now and soon:
                collect_step = future_hour >= self.start_hour and mode_k
            if collect_step:
                t_min = np.minimum(t_min, t_sim)
                t_max = np.maximum(t_max, t_sim)
        return t_sim, t_min, t_max

    def _band(
        self, obs: np.ndarray, temp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        low, high, now = super()._band(obs, temp)
        self.lookahead_active_last_step = False

        observed = self._zone_temperatures(obs)
        if self.history:
            self._start_12_step_hindcast(observed)

        soon = (
            bool(obs[self.comfort_soon_index] > 0.5)
            if self.comfort_soon_index is not None
            else now
        )
        if self.is_confirmed_empty or not (now or soon):
            return low, high, now

        outside_ahu = np.array(
            [
                self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
                for idx in self.outside_obs
            ]
        )
        outside = outside_ahu[self.zone_ahu]

        hour = self._hour(obs)
        _, t_min_12, t_max_12 = self._rollout_free_drift_12(
            temp, outside, hour, now=now, soon=soon
        )

        if not self._lookahead_trusted(temp, outside):
            # Safe fallback: keep exact V28Reactive comfort bounds.
            return low, high, now

        self.lookahead_active_last_step = True
        trust_weight = float(
            np.clip(
                1.0 - self.forecast_12_error / self.ERROR_TRUST_THRESHOLD_K,
                0.0,
                1.0,
            )
        )
        band_width = np.maximum(high - low, 0.0)

        overheat_risk = np.maximum(t_max_12 - (high - 0.15), 0.0)
        cool_outside = outside < temp - 2.0
        precool_shift = np.where(
            cool_outside,
            np.minimum(
                0.25 * band_width,
                trust_weight
                * np.clip(
                    0.35 * overheat_risk,
                    0.0,
                    self.MAX_PRECOOL_SHIFT_K,
                ),
            ),
            0.0,
        )
        high = np.maximum(low + 0.15, high - precool_shift)

        hour = self._hour(obs)
        rem = (self.start_hour - hour) % 24.0
        soon_preheat_window = bool(soon and 1e-6 < rem <= 1.0 + 1e-6)
        if (now or soon_preheat_window) and self.last_valve_max > 0.75:
            undercool_risk = np.maximum((low + 0.15) - t_min_12, 0.0)
            preheat_shift = np.minimum(
                0.25 * band_width,
                trust_weight
                * np.clip(
                    0.35 * undercool_risk,
                    0.0,
                    self.MAX_PREHEAT_SHIFT_K,
                ),
            )
            low = np.minimum(high - 0.15, low + preheat_shift)

        return low, high, now


class MultiTeacherOracle:
    """Causal selector between independent V28Reactive and V28Lookahead teachers."""

    name = "multi_teacher_oracle"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
    ) -> None:
        self.reactive = V28Reactive(building_meta_data, action_spec)
        self.lookahead = V28Lookahead(building_meta_data, action_spec)
        self.step_count = 0
        self.last_selected_teacher = "reactive"
        self.selection_counts = {"reactive": 0, "lookahead": 0}

    def _decoded_action_proxy(
        self,
        obs: np.ndarray,
        action: Mapping[str, np.ndarray],
        teacher: V28Reactive,
    ) -> tuple[float, float, float]:
        """Decode AHU actions to simple fan, reheat, and pressure proxies."""
        continuous = np.asarray(action["continuous_action"], dtype=float)
        discrete = np.asarray(action["discrete_action"], dtype=int)
        reheat_proxy = 0.0
        fan_proxy = 0.0

        for ahu_index, group in enumerate(teacher.groups):
            if not group.size:
                continue
            if ahu_index < len(discrete) and discrete[ahu_index] == 0:
                continue

            damper_limits = teacher._normalization_limits(
                "supply_air_damper_percentage_command", 0.0, 1.0
            )
            valve_limits = teacher._normalization_limits(
                "reheat_valve_percentage_command", 0.0, 1.0
            )
            for zone_index in group:
                damper = float(
                    teacher._decode_action(
                        continuous[teacher.damper_indices[zone_index]],
                        damper_limits,
                    )
                )
                valve = float(
                    teacher._decode_action(
                        continuous[teacher.valve_indices[zone_index]],
                        valve_limits,
                    )
                )
                fan_proxy += abs(damper)
                reheat_proxy += abs(valve)

        pressure_proxy = (
            float(np.mean(np.abs(continuous[teacher.pressure_indices])))
            if "discrete_action" in action and len(teacher.pressure_indices)
            else 0.0
        )
        return fan_proxy, reheat_proxy, pressure_proxy

    def _projected_action_cost(
        self,
        obs: np.ndarray,
        action: Mapping[str, np.ndarray],
        teacher: V28Reactive,
    ) -> float:
        """Estimate 12-step comfort, energy, and carbon proxy cost causally."""
        temp = np.asarray(teacher._zone_temperatures(obs), dtype=float)
        low, high, _ = ApexZeroRegretV28._band(teacher, obs, temp)
        outside_ahu = np.array(
            [
                teacher._temperature(
                    obs, index, "outside_air_temperature_sensor", 290.0
                )
                for index in teacher.outside_obs
            ]
        )
        outside = outside_ahu[teacher.zone_ahu]
        fan_proxy, reheat_proxy, pressure_proxy = self._decoded_action_proxy(
            obs, action, teacher
        )
        response = teacher.theta[:, 5] / 1000.0
        projected_temp = temp.copy()
        violation = 0.0
        hour = teacher._hour(obs)

        for _ in range(12):
            hour = (hour + 1.0 / 12.0) % 24.0
            occupied = teacher.start_hour <= hour < teacher.end_hour
            drift = teacher._free_drift(
                projected_temp, outside, occupied, observer_mode=False
            )
            drift = np.where(np.isfinite(drift), np.clip(drift, -2.5, 2.5), 0.0)
            action_lift = reheat_proxy * 0.001
            projected_temp = np.clip(
                (projected_temp + drift + response * action_lift)
                / (1.0 + response * fan_proxy * 1e-4),
                250.0,
                330.0,
            )
            violation += float(
                np.sum(
                    np.maximum(low - projected_temp, 0.0) ** 2
                    + np.maximum(projected_temp - high, 0.0) ** 2
                )
            )

        mean_violation = violation / 12.0
        mean_energy = (fan_proxy + reheat_proxy + pressure_proxy) / max(
            1.0, teacher.n_zones
        )
        carbon_proxy = mean_energy
        return float(0.60 * mean_violation + 0.20 * mean_energy + 0.20 * carbon_proxy)

    def select_teacher(
        self,
        obs: np.ndarray,
        act_reactive: Mapping[str, np.ndarray] | None = None,
        act_lookahead: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[str, float, float]:
        """Select Lookahead only when its projected cost is at least 3% lower."""
        if self.lookahead.is_confirmed_empty:
            return "reactive", 0.0, 0.0
        if not self.lookahead.lookahead_active_last_step:
            return "reactive", 0.0, 0.0
        if (
            self.lookahead.last_forecast_error_k
            > self.lookahead.ERROR_TRUST_THRESHOLD_K
        ):
            return "reactive", 0.0, 0.0
        if act_reactive is None or act_lookahead is None:
            return "lookahead", 0.0, 0.0

        reactive_cost = self._projected_action_cost(obs, act_reactive, self.reactive)
        lookahead_cost = self._projected_action_cost(obs, act_lookahead, self.lookahead)
        chosen = "lookahead" if lookahead_cost < reactive_cost * 0.97 else "reactive"
        return chosen, reactive_cost, lookahead_cost

    def get_action_with_info(
        self, obs: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Step both independent teachers and return selected action + causal diagnostics."""
        act_reactive = self.reactive.get_action(obs)
        act_lookahead = self.lookahead.get_action(obs)

        chosen_key, reactive_cost, lookahead_cost = self.select_teacher(
            obs,
            act_reactive=act_reactive,
            act_lookahead=act_lookahead,
        )
        self.last_selected_teacher = chosen_key
        self.selection_counts[chosen_key] += 1
        self.step_count += 1

        chosen_action = act_lookahead if chosen_key == "lookahead" else act_reactive
        winner = self.lookahead if chosen_key == "lookahead" else self.reactive
        loser = self.reactive if chosen_key == "lookahead" else self.lookahead
        if winner.history and loser.history:
            src_hist = winner.history[-1]
            loser.history[-1] = {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in src_hist.items()
            }
        info = {
            "selected_teacher": chosen_key,
            "lookahead_active": bool(self.lookahead.lookahead_active_last_step),
            "lookahead_error_k": float(self.lookahead.last_forecast_error_k),
            "reactive_action": act_reactive,
            "lookahead_action": act_lookahead,
            "reactive_projected_cost": float(reactive_cost),
            "lookahead_projected_cost": float(lookahead_cost),
        }
        return chosen_action, info

    def record_executed_action(
        self,
        obs: np.ndarray,
        action: Mapping[str, np.ndarray],
        *,
        from_teacher: bool,
    ) -> None:
        """Update the thermal history when a mixed rollout applies an action."""
        model = self.reactive
        continuous = action["continuous_action"]
        discrete = action["discrete_action"]
        valve_limits = model._normalization_limits(
            "reheat_valve_percentage_command", 0.0, 1.0
        )
        valves = np.clip(
            model._decode_action(continuous[model.valve_indices], valve_limits),
            0.0,
            1.0,
        )
        last_valve_max = float(valves.max(initial=0.0))
        for teacher in (self.reactive, self.lookahead):
            teacher.last_valve_max = last_valve_max
        if from_teacher:
            return  # get_action_with_info already recorded the selected teacher.

        # Reconstruct the inputs to V28's thermal proxy from the student command.
        # Keep the pre-transition weather, mode and slow temperature in each history.
        outside = model.history[-1]["outside"]
        temperatures = model._zone_temperatures(obs)
        max_flow = np.full(model.n_zones, 2.0)
        valid = model.zone_flow_obs >= 0
        observed_flow = obs[model.zone_flow_obs[valid]]
        max_flow[valid] = np.where(
            np.isfinite(observed_flow) & (observed_flow > 0.0), observed_flow, 2.0
        )
        max_flow = np.clip(max_flow, 0.01, 100.0)
        damper_limits = model._normalization_limits(
            "supply_air_damper_percentage_command", 0.0, 1.0
        )
        dampers = np.clip(
            model._decode_action(continuous[model.damper_indices], damper_limits),
            model.MIN_DAMPER,
            1.0,
        )
        supply = outside.copy()
        conductance = np.zeros(model.n_zones)
        for i, (ahu_id, group) in enumerate(zip(model.ahu_ids, model.groups)):
            if not group.size or not discrete[i]:
                continue
            sat = model._decode_action(
                continuous[model.temp_indices[i]],
                model._normalization_limits(
                    f"{ahu_id}_supply_air_temperature_setpoint", 285.0, 305.0
                ),
            )
            pressure = model._decode_action(
                continuous[model.pressure_indices[i]],
                model._normalization_limits(
                    f"{ahu_id}_supply_air_static_pressure_setpoint",
                    0.0,
                    model.DESIGN_PRESSURE,
                ),
            )
            recirc = model._decode_action(
                continuous[model.recirculation_indices[i]],
                model._normalization_limits(
                    f"{ahu_id}_recirculation_percentage_command", 0.0, 1.0
                ),
            )
            recirc = np.clip(recirc, 0.0, model.MAX_RECIRCULATION)
            inside = np.average(temperatures[group], weights=model.zone_area[group])
            supply[group] = min(
                float(sat), recirc * inside + (1.0 - recirc) * outside[group[0]]
            )
            pressure = np.clip(pressure, model.MIN_PRESSURE, model.DESIGN_PRESSURE)
            conductance[group] = (
                model.AIR_CAPACITY
                * max_flow[group]
                * dampers[group]
                * np.sqrt(pressure / model.DESIGN_PRESSURE)
            )

        reheat = np.zeros(model.n_zones)
        if (
            len(discrete) > model.num_ahus
            and discrete[-1]
            and len(model.pressure_indices) > model.num_ahus
        ):
            pressure = model._decode_action(
                continuous[model.pressure_indices[-1]],
                model._normalization_limits(
                    "differential_pressure_setpoint", 0.0, 20.0
                ),
            )
            water = model._temperature(
                obs, model.water_sensor, "supply_water_temperature_sensor", 340.0
            )
            reheat = np.minimum(
                model.WATER_VALVE_CAPACITY
                * np.sqrt(np.clip(pressure, 0.0, 20.0))
                * valves
                * np.maximum(water - supply, 0.0),
                conductance * np.maximum(model.MAX_DISCHARGE_K - supply, 0.0),
            )
        for teacher in (self.reactive, self.lookahead):
            teacher.history[-1].update(
                conductance=conductance.copy(),
                supply=supply.copy(),
                reheat=reheat.copy(),
            )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action, _ = self.get_action_with_info(obs)
        return action
