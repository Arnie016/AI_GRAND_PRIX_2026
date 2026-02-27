#!/usr/bin/env python3
"""Minimal autonomous control-loop template for AI Grand Prix virtual qualifiers.

This file is intentionally lightweight and dependency-free.
Replace `MockAPI` with the official simulator API adapter when available.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Optional, Protocol


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class TelemetryFrame:
    t_ns: int
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    orientation_rpy: tuple[float, float, float]


@dataclass
class CameraFrame:
    t_ns: int
    image: Any
    width: int
    height: int


@dataclass
class ControlCommand:
    throttle: float
    roll: float
    pitch: float
    yaw: float


@dataclass
class GateObservation:
    cx: float
    cy: float
    confidence: float


@dataclass
class TrackedGate:
    cx: float
    cy: float
    confidence: float
    visible: bool
    last_seen_ns: int


@dataclass
class EstimatedState:
    t_ns: int
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    orientation_rpy: tuple[float, float, float]


@dataclass
class GuidanceTarget:
    yaw_error: float
    altitude_error: float
    speed_target: float


@dataclass
class AttitudeTarget:
    roll_target: float
    pitch_target: float
    yaw_rate_target: float
    throttle_target: float


class PID:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        output_limits: tuple[float, float],
        integrator_limits: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits
        self.integrator_limits = integrator_limits
        self.integral = 0.0
        self.prev_error: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            dt = 1e-3

        self.integral += error * dt
        self.integral = clamp(self.integral, *self.integrator_limits)

        derivative = 0.0 if self.prev_error is None else (error - self.prev_error) / dt
        self.prev_error = error

        out = self.kp * error + self.ki * self.integral + self.kd * derivative
        return clamp(out, *self.output_limits)


class TimeAligner:
    def __init__(self, max_skew_ms: int = 25) -> None:
        self.max_skew_ns = max_skew_ms * 1_000_000
        self.camera_q: Deque[CameraFrame] = deque(maxlen=12)
        self.telemetry_q: Deque[TelemetryFrame] = deque(maxlen=120)

    def push_camera(self, frame: CameraFrame) -> None:
        self.camera_q.append(frame)

    def push_telemetry(self, frame: TelemetryFrame) -> None:
        self.telemetry_q.append(frame)

    def pop_aligned(self) -> Optional[tuple[CameraFrame, TelemetryFrame]]:
        if not self.camera_q or not self.telemetry_q:
            return None

        cam = self.camera_q[0]

        # Drop stale telemetry that can never align with this camera frame.
        while self.telemetry_q and self.telemetry_q[0].t_ns < cam.t_ns - self.max_skew_ns:
            self.telemetry_q.popleft()

        if not self.telemetry_q:
            return None

        best_idx = -1
        best_err = 1 << 62
        for i, telem in enumerate(self.telemetry_q):
            err = abs(telem.t_ns - cam.t_ns)
            if err < best_err:
                best_err = err
                best_idx = i
            # Queues are time-ordered; once error starts increasing after the minimum,
            # we can stop scanning.
            if telem.t_ns > cam.t_ns and err > best_err:
                break

        if best_idx < 0 or best_err > self.max_skew_ns:
            # Camera frame is currently unmatchable, drop it to prevent deadlock.
            self.camera_q.popleft()
            return None

        matched_cam = self.camera_q.popleft()
        for _ in range(best_idx):
            self.telemetry_q.popleft()
        matched_telem = self.telemetry_q.popleft()
        return matched_cam, matched_telem


class PerceptionModule:
    """Monocular gate detection stub.

    Production path:
    - Run lightweight CNN detector for gate center/confidence.
    - Optional VQ1 fallback: color/shape thresholding for highlighted gates.
    """

    def detect_gate(self, frame: CameraFrame) -> Optional[GateObservation]:
        # Mock path for local testing without cv/model dependencies.
        if isinstance(frame.image, dict) and "gate" in frame.image:
            cx, cy = frame.image["gate"]
            return GateObservation(cx=float(cx), cy=float(cy), confidence=0.95)

        # TODO: replace with real model inference and VQ1 fallback logic.
        return None


class GateTracker:
    def __init__(self, alpha: float = 0.35, max_lost_ticks: int = 18) -> None:
        self.alpha = alpha
        self.max_lost_ticks = max_lost_ticks
        self.track: Optional[TrackedGate] = None
        self.lost_ticks = 0

    def update(self, obs: Optional[GateObservation], t_ns: int) -> Optional[TrackedGate]:
        if obs is not None:
            if self.track is None:
                self.track = TrackedGate(obs.cx, obs.cy, obs.confidence, True, t_ns)
            else:
                a = self.alpha
                self.track.cx = (1.0 - a) * self.track.cx + a * obs.cx
                self.track.cy = (1.0 - a) * self.track.cy + a * obs.cy
                self.track.confidence = clamp(
                    (1.0 - a) * self.track.confidence + a * obs.confidence,
                    0.0,
                    1.0,
                )
                self.track.visible = True
                self.track.last_seen_ns = t_ns
            self.lost_ticks = 0
            return self.track

        if self.track is None:
            return None

        self.lost_ticks += 1
        self.track.visible = False
        self.track.confidence *= 0.92
        if self.lost_ticks > self.max_lost_ticks or self.track.confidence < 0.05:
            self.track = None
            return None
        return self.track


class StateEstimator:
    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha
        self.state: Optional[EstimatedState] = None

    def update(self, telem: TelemetryFrame) -> EstimatedState:
        if self.state is None:
            self.state = EstimatedState(
                t_ns=telem.t_ns,
                position_xyz=telem.position_xyz,
                velocity_xyz=telem.velocity_xyz,
                orientation_rpy=telem.orientation_rpy,
            )
            return self.state

        a = self.alpha
        self.state.t_ns = telem.t_ns
        self.state.position_xyz = self._smooth_tuple(self.state.position_xyz, telem.position_xyz, a)
        self.state.velocity_xyz = self._smooth_tuple(self.state.velocity_xyz, telem.velocity_xyz, a)
        self.state.orientation_rpy = self._smooth_tuple(self.state.orientation_rpy, telem.orientation_rpy, a)
        return self.state

    @staticmethod
    def _smooth_tuple(prev: tuple[float, float, float], cur: tuple[float, float, float], a: float) -> tuple[float, float, float]:
        return (
            (1.0 - a) * prev[0] + a * cur[0],
            (1.0 - a) * prev[1] + a * cur[1],
            (1.0 - a) * prev[2] + a * cur[2],
        )


class GuidanceLaw:
    def __init__(self, max_yaw_error: float = 0.7, max_alt_error: float = 1.0, base_speed: float = 5.0) -> None:
        self.max_yaw_error = max_yaw_error
        self.max_alt_error = max_alt_error
        self.base_speed = base_speed

    def compute(self, track: Optional[TrackedGate], state: EstimatedState) -> Optional[GuidanceTarget]:
        del state  # Reserved for richer guidance logic.

        if track is None:
            return None

        yaw_error = clamp((track.cx - 0.5) * 2.0, -1.0, 1.0) * self.max_yaw_error
        alt_error = clamp((0.5 - track.cy) * 2.0, -1.0, 1.0) * self.max_alt_error
        speed_target = self.base_speed * (0.4 + 0.6 * track.confidence)
        return GuidanceTarget(yaw_error=yaw_error, altitude_error=alt_error, speed_target=speed_target)


class LocalPlanner:
    def __init__(self, max_roll: float = 0.45, max_pitch: float = 0.35, hover_throttle: float = 0.55) -> None:
        self.max_roll = max_roll
        self.max_pitch = max_pitch
        self.hover_throttle = hover_throttle

    def plan(self, target: Optional[GuidanceTarget], state: EstimatedState) -> AttitudeTarget:
        if target is None:
            return AttitudeTarget(roll_target=0.0, pitch_target=0.0, yaw_rate_target=0.0, throttle_target=self.hover_throttle)

        vx, vy, vz = state.velocity_xyz
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        speed_error = target.speed_target - speed

        roll_target = clamp(0.9 * target.yaw_error, -self.max_roll, self.max_roll)
        pitch_target = clamp(0.06 * speed_error, -self.max_pitch, self.max_pitch)
        yaw_rate_target = clamp(1.4 * target.yaw_error, -1.0, 1.0)
        throttle_target = clamp(self.hover_throttle + 0.12 * target.altitude_error, 0.0, 1.0)

        return AttitudeTarget(
            roll_target=roll_target,
            pitch_target=pitch_target,
            yaw_rate_target=yaw_rate_target,
            throttle_target=throttle_target,
        )


class CascadedController:
    def __init__(self) -> None:
        self.roll_pid = PID(3.2, 0.4, 0.08, output_limits=(-1.0, 1.0), integrator_limits=(-0.4, 0.4))
        self.pitch_pid = PID(3.2, 0.4, 0.08, output_limits=(-1.0, 1.0), integrator_limits=(-0.4, 0.4))
        self.yaw_pid = PID(1.2, 0.1, 0.03, output_limits=(-1.0, 1.0), integrator_limits=(-0.3, 0.3))
        self.throttle_pid = PID(1.1, 0.3, 0.02, output_limits=(0.0, 1.0), integrator_limits=(-0.2, 0.2))

    def step(self, setpoint: AttitudeTarget, state: EstimatedState, dt: float) -> ControlCommand:
        roll_err = setpoint.roll_target - state.orientation_rpy[0]
        pitch_err = setpoint.pitch_target - state.orientation_rpy[1]
        yaw_rate_err = setpoint.yaw_rate_target - state.orientation_rpy[2]

        roll = self.roll_pid.update(roll_err, dt)
        pitch = self.pitch_pid.update(pitch_err, dt)
        yaw = self.yaw_pid.update(yaw_rate_err, dt)

        # In a real stack this should use vertical velocity/altitude loop, not raw orientation.
        throttle = self.throttle_pid.update(setpoint.throttle_target - 0.0, dt)

        return ControlCommand(throttle=throttle, roll=roll, pitch=pitch, yaw=yaw)


class RecoveryManager:
    def __init__(self) -> None:
        self.phase = 0.0

    def search_command(self) -> ControlCommand:
        self.phase += 0.15
        yaw = 0.45 * math.sin(self.phase)
        return ControlCommand(throttle=0.52, roll=0.0, pitch=-0.05, yaw=yaw)


class SafetyGuard:
    def __init__(self, max_step: float = 0.12) -> None:
        self.prev = ControlCommand(throttle=0.5, roll=0.0, pitch=0.0, yaw=0.0)
        self.max_step = max_step

    def sanitize(self, cmd: ControlCommand) -> ControlCommand:
        safe = ControlCommand(
            throttle=self._clean_number(cmd.throttle, 0.5),
            roll=self._clean_number(cmd.roll, 0.0),
            pitch=self._clean_number(cmd.pitch, 0.0),
            yaw=self._clean_number(cmd.yaw, 0.0),
        )

        safe.throttle = clamp(safe.throttle, 0.0, 1.0)
        safe.roll = clamp(safe.roll, -1.0, 1.0)
        safe.pitch = clamp(safe.pitch, -1.0, 1.0)
        safe.yaw = clamp(safe.yaw, -1.0, 1.0)

        # Simple slew-rate limiting.
        safe.throttle = self.prev.throttle + clamp(safe.throttle - self.prev.throttle, -self.max_step, self.max_step)
        safe.roll = self.prev.roll + clamp(safe.roll - self.prev.roll, -self.max_step, self.max_step)
        safe.pitch = self.prev.pitch + clamp(safe.pitch - self.prev.pitch, -self.max_step, self.max_step)
        safe.yaw = self.prev.yaw + clamp(safe.yaw - self.prev.yaw, -self.max_step, self.max_step)

        self.prev = safe
        return safe

    @staticmethod
    def _clean_number(value: float, fallback: float) -> float:
        return value if math.isfinite(value) else fallback


class ReplayLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w", encoding="utf-8")

    def log(
        self,
        tick_ns: int,
        mode: str,
        camera: CameraFrame,
        telemetry: TelemetryFrame,
        state: EstimatedState,
        track: Optional[TrackedGate],
        guidance: Optional[GuidanceTarget],
        setpoint: AttitudeTarget,
        command: ControlCommand,
    ) -> None:
        record = {
            "tick_ns": tick_ns,
            "mode": mode,
            "camera": asdict(camera),
            "telemetry": asdict(telemetry),
            "state": asdict(state),
            "track": asdict(track) if track is not None else None,
            "guidance": asdict(guidance) if guidance is not None else None,
            "setpoint": asdict(setpoint),
            "command": asdict(command),
        }
        self.fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.fh.close()


class DroneAPI(Protocol):
    def poll_camera(self) -> Optional[CameraFrame]:
        ...

    def poll_telemetry(self) -> Optional[TelemetryFrame]:
        ...

    def send_command(self, command: ControlCommand) -> None:
        ...


class MockAPI:
    """Tiny simulator-free source for quick smoke tests."""

    def __init__(self, camera_hz: float = 30.0, telemetry_hz: float = 120.0) -> None:
        self.camera_period_ns = int(1e9 / camera_hz)
        self.telemetry_period_ns = int(1e9 / telemetry_hz)
        now = time.monotonic_ns()
        self.next_cam_ns = now
        self.next_telem_ns = now
        self.ticks = 0
        self.last_cmd = ControlCommand(0.5, 0.0, 0.0, 0.0)

    def poll_camera(self) -> Optional[CameraFrame]:
        now = time.monotonic_ns()
        if now < self.next_cam_ns:
            return None
        self.next_cam_ns += self.camera_period_ns
        self.ticks += 1

        cx = 0.5 + 0.25 * math.sin(self.ticks * 0.06)
        cy = 0.5 + 0.08 * math.cos(self.ticks * 0.04)
        return CameraFrame(t_ns=now, image={"gate": (cx, cy)}, width=640, height=480)

    def poll_telemetry(self) -> Optional[TelemetryFrame]:
        now = time.monotonic_ns()
        if now < self.next_telem_ns:
            return None
        self.next_telem_ns += self.telemetry_period_ns

        # Minimal synthetic state; replace with real simulator telemetry.
        yaw = 0.2 * math.sin(self.ticks * 0.03)
        return TelemetryFrame(
            t_ns=now,
            position_xyz=(0.0, 0.0, 1.5),
            velocity_xyz=(3.0, 0.0, 0.0),
            orientation_rpy=(0.0, 0.0, yaw),
        )

    def send_command(self, command: ControlCommand) -> None:
        self.last_cmd = command


class AutonomyAgent:
    def __init__(self, api: DroneAPI, hz: float, max_skew_ms: int, log_path: Path) -> None:
        self.api = api
        self.period_ns = int(1e9 / hz)

        self.aligner = TimeAligner(max_skew_ms=max_skew_ms)
        self.perception = PerceptionModule()
        self.tracker = GateTracker()
        self.estimator = StateEstimator()
        self.guidance = GuidanceLaw()
        self.planner = LocalPlanner()
        self.controller = CascadedController()
        self.recovery = RecoveryManager()
        self.guard = SafetyGuard()
        self.logger = ReplayLogger(log_path)

        self.last_step_ns: Optional[int] = None

    def _poll_inputs(self) -> None:
        cam = self.api.poll_camera()
        if cam is not None:
            self.aligner.push_camera(cam)

        telem = self.api.poll_telemetry()
        if telem is not None:
            self.aligner.push_telemetry(telem)

    def _step(self, camera: CameraFrame, telem: TelemetryFrame) -> None:
        state = self.estimator.update(telem)
        obs = self.perception.detect_gate(camera)
        track = self.tracker.update(obs, telem.t_ns)
        guidance = self.guidance.compute(track, state)
        setpoint = self.planner.plan(guidance, state)

        now_ns = time.monotonic_ns()
        if self.last_step_ns is None:
            dt = self.period_ns / 1e9
        else:
            dt = max((now_ns - self.last_step_ns) / 1e9, 1e-3)
        self.last_step_ns = now_ns

        if track is None:
            raw = self.recovery.search_command()
            mode = "recovery"
        else:
            raw = self.controller.step(setpoint, state, dt)
            mode = "track"

        safe = self.guard.sanitize(raw)
        self.api.send_command(safe)
        self.logger.log(
            tick_ns=now_ns,
            mode=mode,
            camera=camera,
            telemetry=telem,
            state=state,
            track=track,
            guidance=guidance,
            setpoint=setpoint,
            command=safe,
        )

    def run(self, duration_s: float) -> None:
        start = time.monotonic_ns()
        next_loop = start

        while True:
            now = time.monotonic_ns()
            if now - start >= int(duration_s * 1e9):
                break

            self._poll_inputs()
            packet = self.aligner.pop_aligned()
            if packet is not None:
                camera, telem = packet
                self._step(camera, telem)

            next_loop += self.period_ns
            sleep_ns = next_loop - time.monotonic_ns()
            if sleep_ns > 0:
                time.sleep(sleep_ns / 1e9)
            else:
                # If we overrun, avoid accumulating drift.
                next_loop = time.monotonic_ns()

        self.logger.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal AI Grand Prix autonomy template")
    parser.add_argument("--hz", type=float, default=60.0, help="Control loop frequency")
    parser.add_argument("--duration", type=float, default=15.0, help="Runtime in seconds")
    parser.add_argument("--max-skew-ms", type=int, default=25, help="Max camera/telemetry timestamp skew")
    parser.add_argument("--log", type=Path, default=Path("logs/replay.jsonl"), help="Output log path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    api = MockAPI()
    agent = AutonomyAgent(api=api, hz=args.hz, max_skew_ms=args.max_skew_ms, log_path=args.log)
    agent.run(duration_s=args.duration)

    print(f"Run complete. Log written to: {args.log}")


if __name__ == "__main__":
    main()
