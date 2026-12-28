"""Cell configuration, transports, ownership and stop/settle/home for T4 code.

This module is the only place that knows how to reach the shared T1 robot
server and T2 camera publishers. It never does so on import. Live clients are
constructed only by :func:`build_live_clients`, which requires a fully bound,
validated configuration *and* ``confirm_hardware=True``. CPU/simulation mode
uses the in-memory fakes below and never binds or connects a socket.

Donor conventions mirrored here (active producer ``src/comms/robot_node.py``,
identical wire methods to SEA-VLA; ``src/robots/ur.py``;
``scripts/run_stage_b_pre_collection.py``):

* ``get_observations_at(t)`` returns the nearest 200 Hz buffer sample with its
  own ``obs_timestamp`` and ``obs_lookup_drift_ms``. The requested lookup time
  is never relabelled as the measured state time.
* OpenPI/servoJ control is released with ``servo_stop``; joystick speedL is
  cleared with ``speed_stop``; a hard abort calls the full stop stack
  (``speed_stop`` + ``stop_linear`` + ``servo_stop``). A hard abort never homes.
* ``move_linear`` / ``move_joints`` are synchronous primitives; there is no
  instantaneous preemption of a blocking primitive. A faulted or timed-out
  primitive leaves the motion state *unknown*: a bounded ``stop_linear`` is
  attempted, the stop result is not ``ok``, and HOME is blocked.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import select
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .geometry import (
    COMPONENTS,
    ComponentAxisMap,
    FixedTcpTransform,
    GeometryError,
    RegionSpec,
    WorkspaceBounds,
    ee_pos_quat_to_pose6,
    fk_flange,
    fk_tcp_pose6,
    matrix_to_pose6,
    pose6_to_ee_pos_quat,
    pose6_to_matrix,
)

UNBOUND_MARKERS: tuple[Any, ...] = (None, "", "UNBOUND", "REQUIRED_PER_COMPONENT")
CELL_SCHEMA = "cell.v1"
TRANSFORM_SCHEMA = "fixed_tcp_transform.v1"
FUTURE_TOLERANCE_S = 0.05


class UnboundConfigError(ValueError):
    """Configuration has unbound or invalid fields. Raised before any client exists."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("unbound/invalid configuration:\n  - " + "\n  - ".join(self.problems))


class HardwareConfirmationRequired(RuntimeError):
    """Live mode requested without an explicit operator hardware confirmation."""


class HardAbortRequested(RuntimeError):
    """Operator pressed ``q`` while another owner held motion. Caller must hard-abort."""


class CellFault(RuntimeError):
    """A shared service (robot, camera, policy) failed. Never silently suppressed."""


def is_unbound(value: Any) -> bool:
    if isinstance(value, (list, dict)):
        return False
    return any(value is m or value == m for m in UNBOUND_MARKERS)


# ---------------------------------------------------------------------------
# Configuration model
# ---------------------------------------------------------------------------


@dataclass
class SettleConfig:
    dq_threshold_rad: float = 2e-3
    window_samples: int = 3
    min_duration_s: float = 0.1
    timeout_s: float = 3.0
    poll_s: float = 0.05

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SettleConfig":
        d = d or {}
        return cls(
            dq_threshold_rad=float(d.get("dq_threshold_rad", 2e-3)),
            window_samples=int(d.get("window_samples", 3)),
            min_duration_s=float(d.get("min_duration_s", 0.1)),
            timeout_s=float(d.get("timeout_s", 3.0)),
            poll_s=float(d.get("poll_s", 0.05)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dq_threshold_rad": self.dq_threshold_rad,
            "window_samples": self.window_samples,
            "min_duration_s": self.min_duration_s,
            "timeout_s": self.timeout_s,
            "poll_s": self.poll_s,
        }


@dataclass
class MotionConfig:
    linear_speed: float = 0.05
    linear_accel: float = 0.2
    joint_speed: float = 0.5
    joint_accel: float = 0.3
    primitive_timeout_s: float = 20.0
    stale_max_age_s: float = 0.5
    fresh_obs_max_wait_s: float = 0.5
    settle: SettleConfig = field(default_factory=SettleConfig)
    blend_radius_m: float = 0.0  # > 0: a multi-leg move is one blended moveL path (0 = one stop per leg)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "MotionConfig":
        d = d or {}
        return cls(
            linear_speed=float(d.get("linear_speed", 0.05)),
            linear_accel=float(d.get("linear_accel", 0.2)),
            joint_speed=float(d.get("joint_speed", 0.5)),
            joint_accel=float(d.get("joint_accel", 0.3)),
            primitive_timeout_s=float(d.get("primitive_timeout_s", 20.0)),
            stale_max_age_s=float(d.get("stale_max_age_s", 0.5)),
            fresh_obs_max_wait_s=float(d.get("fresh_obs_max_wait_s", 0.5)),
            settle=SettleConfig.from_dict(d.get("settle")),
            blend_radius_m=float(d.get("blend_radius_m", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "linear_speed": self.linear_speed,
            "linear_accel": self.linear_accel,
            "joint_speed": self.joint_speed,
            "joint_accel": self.joint_accel,
            "primitive_timeout_s": self.primitive_timeout_s,
            "stale_max_age_s": self.stale_max_age_s,
            "fresh_obs_max_wait_s": self.fresh_obs_max_wait_s,
            "settle": self.settle.to_dict(),
            "blend_radius_m": self.blend_radius_m,
        }


@dataclass
class ComponentProfile:
    """Per-component cell bindings. Raw dict kept for snapshotting."""

    component: str
    raw: dict[str, Any]

    def problems(self, prefix: str, require_reference: bool) -> list[str]:
        p: list[str] = []
        r = self.raw
        if is_unbound(r.get("target_instance_id")):
            p.append(f"{prefix}.target_instance_id unbound")
        if require_reference and is_unbound(r.get("reference_path")):
            p.append(f"{prefix}.reference_path unbound")
        try:
            ComponentAxisMap.from_dict(r.get("axis_map") or {})
        except GeometryError as exc:
            p.append(f"{prefix}.axis_map: {exc}")
        try:
            RegionSpec.from_dict(r.get("region") or {})
        except GeometryError as exc:
            p.append(f"{prefix}.region: {exc}")
        crop = r.get("crop") or {}
        center = crop.get("center_px")
        side = crop.get("side_px")
        if is_unbound(center) or not (isinstance(center, list) and len(center) == 2):
            p.append(f"{prefix}.crop.center_px unbound")
        if is_unbound(side) or not (isinstance(side, (int, float)) and side >= 256):
            p.append(f"{prefix}.crop.side_px unbound or < 256 (no upscaled detail allowed)")
        grip = r.get("gripper") or {}
        g = grip.get("capture_raw")
        if is_unbound(g) or not (isinstance(g, (int, float)) and 0 <= g <= 255):
            p.append(f"{prefix}.gripper.capture_raw unbound or outside 0..255")
        return p

    def axis_map(self) -> ComponentAxisMap:
        return ComponentAxisMap.from_dict(self.raw["axis_map"])

    def region(self) -> RegionSpec:
        return RegionSpec.from_dict(self.raw["region"])

    @property
    def target_instance_id(self) -> str:
        return str(self.raw.get("target_instance_id"))

    @property
    def reference_path(self) -> str | None:
        v = self.raw.get("reference_path")
        return None if is_unbound(v) else str(v)

    @property
    def crop(self) -> dict[str, Any]:
        return dict(self.raw.get("crop") or {})

    @property
    def gripper_capture_raw(self) -> int:
        return int(self.raw["gripper"]["capture_raw"])

    @property
    def gripper_speed(self) -> int:
        return int((self.raw.get("gripper") or {}).get("speed", 255))

    @property
    def path_constraints(self) -> dict[str, Any]:
        """The stated qualitative path facts plus separately named, separately
        bound frames/axes (approach, escape, low-zone height, lateral limits).
        Absent or UNBOUND values stay absent; nothing here is defaulted."""
        return dict(self.raw.get("path_constraints") or {})


def load_transform_file(path: str | os.PathLike[str]) -> FixedTcpTransform:
    p = Path(path)
    if not p.exists():
        raise GeometryError(f"tcp_transform.path not found: {p}")
    raw = json.loads(p.read_text())
    if raw.get("schema_version") != TRANSFORM_SCHEMA:
        raise GeometryError(f"tcp transform file schema must be {TRANSFORM_SCHEMA!r}")
    return FixedTcpTransform.from_dict(raw)


@dataclass
class CellConfig:
    raw: dict[str, Any]
    path: str = ""

    # --- accessors -------------------------------------------------------
    @property
    def cell_id(self) -> str:
        return str(self.raw.get("cell_id"))

    @property
    def board_id(self) -> str:
        return str(self.raw.get("board_id"))

    @property
    def source_config_id(self) -> str | None:
        """Placement/configuration of the source board (donor ``config_id`` naming).
        Required by the v2 config-based collection and expert modes; optional for A."""
        v = self.raw.get("source_config_id")
        return None if is_unbound(v) else str(v)

    def anchor_return_tolerance_rad(self) -> float:
        """Engineering return-consistency tolerance (max |q - q_anchor| per joint).

        Distinct from any task/readiness tolerance. There is no default: the v2
        session refuses trials until it is bound, for HOME as well as custom anchors.
        """
        t = (self.raw.get("anchor_return_tolerance") or {}).get("joint_max_abs_rad")
        if is_unbound(t) or isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
            raise UnboundConfigError(["anchor_return_tolerance.joint_max_abs_rad unbound (engineering return tolerance, not a task tolerance; bind it before session trials)"])
        return float(t)

    def anchor_reset_route(self) -> dict[str, Any]:
        """Operator-bound custom-anchor return route parameters (may be UNBOUND)."""
        return dict(self.raw.get("anchor_reset_route") or {})

    @property
    def donor_root(self) -> str:
        return str(self.raw.get("donor_root"))

    @property
    def robot(self) -> dict[str, Any]:
        return dict(self.raw.get("robot") or {})

    @property
    def cameras(self) -> dict[str, Any]:
        return dict(self.raw.get("cameras") or {})

    @property
    def native_image_size(self) -> tuple[int, int]:
        n = (self.raw.get("cameras") or {}).get("native") or {}
        return int(n.get("width", 0)), int(n.get("height", 0))

    @property
    def home_joints_rad(self) -> list[float]:
        return [float(v) for v in self.raw["home"]["joints_rad"]]

    @property
    def home_gripper_pos(self) -> int:
        return int(self.raw["home"]["gripper_pos"])

    def tcp_transform(self) -> FixedTcpTransform:
        """Inline values or a ``path`` to a transform file written by ``capture bind-tcp``.
        There is no default: an unbound transform is a validation failure."""
        t = self.raw.get("tcp_transform") or {}
        if not is_unbound(t.get("path")):
            base = Path(self.path).parent if self.path else Path(".")
            p = Path(t["path"])
            if not p.is_absolute():
                p = (base / p) if (base / p).exists() else p
            return load_transform_file(p)
        return FixedTcpTransform.from_dict(t)

    def workspace(self) -> WorkspaceBounds:
        return WorkspaceBounds.from_dict(self.raw.get("workspace_bounds") or {})

    def motion(self) -> MotionConfig:
        return MotionConfig.from_dict(self.raw.get("motion"))

    def component(self, name: str) -> ComponentProfile:
        comps = self.raw.get("components") or {}
        if name not in comps:
            raise UnboundConfigError([f"components.{name} missing from cell config"])
        return ComponentProfile(component=name, raw=dict(comps[name]))

    def joystick_paths(self) -> dict[str, str]:
        j = self.raw.get("joystick") or {}
        problems = [f"joystick.{k} unbound" for k in ("donor_root", "default_button_map", "correction_button_map") if is_unbound(j.get(k))]
        if problems:
            raise UnboundConfigError(problems)
        missing = [k for k in ("default_button_map", "correction_button_map") if not Path(j[k]).exists()]
        if missing or not Path(j["donor_root"]).exists():
            raise UnboundConfigError([f"joystick path does not exist: {k}={j.get(k)}" for k in (missing or ["donor_root"])])
        return {k: str(j[k]) for k in ("donor_root", "default_button_map", "correction_button_map")}

    # --- validation ------------------------------------------------------
    def problems(self, components: Iterable[str], require_reference: bool = False, require_transform: bool = True) -> list[str]:
        p: list[str] = []
        r = self.raw
        if r.get("schema_version") != CELL_SCHEMA:
            p.append(f"schema_version must be {CELL_SCHEMA!r}")
        for key in ("cell_id", "board_id", "donor_root"):
            if is_unbound(r.get(key)):
                p.append(f"{key} unbound")
        robot = r.get("robot") or {}
        for key in ("host", "port", "obs_port"):
            if is_unbound(robot.get(key)):
                p.append(f"robot.{key} unbound")
        cams = r.get("cameras") or {}
        for cam in ("wrist", "base"):
            c = cams.get(cam) or {}
            for key in ("host", "port"):
                if is_unbound(c.get(key)):
                    p.append(f"cameras.{cam}.{key} unbound")
        native = cams.get("native") or {}
        if is_unbound(native.get("width")) or is_unbound(native.get("height")):
            p.append("cameras.native.width/height unbound")
        home = r.get("home") or {}
        j = home.get("joints_rad")
        if is_unbound(j) or not (isinstance(j, list) and len(j) == 6 and all(isinstance(v, (int, float)) for v in j)):
            p.append("home.joints_rad unbound or not 6 numbers")
        if is_unbound(home.get("gripper_pos")):
            p.append("home.gripper_pos unbound")
        if is_unbound(home.get("source")):
            p.append("home.source unbound (state where the home pose came from)")
        if require_transform:
            try:
                self.tcp_transform()
            except GeometryError as exc:
                p.append(f"tcp_transform: {exc} (bind it with `capture bind-tcp` or paste the accepted repaired transform)")
        try:
            self.workspace()
        except GeometryError as exc:
            p.append(f"workspace_bounds: {exc}")
        motion = r.get("motion") or {}
        for key in ("linear_speed", "linear_accel", "primitive_timeout_s"):
            v = motion.get(key)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                p.append(f"motion.{key} must be a positive number")
        comps = r.get("components") or {}
        for name in components:
            if name not in COMPONENTS:
                p.append(f"unknown component {name!r}")
                continue
            if name not in comps:
                p.append(f"components.{name} missing")
                continue
            p.extend(ComponentProfile(name, dict(comps[name])).problems(f"components.{name}", require_reference))
        return p

    def validate(self, components: Iterable[str], require_reference: bool = False, require_transform: bool = True) -> None:
        problems = self.problems(components, require_reference, require_transform)
        if problems:
            raise UnboundConfigError(problems)


def load_cell_config(path: str | os.PathLike[str]) -> CellConfig:
    p = Path(path)
    try:
        raw = json.loads(p.read_text())
    except FileNotFoundError as exc:
        raise UnboundConfigError([f"cell config not found: {p}"]) from exc
    except json.JSONDecodeError as exc:
        raise UnboundConfigError([f"cell config is not valid JSON: {exc}"]) from exc
    if not isinstance(raw, dict):
        raise UnboundConfigError(["cell config must be a JSON object"])
    return CellConfig(raw=raw, path=str(p))


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------


class Journal:
    """Append-only JSONL event log, fsynced per event so interrupted runs keep evidence."""

    def __init__(self, path: str | os.PathLike[str], clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self.events: list[dict[str, Any]] = []

    def write(self, event: str, **payload: Any) -> dict[str, Any]:
        rec = {"ts": float(self._clock()), "event": event, **payload}
        self.events.append(rec)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json(path: str | os.PathLike[str], data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


# ---------------------------------------------------------------------------
# Operator input
# ---------------------------------------------------------------------------


class OperatorInput:
    """Non-blocking single-key poll. ``s`` = normal stop, ``q`` = hard abort."""

    def poll(self) -> str | None:  # pragma: no cover - interface
        raise NotImplementedError

    def confirm(self, prompt: str, expected: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def ask(self, prompt: str) -> str | None:  # pragma: no cover - interface
        """One line answer (no trailing newline); ``None`` means EOF / no operator."""
        raise NotImplementedError

    @contextlib.contextmanager
    def keys(self):
        """Single-key phase (motion). Default: no terminal change."""
        yield

    def show(self, text: str) -> None:
        print(text, flush=True)


class ScriptedOperator(OperatorInput):
    """Deterministic operator for CPU tests: keys by poll index, typed confirmations by order.

    ``phase_keys``: one ``{poll_index: key}`` dict per :meth:`keys` phase, consumed
    in order (poll index restarts in each phase). ``answers``: line answers for
    :meth:`ask`, consumed in order; ``None`` (or exhaustion) acts as EOF.
    """

    def __init__(self, keys_by_poll: dict[int, str] | None = None, confirmations: Sequence[str] = (), answers: Sequence[str | None] = (), phase_keys: Sequence[dict[int, str]] | None = None):
        self.keys_by_poll = dict(keys_by_poll or {})
        self.confirmations = list(confirmations)
        self.answers = list(answers)
        self.phase_keys = None if phase_keys is None else [dict(p) for p in phase_keys]
        self.polls = 0
        self._phase: dict[int, str] | None = None
        self._phase_polls = 0
        self.prompts: list[tuple[str, str]] = []
        self.asked: list[str] = []
        self.shown: list[str] = []
        self.key_phases = 0

    def poll(self) -> str | None:
        if self._phase is not None:
            key = self._phase.get(self._phase_polls)
            self._phase_polls += 1
            self.polls += 1
            return key
        key = self.keys_by_poll.get(self.polls)
        self.polls += 1
        return key

    def confirm(self, prompt: str, expected: str) -> bool:
        self.prompts.append((prompt, expected))
        if not self.confirmations:
            return False
        return self.confirmations.pop(0) == expected

    def ask(self, prompt: str) -> str | None:
        self.asked.append(prompt)
        if not self.answers:
            return None
        return self.answers.pop(0)

    @contextlib.contextmanager
    def keys(self):
        self.key_phases += 1
        if self.phase_keys is None:
            yield
            return
        self._phase = self.phase_keys.pop(0) if self.phase_keys else {}
        self._phase_polls = 0
        try:
            yield
        finally:
            self._phase = None

    def show(self, text: str) -> None:
        self.shown.append(text)


class TerminalOperator(OperatorInput):
    """Interactive operator on a file descriptor (default: stdin).

    Motion phases (:meth:`keys`) put a TTY in cbreak mode and read single bytes
    with ``os.read`` on the descriptor, so ``s``/``q`` act without Enter and no
    Python-level ``sys.stdin`` buffer can prefetch later input. Every line prompt
    restores the saved terminal mode, flushes pending input (``tcflush``) and reads
    one byte at a time up to the newline, so keys typed during motion can never
    answer an outcome, notes or menu prompt. Ctrl+C keeps raising
    ``KeyboardInterrupt`` (ISIG stays on in cbreak).
    """

    def __init__(self, fd: int | None = None, out: Any | None = None):
        self.fd = sys.stdin.fileno() if fd is None else int(fd)
        self.out = out if out is not None else sys.stdout
        self._in_keys = False

    def is_tty(self) -> bool:
        try:
            return os.isatty(self.fd)
        except OSError:
            return False

    def _flush_input(self) -> None:
        if self.is_tty():
            import termios

            termios.tcflush(self.fd, termios.TCIFLUSH)

    @contextlib.contextmanager
    def keys(self):
        if not self.is_tty():
            self._in_keys = True
            try:
                yield
            finally:
                self._in_keys = False
            return
        import termios
        import tty

        saved = termios.tcgetattr(self.fd)
        termios.tcflush(self.fd, termios.TCIFLUSH)
        tty.setcbreak(self.fd)
        self._in_keys = True
        try:
            yield
        finally:
            self._in_keys = False
            termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def poll(self) -> str | None:
        if not self._in_keys or not self.is_tty():
            return None
        if not select.select([self.fd], [], [], 0)[0]:
            return None
        b = os.read(self.fd, 1)
        ch = b.decode("utf-8", errors="ignore") if b else ""
        return ch if ch in ("s", "q") else None

    def _read_line(self) -> str | None:
        buf = bytearray()
        while True:
            b = os.read(self.fd, 1)
            if not b:
                return None if not buf else buf.decode("utf-8", errors="replace")
            if b in (b"\n", b"\r"):
                return buf.decode("utf-8", errors="replace")
            buf += b

    def ask(self, prompt: str) -> str | None:
        self._flush_input()
        self.out.write(prompt)
        self.out.flush()
        return self._read_line()

    def confirm(self, prompt: str, expected: str) -> bool:
        answer = self.ask(f"{prompt}\nPress Enter to proceed; anything else + Enter refuses: ")
        return answer is not None and answer.strip() == ""

    def show(self, text: str) -> None:
        self.out.write(text + "\n")
        self.out.flush()


class StdinOperator(OperatorInput):
    """Reads single keys from a TTY without Enter; typed confirmations with Enter."""

    def poll(self) -> str | None:
        if not sys.stdin.isatty():
            return None
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            return ch if ch in ("s", "q") else None
        return None

    def confirm(self, prompt: str, expected: str) -> bool:
        print(prompt)
        try:
            answer = input("Press Enter to proceed; anything else + Enter refuses: ").strip()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer == ""


# ---------------------------------------------------------------------------
# Fake transports (CPU mode)
# ---------------------------------------------------------------------------


class FakeRobot:
    """In-memory UR5e with the donor ZMQ client's wire-method names.

    Kinematically consistent: joints are the state, the controller TCP is the
    UR5e flange FK composed with the bound fixed transform, and Cartesian
    commands are resolved by numerical IK from the current joints. The
    reported TCP may carry ``report_bias_m`` and the reported joints
    ``report_q_bias_rad`` so tests can prove labels come from measurement.

    ``settle_lag_samples`` keeps observations reporting joint motion for that
    many reads after a command; ``blocking_delay_s`` (with ``on_block``) lets a
    test advance the shared clock during a blocking state read; ``fail_methods``
    injects faults by wire-method name. ``gripper_holding_raw`` (None = nothing
    held) is where a held part stops the fingers: ``get_actual_gripper_pos()``
    reports ``min(commanded, holding)``, so a skill's grasp check verifies or fails.
    """

    def __init__(
        self,
        joints_rad: Sequence[float],
        transform: FixedTcpTransform,
        gripper_raw: int = 3,
        settle_lag_samples: int = 0,
        fail_methods: dict[str, Exception] | None = None,
        home_joints_rad: Sequence[float] | None = None,
        clock: Callable[[], float] = time.time,
        report_bias_m: Sequence[float] | None = None,
        report_q_bias_rad: Sequence[float] | None = None,
        blocking_delay_s: float = 0.0,
        on_block: Callable[[float], None] | None = None,
        gripper_holding_raw: int | None = None,
    ):
        self.transform = transform
        self.gripper_holding_raw = gripper_holding_raw
        self.q = np.asarray(joints_rad, dtype=np.float64).copy()
        self.gripper_raw = int(gripper_raw)
        self.gripper_speed = 255
        self.settle_lag_samples = int(settle_lag_samples)
        self._lag = 0
        self.fail_methods = dict(fail_methods or {})
        self.home_joints = None if home_joints_rad is None else np.asarray(home_joints_rad, dtype=np.float64)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.call_threads: list[int] = []  # thread ident of each entry in ``calls`` (same index)
        self.closed = False
        self._clock = clock
        self._lag_jitter = 1e-2
        self.report_bias_m = np.zeros(3) if report_bias_m is None else np.asarray(report_bias_m, dtype=np.float64)
        self.report_q_bias_rad = np.zeros(6) if report_q_bias_rad is None else np.asarray(report_q_bias_rad, dtype=np.float64)
        self.blocking_delay_s = float(blocking_delay_s)
        self.on_block = on_block

    # -- kinematics --
    @property
    def tcp(self) -> np.ndarray:
        """True controller TCP pose (pose6) for the current joints."""
        return fk_tcp_pose6(self.q, self.transform)

    @property
    def home_tcp(self) -> np.ndarray | None:
        return None if self.home_joints is None else fk_tcp_pose6(self.home_joints, self.transform)

    def _ik(self, target_pose6: Sequence[float]) -> np.ndarray:
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        Tt = pose6_to_matrix(target_pose6)
        X = self.transform.matrix()

        def resid(q: np.ndarray) -> np.ndarray:
            T = fk_flange(q) @ X
            dp = T[:3, 3] - Tt[:3, 3]
            dr = Rotation.from_matrix(Tt[:3, :3] @ T[:3, :3].T).as_rotvec()
            return np.concatenate([dp * 100.0, dr * 10.0])

        sol = least_squares(resid, self.q, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
        T = fk_flange(sol.x) @ X
        pos_err = float(np.linalg.norm(T[:3, 3] - Tt[:3, 3]))
        if pos_err > 1e-5:
            raise RuntimeError(f"fake IK did not converge (pos err {pos_err:.2e} m)")
        return sol.x

    # -- helpers --
    def _log(self, method: str, **args: Any) -> None:
        self.calls.append((method, args))
        self.call_threads.append(threading.get_ident())
        if method in self.fail_methods:
            raise self.fail_methods[method]

    def count(self, method: str) -> int:
        return sum(1 for m, _ in self.calls if m == method)

    def _observe_q(self) -> np.ndarray:
        q = self.q + self.report_q_bias_rad
        if self._lag > 0:
            self._lag -= 1
            return q + self._lag_jitter * (self._lag + 1)
        return q.copy()

    def _reported_tcp(self) -> np.ndarray:
        out = self.tcp
        out[:3] += self.report_bias_m
        return out

    def _block(self) -> None:
        if self.blocking_delay_s > 0 and self.on_block is not None:
            self.on_block(self.blocking_delay_s)

    # -- wire methods --
    def num_dofs(self) -> int:
        self._log("num_dofs")
        return 7

    def get_joint_state(self) -> np.ndarray:
        self._log("get_joint_state")
        return np.concatenate([self._observe_q(), [self.gripper_raw / 255.0]])

    def get_observations(self) -> dict[str, Any]:
        self._log("get_observations")
        self._block()
        q = self._observe_q()
        return {
            "joint_positions": np.concatenate([q, [self.gripper_raw / 255.0]]),
            "joint_velocities": np.zeros(7),
            "ee_pos_quat": pose6_to_ee_pos_quat(self._reported_tcp()),
            "gripper_position": np.array([self.gripper_raw / 255.0]),
            "obs_timestamp": float(self._clock()),
            "rtde_stale_s": float(getattr(self, "rtde_stale_s", 0.0)),  # the live server's RTDE-clock freshness; tests set it
        }

    def get_observations_at(self, target_time: float) -> dict[str, Any]:
        self._log("get_observations_at", target_time=float(target_time))
        obs = self.get_observations()
        # Donor semantics: nearest buffered sample time and its drift from the request.
        obs["obs_lookup_drift_ms"] = (obs["obs_timestamp"] - float(target_time)) * 1000.0
        return obs

    def get_tcp_pose_raw(self) -> np.ndarray:
        self._log("get_tcp_pose_raw")
        return self._reported_tcp()

    def move_linear(self, pose: Sequence[float], speed: float = 0.1, accel: float = 0.5, asynchronous: bool = False) -> None:
        self._log("move_linear", pose=[float(v) for v in pose], speed=speed, accel=accel, asynchronous=asynchronous)
        self.q = self._ik(pose)
        self._lag = self.settle_lag_samples

    def move_linear_path(self, path: Sequence[Sequence[float]], asynchronous: bool = False) -> None:
        """Donor ``move_linear_path``: waypoints ``[x, y, z, rx, ry, rz, speed, accel, blend]`` in order; ends at the last."""
        self._log("move_linear_path", path=[[float(v) for v in wp] for wp in path], legs=len(path), blend_radii=[float(wp[8]) for wp in path], asynchronous=asynchronous)
        for wp in path:
            self.q = self._ik(wp[:6])
        self._lag = self.settle_lag_samples

    def move_joints(self, joints: Sequence[float], speed: float = 0.5, accel: float = 0.3) -> None:
        self._log("move_joints", joints=[float(v) for v in joints], speed=speed, accel=accel)
        self.q = np.asarray(joints, dtype=np.float64)[:6].copy()
        self._lag = self.settle_lag_samples

    def command_joint_state(self, joint_state: Sequence[float]) -> None:
        js = np.asarray(joint_state, dtype=np.float64).reshape(-1)
        self._log("command_joint_state", joint_state=[float(v) for v in js])
        self.q = js[:6].copy()
        if js.size >= 7:
            self.gripper_raw = int(round(float(np.clip(js[6], 0.0, 1.0)) * 255))
        self._lag = self.settle_lag_samples

    def command_cartesian_velocity(self, velocity: Sequence[float], acceleration: float = 0.5, time_running: float = 0.1, gripper_vel: float = 0.0) -> None:
        self._log("command_cartesian_velocity", velocity=[float(v) for v in velocity])
        v = np.asarray(velocity, dtype=np.float64)
        pose = self.tcp
        pose[:3] += v[:3] * time_running
        pose[3:6] += v[3:6] * time_running
        self.q = self._ik(pose)
        self._lag = self.settle_lag_samples

    def speed_stop(self) -> None:
        self._log("speed_stop")

    def stop_linear(self) -> None:
        self._log("stop_linear")

    def servo_stop(self) -> None:
        self._log("servo_stop")

    def set_gripper(self, pos: int) -> None:
        self._log("set_gripper", pos=int(pos))
        self.gripper_raw = int(pos)

    def set_gripper_speed(self, speed: int) -> None:
        self._log("set_gripper_speed", speed=int(speed))
        self.gripper_speed = int(speed)

    def get_actual_gripper_pos(self) -> int:
        self._log("get_actual_gripper_pos")
        return self.gripper_raw if self.gripper_holding_raw is None else min(self.gripper_raw, self.gripper_holding_raw)

    def close(self) -> None:
        self.closed = True


class FakeCamera:
    """In-memory camera with the donor ``read()`` signature: (ts, rgb, depth)."""

    def __init__(
        self,
        name: str,
        shape: tuple[int, int, int] = (720, 1280, 3),
        start_ts: float | None = None,
        period_s: float = 1.0 / 30.0,
        frozen: bool = False,
        seed: int = 0,
        clock: Callable[[], float] = time.time,
        publish_lag_s: float = 0.0,
    ):
        self.camera_name = name
        self.shape = tuple(shape)
        self._clock = clock
        self.publish_lag_s = float(publish_lag_s)  # frames arrive already this old
        self.ts = float(start_ts) if start_ts is not None else float(clock()) - self.publish_lag_s
        self.period_s = float(period_s)
        self.frozen = frozen
        self.reads = 0
        self.closed = False
        rng = np.random.default_rng(seed)
        self._base_img = rng.integers(0, 255, size=self.shape, dtype=np.uint8)

    def read(self, img_size: tuple[int, int] | None = None) -> tuple[float, np.ndarray, np.ndarray]:
        self.reads += 1
        if not self.frozen:
            # Publish time tracks the shared clock (minus any producer lag), strictly increasing per read.
            self.ts = max(self.ts + 1e-6, float(self._clock()) - self.publish_lag_s)
        img = self._base_img.copy()
        img[0, : min(8, self.shape[1]), 0] = self.reads % 256
        depth = np.zeros((self.shape[0], self.shape[1], 1), dtype=np.uint16)
        return self.ts, img, depth

    def freeze(self) -> None:
        self.frozen = True

    def close(self) -> None:
        self.closed = True


@dataclass
class Clients:
    robot: Any
    obs: Any
    cameras: dict[str, Any]
    mode: str  # "sim" | "live"

    def close(self) -> None:
        for c in (self.robot, self.obs, *self.cameras.values()):
            close = getattr(c, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def build_sim_clients(
    cfg: CellConfig,
    *,
    joints_rad: Sequence[float] | None = None,
    settle_lag_samples: int = 2,
    fail_methods: dict[str, Exception] | None = None,
    camera_frozen: bool = False,
    report_bias_m: Sequence[float] | None = None,
    report_q_bias_rad: Sequence[float] | None = None,
    blocking_delay_s: float = 0.0,
    on_block: Callable[[float], None] | None = None,
    camera_lag_s: float = 0.0,
    clock: Callable[[], float] = time.time,
) -> Clients:
    """In-memory clients for CPU mode. Binds and connects nothing.

    Requires a bound TCP transform so the fake robot is kinematically
    consistent with the label path; there is no silent identity fallback.
    """
    home_j = cfg.home_joints_rad
    transform = cfg.tcp_transform()
    w, h = cfg.native_image_size
    shape = (h or 720, w or 1280, 3)
    robot = FakeRobot(
        joints_rad=joints_rad if joints_rad is not None else home_j,
        transform=transform,
        gripper_raw=cfg.home_gripper_pos,
        settle_lag_samples=settle_lag_samples,
        fail_methods=fail_methods,
        home_joints_rad=home_j,
        clock=clock,
        report_bias_m=report_bias_m,
        report_q_bias_rad=report_q_bias_rad,
        blocking_delay_s=blocking_delay_s,
        on_block=on_block,
    )
    cams = {
        "wrist": FakeCamera("wrist", shape=shape, frozen=camera_frozen, seed=1, clock=clock, publish_lag_s=camera_lag_s),
        "base": FakeCamera("base", shape=shape, frozen=camera_frozen, seed=2, clock=clock, publish_lag_s=camera_lag_s),
    }
    return Clients(robot=robot, obs=robot, cameras=cams, mode="sim")


def assert_src_root(donor_root: str | os.PathLike[str]) -> Path:
    """Refuse when a ``src`` package from any OTHER root is already imported.

    The donor trees all name their package ``src``; whichever imports first wins
    for the whole process. Returns the resolved canonical root and puts it first
    on ``sys.path`` (never imports anything itself).
    """
    root = Path(donor_root).resolve()
    expected = str(root / "src")
    loaded = sys.modules.get("src")
    if loaded is not None:
        paths = [str(Path(p).resolve()) for p in list(getattr(loaded, "__path__", []))]
        if paths != [expected]:
            raise CellFault(f"python package 'src' is already resolved from {paths}; refusing to import from {expected} (module shadowing)")
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    return root


def build_live_clients(cfg: CellConfig, components: Iterable[str], *, confirm_hardware: bool, problems_fn: Callable[[], list[str]] | None = None) -> Clients:
    """Construct real T1/T2 clients. Validation and confirmation come first.

    Order is deliberate: refuse on missing confirmation, then refuse on an
    unbound config, and only then import donor modules and connect sockets.
    ``problems_fn`` lets a mode with a narrower contract (manual raw expert
    recording: physical endpoints, identity, transform) validate exactly its
    own requirements; the default is the full automatic-motion validation.
    """
    if not confirm_hardware:
        raise HardwareConfirmationRequired(
            "live mode requires --confirm-hardware (operator-attended, explicit)"
        )
    problems = problems_fn() if problems_fn is not None else cfg.problems(components)
    if problems:
        raise UnboundConfigError(problems)
    donor_root = Path(cfg.donor_root)
    if not donor_root.exists():
        raise UnboundConfigError([f"donor_root does not exist: {donor_root}"])
    assert_src_root(donor_root)
    from src.comms.camera_node import ZMQClientCamera  # type: ignore  # noqa: WPS433
    from src.comms.robot_node import ZMQClientRobot  # type: ignore  # noqa: WPS433

    robot_cfg = cfg.robot
    robot = ZMQClientRobot(port=int(robot_cfg["port"]), host=str(robot_cfg["host"]))
    obs = ZMQClientRobot(port=int(robot_cfg["obs_port"]), host=str(robot_cfg["host"]))
    w, h = cfg.native_image_size
    cams = {}
    for name in ("wrist", "base"):
        c = cfg.cameras[name]
        cams[name] = ZMQClientCamera(
            port=int(c["port"]), host=str(c["host"]), camera_name=name,
            dummy_shape_rgb=(h, w, 3), dummy_shape_depth=(h, w, 1),
        )
    return Clients(robot=robot, obs=obs, cameras=cams, mode="live")


# ---------------------------------------------------------------------------
# Recorder-owned read-only observation connections
# ---------------------------------------------------------------------------


@dataclass
class Observer:
    """Read-only observation endpoints owned by ONE recorder thread.

    Never the motion client (robot port) and never the main thread's obs/camera
    clients: a recorder gets its own sockets, so no REQ socket is shared across
    threads.
    """

    obs: Any
    cameras: dict[str, Any]
    mode: str
    owner: str = "recorder"
    provenance: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        for c in (self.obs, *self.cameras.values()):
            close = getattr(c, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def build_live_observer(cfg: CellConfig, *, confirm_hardware: bool, problems_fn: Callable[[], list[str]] | None = None, obs_rcv_timeout_ms: int = 2000) -> Observer:
    """New obs-port robot client + new wrist/base camera clients (fresh sockets).

    Same refusal order as :func:`build_live_clients`. The robot command port is
    never opened here. Donor client facts (read from the active producer's
    ``src/comms``): every ``ZMQClientCamera`` owns its own ``zmq.Context`` and SUB
    socket (CONFLATE) on a private daemon thread and ``read()`` is a lock-guarded
    non-blocking snapshot, so extra instances are independent subscribers; every
    ``ZMQClientRobot`` owns its own REQ socket behind a per-instance lock and has
    NO receive timeout, so the recorder's own obs client gets a bounded receive
    timeout (the donor ``_rpc`` turns ``zmq.Again`` into ``RuntimeError``; the REQ
    socket is then unusable and the recorder ends, bounded).
    """
    if not confirm_hardware:
        raise HardwareConfirmationRequired("live observer requires --confirm-hardware")
    problems = problems_fn() if problems_fn is not None else cfg.problems([])
    if problems:
        raise UnboundConfigError(problems)
    donor_root = Path(cfg.donor_root)
    if not donor_root.exists():
        raise UnboundConfigError([f"donor_root does not exist: {donor_root}"])
    assert_src_root(donor_root)
    from src.comms.camera_node import ZMQClientCamera  # type: ignore  # noqa: WPS433
    from src.comms.robot_node import ZMQClientRobot  # type: ignore  # noqa: WPS433

    robot_cfg = cfg.robot
    obs = ZMQClientRobot(port=int(robot_cfg["obs_port"]), host=str(robot_cfg["host"]))
    prov: dict[str, Any] = {"obs_port": int(robot_cfg["obs_port"]), "command_port_opened": False, "own_zmq_contexts": True, "obs_rcv_timeout_ms_requested": int(obs_rcv_timeout_ms), "obs_rcv_timeout_applied": False}
    try:
        import zmq  # type: ignore  # noqa: WPS433

        sock = getattr(obs, "_socket", None)
        if sock is not None and obs_rcv_timeout_ms > 0:
            sock.setsockopt(zmq.RCVTIMEO, int(obs_rcv_timeout_ms))
            prov["obs_rcv_timeout_applied"] = True
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        prov["obs_rcv_timeout_error"] = repr(exc)
    w, h = cfg.native_image_size
    cams = {}
    for name in ("wrist", "base"):
        c = cfg.cameras[name]
        cams[name] = ZMQClientCamera(port=int(c["port"]), host=str(c["host"]), camera_name=name, dummy_shape_rgb=(h, w, 3), dummy_shape_depth=(h, w, 1))
    return Observer(obs=obs, cameras=cams, mode="live", provenance=prov)


class ReadOnlyObsView:
    """Sim stand-in for a separate obs-port connection to the same fake arm.

    Exposes only the read methods, logs its own calls (with thread id) and never
    touches ``FakeRobot.calls``, so tests can prove the recorder thread issued no
    call on the motion client.
    """

    def __init__(self, robot: FakeRobot, clock: Callable[[], float] = time.time):
        self._robot = robot
        self._clock = clock
        self.calls: list[tuple[str, int]] = []
        self.closed = False

    def get_observations(self) -> dict[str, Any]:
        self.calls.append(("get_observations", threading.get_ident()))
        r = self._robot
        q = r.q + r.report_q_bias_rad
        tcp = r.tcp
        tcp[:3] += r.report_bias_m
        return {
            "joint_positions": np.concatenate([q, [r.gripper_raw / 255.0]]),
            "joint_velocities": np.zeros(7),
            "ee_pos_quat": pose6_to_ee_pos_quat(tcp),
            "gripper_position": np.array([r.gripper_raw / 255.0]),
            "obs_timestamp": float(self._clock()),
        }

    def get_observations_at(self, target_time: float) -> dict[str, Any]:
        obs = self.get_observations()
        obs["obs_lookup_drift_ms"] = (obs["obs_timestamp"] - float(target_time)) * 1000.0
        return obs

    def close(self) -> None:
        self.closed = True


def build_sim_observer(cfg: CellConfig, clients: Clients, *, clock: Callable[[], float] = time.time) -> Observer:
    """Separate read-only view of the fake arm plus separate fake camera instances."""
    w, h = cfg.native_image_size
    shape = (h or 720, w or 1280, 3)
    cams = {
        "wrist": FakeCamera("wrist", shape=shape, seed=11, clock=clock),
        "base": FakeCamera("base", shape=shape, seed=12, clock=clock),
    }
    return Observer(obs=ReadOnlyObsView(clients.robot, clock=clock), cameras=cams, mode="sim")


# ---------------------------------------------------------------------------
# Ownership, stop, settle, home
# ---------------------------------------------------------------------------

OWNERS: tuple[str, ...] = ("none", "script", "joystick", "vla")


class MotionOwnership:
    """Single-owner motion token with an audit trail."""

    def __init__(self, journal: Journal | None = None):
        self.owner = "none"
        self.history: list[tuple[str, str]] = []
        self._journal = journal

    def acquire(self, owner: str) -> None:
        if owner not in OWNERS or owner == "none":
            raise ValueError(f"invalid owner {owner!r}")
        if self.owner != "none":
            raise RuntimeError(f"motion already owned by {self.owner!r}; cannot give to {owner!r}")
        self.owner = owner
        self.history.append(("acquire", owner))
        if self._journal:
            self._journal.write("ownership_acquire", owner=owner)

    def release(self, owner: str, reason: str = "normal") -> None:
        if self.owner != owner:
            raise RuntimeError(f"release by {owner!r} but owner is {self.owner!r}")
        self.owner = "none"
        self.history.append(("release", owner))
        if self._journal:
            self._journal.write("ownership_release", owner=owner, reason=reason)


@dataclass
class StopResult:
    ok: bool
    owner: str
    primitives: list[str]
    errors: list[str]
    hard: bool
    motion_state: str = "unknown"  # stopped_confirmed | primitive_returned | released | unknown

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "owner": self.owner, "primitives": self.primitives, "errors": self.errors, "hard": self.hard, "motion_state": self.motion_state}


def _call(robot: Any, name: str, primitives: list[str], errors: list[str]) -> None:
    fn = getattr(robot, name, None)
    if not callable(fn):
        errors.append(f"{name}:missing")
        return
    try:
        fn()
        primitives.append(name)
    except Exception as exc:  # noqa: BLE001 - every fault is recorded
        errors.append(f"{name}:{type(exc).__name__}:{exc}")


def stop_and_release(
    robot: Any,
    owner: str,
    *,
    sleep: Callable[[float], None] = time.sleep,
    settle_s: float = 0.2,
    motion_uncertain: bool = False,
) -> StopResult:
    """Normal stop matched to the active control mode (donor convention).

    vla (servoJ): stop issuing commands, passive settle, then ``servo_stop``.
    joystick (speedL): ``speed_stop``. script (synchronous moveL): when the
    primitive returned normally nothing is in flight. When ``motion_uncertain``
    (fault, exception or timeout during a primitive) a bounded ``stop_linear``
    is attempted and the result is *not ok*: the arm's motion state is unknown
    and no HOME may follow.
    """
    primitives: list[str] = []
    errors: list[str] = []
    state = "unknown"
    if owner == "vla":
        sleep(settle_s)
        _call(robot, "servo_stop", primitives, errors)
        state = "released"
    elif owner == "joystick":
        _call(robot, "speed_stop", primitives, errors)
        state = "released"
    elif owner == "script":
        if motion_uncertain:
            _call(robot, "stop_linear", primitives, errors)
        else:
            state = "primitive_returned"
    elif owner == "none":
        state = "primitive_returned"
    else:
        errors.append(f"unknown_owner:{owner}")
    if motion_uncertain:
        # A fault or timeout mid-command: whatever primitive we issued, the arm's
        # motion state is not confirmed. This is never ok and never homes.
        errors.append("motion_state_unknown_after_fault")
        state = "unknown"
    return StopResult(ok=not errors, owner=owner, primitives=primitives, errors=errors, hard=False, motion_state=state)


def hard_abort(robot: Any) -> StopResult:
    """Full stop stack. Always records every error. Never homes."""
    primitives: list[str] = []
    errors: list[str] = []
    for name in ("speed_stop", "stop_linear", "servo_stop"):
        _call(robot, name, primitives, errors)
    return StopResult(ok=not errors, owner="hard_abort", primitives=primitives, errors=errors, hard=True, motion_state="hard_abort_issued")


@dataclass
class SettleResult:
    settled: bool
    samples: int
    max_recent_dq_rad: float | None
    window_span_rad: float | None
    window_duration_s: float | None
    elapsed_s: float
    reason: str
    final_joints: list[float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "settled": self.settled,
            "samples": self.samples,
            "max_recent_dq_rad": self.max_recent_dq_rad,
            "window_span_rad": self.window_span_rad,
            "window_duration_s": self.window_duration_s,
            "elapsed_s": self.elapsed_s,
            "reason": self.reason,
        }


def wait_settled(
    obs_client: Any,
    settle: SettleConfig,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    max_stale_s: float = 0.5,
) -> SettleResult:
    """Poll joint state until a window of distinct samples is still.

    A frozen RTDE receive stream (the live server reports ``rtde_stale_s``, host seconds since the controller clock
    last advanced) returns identical joints and would "settle" at once; above ``max_stale_s`` it is reported as
    not settled with reason ``rtde_receive_frozen_<s>`` instead (references were once taught on a frozen stream).

    The window is every sample taken in the last ``min_duration_s`` of sample
    time, extended by one earlier sample so that it covers at least that long.
    Accept only when the window holds at least ``window_samples`` samples, all
    adjacent steps and the full-window span (max distance from the first window
    sample) are below ``dq_threshold_rad``, and sample timestamps are distinct
    and increasing. The absolute timeout is checked before success so a late
    window cannot pass. Buffered joint velocities are zeros by design in the
    donor and are never used as evidence.
    """
    start = clock()
    samples: list[tuple[float, np.ndarray]] = []
    while True:
        try:
            obs = obs_client.get_observations()
        except Exception as exc:  # noqa: BLE001
            raise CellFault(f"get_observations failed during settle: {exc!r}") from exc
        q = np.asarray(obs["joint_positions"], dtype=np.float64).reshape(-1)[:6]
        stale = obs.get("rtde_stale_s")
        if stale is not None and float(stale) > max_stale_s:
            return _settle_result(False, samples, settle, clock() - start, f"rtde_receive_frozen_{float(stale):.2f}s", q)
        t = float(obs.get("obs_timestamp", clock()))
        if samples and t <= samples[-1][0]:
            # duplicate or non-advancing sample: it does not count toward settling
            if clock() - start >= settle.timeout_s:
                return _settle_result(False, samples, settle, clock() - start, "timeout_non_advancing_samples", q)
            sleep(settle.poll_s)
            continue
        samples.append((t, q))
        elapsed = clock() - start
        if elapsed >= settle.timeout_s:
            return _settle_result(False, samples, settle, elapsed, "timeout", q)
        window = _settle_window(samples, settle)
        if window is not None:
            times = [w[0] for w in window]
            qs = [w[1] for w in window]
            adjacent = [float(np.linalg.norm(qs[i] - qs[i - 1])) for i in range(1, len(qs))]
            span = max(float(np.linalg.norm(qq - qs[0])) for qq in qs)
            duration = times[-1] - times[0]
            if all(a < settle.dq_threshold_rad for a in adjacent) and span < settle.dq_threshold_rad and duration >= settle.min_duration_s:
                return _settle_result(True, samples, settle, elapsed, "settled", q)
        sleep(settle.poll_s)


def _settle_window(samples: list[tuple[float, np.ndarray]], settle: SettleConfig) -> list[tuple[float, np.ndarray]] | None:
    """Samples covering the last ``min_duration_s`` (plus one earlier), if enough exist."""
    if not samples:
        return None
    cutoff = samples[-1][0] - settle.min_duration_s
    i = next((k for k, (t, _) in enumerate(samples) if t >= cutoff), len(samples) - 1)
    if i > 0:
        i -= 1  # include one sample at or before the cutoff so coverage >= min_duration
    window = samples[i:]
    if len(window) < max(2, settle.window_samples):
        return None
    if window[-1][0] - window[0][0] < settle.min_duration_s:
        return None
    return window


def _settle_result(ok: bool, samples: list[tuple[float, np.ndarray]], settle: SettleConfig, elapsed: float, reason: str, q: np.ndarray) -> SettleResult:
    window = _settle_window(samples, settle) or samples[-settle.window_samples:]
    recent = None
    span = None
    duration = None
    if len(window) >= 2:
        qs = [w[1] for w in window]
        recent = max(float(np.linalg.norm(qs[i] - qs[i - 1])) for i in range(1, len(qs)))
        span = max(float(np.linalg.norm(qq - qs[0])) for qq in qs)
        duration = window[-1][0] - window[0][0]
    return SettleResult(ok, len(samples), recent, span, duration, float(elapsed), reason, [float(v) for v in q])


@dataclass
class HomeResult:
    attempted: bool
    ok: bool
    reason: str
    settle: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"attempted": self.attempted, "ok": self.ok, "reason": self.reason, "settle": self.settle}


def go_home(
    robot: Any,
    obs_client: Any,
    cfg: CellConfig,
    ownership: MotionOwnership,
    *,
    stop_result: StopResult | None,
    pre_settle: SettleResult | None,
    authorized: bool,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> HomeResult:
    """Authorized normal HOME only. Refuses after a hard abort, a failed or
    uncertain stop, an unverified settle, or while another owner holds motion."""
    if not authorized:
        return HomeResult(False, False, "not_authorized")
    if stop_result is None or stop_result.hard:
        return HomeResult(False, False, "hard_abort_or_no_stop_record_never_auto_home")
    if not stop_result.ok:
        return HomeResult(False, False, f"stop_release_failed:{stop_result.errors}")
    if pre_settle is None or not pre_settle.settled:
        return HomeResult(False, False, "not_settled_before_home")
    if ownership.owner != "none":
        return HomeResult(False, False, f"motion_owned_by:{ownership.owner}")
    ownership.acquire("script")
    try:
        motion = cfg.motion()
        robot.set_gripper_speed(255)
        robot.set_gripper(cfg.home_gripper_pos)
        robot.move_joints(list(cfg.home_joints_rad), speed=motion.joint_speed, accel=motion.joint_accel)
        settled = wait_settled(obs_client, motion.settle, clock=clock, sleep=sleep)
        return HomeResult(True, settled.settled, "homed" if settled.settled else "home_move_not_settled", settled.to_dict())
    except Exception as exc:  # noqa: BLE001
        return HomeResult(True, False, f"home_fault:{type(exc).__name__}:{exc}")
    finally:
        ownership.release("script")


# ---------------------------------------------------------------------------
# Fresh observation gathering
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    joint_positions: list[float]
    gripper_raw: int
    gripper_norm: float
    tcp_pose_recorded: list[float]
    tcp_pose_fk: list[float] | None
    tcp_pose_raw_live: list[float] | None
    wrist_rgb: np.ndarray
    base_rgb: np.ndarray
    wrist_timestamp: float
    base_timestamp: float
    state_timestamp: float | None
    state_timestamp_source: str
    captured_at: float
    fresh: bool
    freshness: dict[str, Any]

    @property
    def tcp_pose6(self) -> list[float]:
        """Label pose: fixed-FK of measured joints when a transform is bound."""
        return self.tcp_pose_fk if self.tcp_pose_fk is not None else self.tcp_pose_recorded

    @property
    def oldest_source_timestamp(self) -> float:
        """Oldest real producer timestamp (wrist, base, robot state). Source age for
        any admission decision is measured from this, never from ``captured_at``,
        which is only when this process assembled the record."""
        ts = [self.wrist_timestamp, self.base_timestamp]
        if self.state_timestamp is not None:
            ts.append(self.state_timestamp)
        return float(min(ts))


def fresh_observation(
    obs_client: Any,
    cameras: dict[str, Any],
    *,
    last_wrist_ts: float,
    last_base_ts: float,
    max_wait_s: float,
    max_age_s: float,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    robot_for_tcp_raw: Any | None = None,
    transform: FixedTcpTransform | None = None,
) -> Observation:
    """Wait until both cameras publish frames newer than the last used ones,
    snap robot state to the later camera time (donor AND-mode), then judge
    freshness *after* the blocking reads.

    * ``state_timestamp`` is the robot buffer's own ``obs_timestamp`` when the
      server provides it; otherwise it is ``None`` with the source recorded.
      The requested lookup time is kept separately and never relabelled.
    * ``fresh`` is False if either camera did not advance, any timestamp is
      non-finite or in the future beyond tolerance, or any age measured after
      the reads exceeds ``max_age_s``.
    """
    start = clock()
    while True:
        w_ts, w_img, _ = cameras["wrist"].read()
        b_ts, b_img, _ = cameras["base"].read()
        advanced = w_ts > last_wrist_ts and b_ts > last_base_ts
        if advanced or (clock() - start) >= max_wait_s:
            break
        sleep(0.003)
    requested_lookup = max(w_ts, b_ts)
    try:
        if hasattr(obs_client, "get_observations_at"):
            robot_obs = obs_client.get_observations_at(requested_lookup)
        else:
            robot_obs = obs_client.get_observations()
    except Exception as exc:  # noqa: BLE001
        raise CellFault(f"robot observation failed: {exc!r}") from exc
    tcp_raw = None
    if robot_for_tcp_raw is not None:
        try:
            tcp_raw = [float(v) for v in np.asarray(robot_for_tcp_raw.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
        except Exception:  # noqa: BLE001 - cross-check only
            tcp_raw = None
    now = clock()  # after every blocking read

    state_ts_raw = robot_obs.get("obs_timestamp")
    if state_ts_raw is None:
        state_ts: float | None = None
        state_src = "unavailable_server_has_no_obs_timestamp"
    else:
        state_ts = float(state_ts_raw)
        state_src = "robot_obs_buffer_sample"

    reasons: list[str] = []
    if not advanced:
        reasons.append("cameras_did_not_advance")
    for name, ts in (("wrist", w_ts), ("base", b_ts), ("state", state_ts)):
        if ts is None:
            continue
        if not math.isfinite(ts):
            reasons.append(f"{name}_timestamp_nonfinite")
        elif ts > now + FUTURE_TOLERANCE_S:
            reasons.append(f"{name}_timestamp_in_future")
        elif now - ts > max_age_s:
            reasons.append(f"{name}_age_exceeds_max")
    if w_img is None or b_img is None:
        reasons.append("missing_image")
    rtde_stale = robot_obs.get("rtde_stale_s")  # live server: host seconds since the controller's RTDE clock last advanced
    if rtde_stale is not None and float(rtde_stale) > max_age_s:
        reasons.append(f"rtde_receive_frozen_{float(rtde_stale):.2f}s")
    fresh = not reasons

    joints = [float(v) for v in np.asarray(robot_obs["joint_positions"], dtype=float).reshape(-1)[:6]]
    g_norm = float(np.asarray(robot_obs["gripper_position"]).reshape(-1)[0])
    recorded = [float(v) for v in ee_pos_quat_to_pose6(robot_obs["ee_pos_quat"])]
    fk_pose = None if transform is None else [float(v) for v in fk_tcp_pose6(joints, transform)]
    return Observation(
        joint_positions=joints,
        gripper_raw=int(round(g_norm * 255)),
        gripper_norm=g_norm,
        tcp_pose_recorded=recorded,
        tcp_pose_fk=fk_pose,
        tcp_pose_raw_live=tcp_raw,
        wrist_rgb=w_img,
        base_rgb=b_img,
        wrist_timestamp=float(w_ts),
        base_timestamp=float(b_ts),
        state_timestamp=state_ts,
        state_timestamp_source=state_src,
        captured_at=float(now),
        fresh=fresh,
        freshness={
            "fresh": fresh,
            "reasons": reasons,
            "cameras_advanced": bool(advanced),
            "requested_lookup_time": float(requested_lookup),
            "wrist_age_s": float(now - w_ts) if math.isfinite(w_ts) else None,
            "base_age_s": float(now - b_ts) if math.isfinite(b_ts) else None,
            "state_age_s": None if state_ts is None else float(now - state_ts),
            "max_age_allowed_s": float(max_age_s),
            "waited_for_cameras_s": float(now - start),
            "obs_lookup_drift_ms": robot_obs.get("obs_lookup_drift_ms"),
            "rtde_stale_s": None if rtde_stale is None else float(rtde_stale),
            "ages_measured_after_blocking_reads": True,
        },
    )


# ---------------------------------------------------------------------------
# Run-fixed TCP transform binding (acquisition binding, not repair)
# ---------------------------------------------------------------------------


def bind_native_tcp_transform(
    joints_rad: Sequence[float],
    tcp_pose_recorded: Sequence[float],
    *,
    transform_id: str,
    source_note: str,
) -> FixedTcpTransform:
    """Bind the controller's currently configured TCP as a run-fixed transform.

    X = T_flange(q)^-1 @ T_tcp from one settled, fresh (q, TCP) sample. This
    records the native convention in force at acquisition time; it does not
    touch or reinterpret any historical data.
    """
    X = np.linalg.inv(fk_flange(joints_rad)) @ pose6_to_matrix(tcp_pose_recorded)
    pose = matrix_to_pose6(X)
    return FixedTcpTransform(
        transform_id=transform_id,
        translation_m=(float(pose[0]), float(pose[1]), float(pose[2])),
        rotvec_rad=(float(pose[3]), float(pose[4]), float(pose[5])),
        source=source_note,
    )


# ---------------------------------------------------------------------------
# Joystick owner (near-start positioning / reference teaching)
# ---------------------------------------------------------------------------


class JoystickOwner:
    """Positions the arm under operator joystick control, then closes.

    ``run_until_finish`` returns a receipt dict and must leave no speedL
    window in flight; the caller then issues ``stop_and_release(robot, "joystick")``
    and records ``joystick_owner_closed``. A ``q`` key raises
    :class:`HardAbortRequested` so the caller runs the full stop stack.
    """

    def run_until_finish(self, operator: OperatorInput, journal: Journal) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError


class FakeJoystickOwner(JoystickOwner):
    """Scripted cartesian-velocity moves applied to a :class:`FakeRobot`."""

    def __init__(self, robot: FakeRobot, moves: Sequence[tuple[Sequence[float], float]], time_running: float = 0.1, command_log: Callable[[dict[str, Any]], None] | None = None, tick_sleep: Callable[[float], None] | None = None, clock: Callable[[], float] = time.time):
        self._clock = clock
        self.robot = robot
        self.moves = [(list(v), float(t)) for v, t in moves]
        self.time_running = float(time_running)
        self.enabled = False
        self.closed = False
        self.button_map = "default"
        self.command_log = command_log
        self.tick_sleep = tick_sleep  # real-time pacing for recorder tests; None = instantaneous

    def run_until_finish(self, operator: OperatorInput, journal: Journal) -> dict[str, Any]:
        self.enabled = True
        self.button_map = "correction_only_no_skills"
        journal.write("joystick_owner_enabled", button_map=self.button_map)
        applied = 0
        finish_event = None
        try:
            for velocity, duration in self.moves:
                key = operator.poll()
                if key == "q":
                    raise HardAbortRequested("operator q during joystick ownership")
                steps = max(1, int(round(duration / self.time_running)))
                for _ in range(steps):
                    self.robot.command_cartesian_velocity(velocity, acceleration=0.5, time_running=self.time_running, gripper_vel=0.0)
                    if self.command_log is not None:
                        self.command_log({"t": float(self._clock()), "type": "velocity", "velocity": [float(v) for v in velocity], "acceleration": 0.5, "time_running": self.time_running, "gripper_vel": 0.0})
                    if self.tick_sleep is not None:
                        self.tick_sleep(self.time_running)
                applied += 1
            finish_event = "finish_recording"
            finish_event_at = float(self._clock())
        finally:
            self.enabled = False
            self.button_map = "default"
            self.closed = True
        journal.write("joystick_owner_finish", finish_event=finish_event, moves_applied=applied)
        return {"finish_event": finish_event, "finish_event_at": finish_event_at, "moves_applied": applied, "closed": True, "button_map_restored": True, "provenance": {"kind": "fake_joystick_owner_sim"}}


def file_sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_canonical_joystick_class(donor_root: str) -> tuple[Any, dict[str, Any]]:
    """Import ``JoystickAgent`` from the canonical donor root without ``src`` shadowing.

    The donor package is literally named ``src``. If a ``src`` package from any
    other root is already imported (e.g. a different donor tree), importing
    ``src.agents.joystick_agent`` would silently resolve under that root; refuse.
    Returns the class and its file provenance (path + SHA-256). Donor bytes are
    only read.
    """
    root = assert_src_root(donor_root)
    from src.agents import joystick_agent as mod  # type: ignore  # noqa: WPS433

    origin = Path(mod.__file__).resolve()
    if root not in origin.parents:
        raise CellFault(f"joystick module resolved to {origin}, outside the canonical donor {root}")
    prov: dict[str, Any] = {"donor_root": str(root), "module_file": str(origin), "module_sha256": file_sha256(origin)}
    resolver = origin.parent / "joystick_resolver.py"
    if resolver.exists():
        prov["resolver_file"] = str(resolver)
        prov["resolver_sha256"] = file_sha256(resolver)
    guid_map = root / "configs" / "joystick_mapping.json"
    if guid_map.exists():
        prov["stick_guid_mapping"] = str(guid_map)
        prov["stick_guid_mapping_sha256"] = file_sha256(guid_map)
    return mod.JoystickAgent, prov


class LiveJoystickOwner(JoystickOwner):
    """Thin wrapper over the donor ``JoystickAgent`` driving ``command_cartesian_velocity``.

    Imports the donor module lazily, only from a validated live runtime. Uses
    the donor correction-only button map (no skill buttons) for the duration and
    restores the default map afterwards. The finish event is the donor's
    ``finish_recording`` (button R34).
    """

    def __init__(
        self,
        robot: Any,
        donor_root: str,
        *,
        default_button_map: str,
        correction_button_map: str,
        rate_hz: float = 100.0,
        max_seconds: float = 600.0,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        command_log: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.robot = robot
        self.donor_root = str(donor_root)
        self.default_button_map = default_button_map
        self.correction_button_map = correction_button_map
        self.rate_hz = float(rate_hz)
        self.max_seconds = float(max_seconds)
        self._clock = clock
        self._sleep = sleep
        self.command_log = command_log
        self.provenance: dict[str, Any] | None = None

    def run_until_finish(self, operator: OperatorInput, journal: Journal) -> dict[str, Any]:
        JoystickAgent, prov = load_canonical_joystick_class(self.donor_root)
        prov.update({
            "default_button_map": str(Path(self.default_button_map).resolve()),
            "default_button_map_sha256": file_sha256(self.default_button_map),
            "correction_button_map": str(Path(self.correction_button_map).resolve()),
            "correction_button_map_sha256": file_sha256(self.correction_button_map),
        })
        self.provenance = prov
        journal.write("joystick_provenance", **prov)

        # The agent is constructed with the correction-only map from the start, so
        # its reader thread never has the skill-bound default map live (R34 is
        # ``finish_recording`` here but a skill button in the default map).
        agent = JoystickAgent(button_map_path=self.correction_button_map)
        swapped = True
        restored = False
        agent_closed = False
        finish_event = None
        finish_event_at = None
        applied = 0
        start = self._clock()
        try:
            agent.reset_motion()
            journal.write("joystick_owner_enabled", button_map=self.correction_button_map)
            while True:
                if operator.poll() == "q":
                    raise HardAbortRequested("operator q during joystick ownership")
                if self._clock() - start > self.max_seconds:
                    raise CellFault("joystick positioning exceeded max_seconds without finish")
                event = agent._poll_once()  # noqa: SLF001 - donor API used by its own scripts
                if event:
                    name, _payload = event
                    if name == "finish_recording":
                        finish_event = name
                        finish_event_at = float(self._clock())
                        break
                    if name in {"interrupt", "home_and_save"}:
                        raise CellFault(f"joystick positioning aborted by operator event {name}")
                action = agent.act({})
                if isinstance(action, dict) and action.get("type") == "velocity":
                    vel = np.asarray(action["velocity"], dtype=float)
                    acc = float(action.get("acceleration", 0.5))
                    tr = float(action.get("time", 0.1))
                    gv = float(action.get("gripper_vel", 0.0))
                    self.robot.command_cartesian_velocity(velocity=vel, acceleration=acc, time_running=tr, gripper_vel=gv)
                    applied += 1
                    if self.command_log is not None:
                        self.command_log({"t": float(self._clock()), "type": "velocity", "velocity": [float(v) for v in vel], "acceleration": acc, "time_running": tr, "gripper_vel": gv})
                self._sleep(1.0 / self.rate_hz)
        finally:
            if swapped:
                try:
                    agent.reload_button_map(self.default_button_map)
                    restored = True
                except Exception as exc:  # noqa: BLE001
                    journal.write("joystick_button_map_restore_failed", error=repr(exc))
            try:
                agent.close()
                agent_closed = True
            except Exception as exc:  # noqa: BLE001
                journal.write("joystick_agent_close_failed", error=repr(exc))
        journal.write("joystick_owner_finish", finish_event=finish_event, moves_applied=applied, button_map_restored=restored, agent_closed=agent_closed)
        return {"finish_event": finish_event, "finish_event_at": finish_event_at, "moves_applied": applied, "closed": agent_closed, "button_map_restored": restored, "agent_closed": agent_closed, "provenance": self.provenance}
