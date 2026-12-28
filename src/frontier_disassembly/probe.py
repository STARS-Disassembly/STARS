"""Terminal-heavy new-board preliminary probe (no skill, no corrector).

Public CLI::

    python -m frontier_disassembly.probe --help
    python -m frontier_disassembly.probe show-config --config configs/terminal_heavy.json [--check-assets]
    python -m frontier_disassembly.probe run --config ... --cell ... --component ram --mode ordinary --sim
    python -m frontier_disassembly.probe run ... --mode joystick_near --live --confirm-hardware

The probe drives the unmodified native VLA (external H10x7 absolute
joint/gripper commands) from a declared start, records raw chunks separately
from dispatched/capped/clamped commands, applies the component's *actual*
native STOP heuristic to raw chunks, and ends every trial without a skill.

Before any probe motion the policy server's **served identity** (model_id,
checkpoint_path, norm_sha256, config, horizon, decoded action semantics) must
match the probe configuration; a local checkpoint file alone proves nothing
about what the port serves. Hidden reference geometry, when bound, is
evaluator-only: the policy request is built from the observation and the
native task prompt alone.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import __version__ as PACKAGE_VERSION
from .capture import (
    Reference,
    Runtime,
    build_capture_record,
    canonical_hash,
    derive_full_frame,
    geometry_block,
    load_reference,
    make_runtime,
    new_run_id,
    run_joystick_owner,
    save_observation_images,
)
from .cell import (
    CellConfig,
    CellFault,
    FakeJoystickOwner,
    HardwareConfirmationRequired,
    Journal,
    MotionOwnership,
    Observation,
    OperatorInput,
    StopResult,
    UnboundConfigError,
    build_live_clients,
    go_home,
    hard_abort,
    is_unbound,
    load_cell_config,
    stop_and_release,
    wait_settled,
    write_json,
)
from .geometry import COMPONENTS, fk_tcp_pose6, is_settled

# `probe session` is an unpromoted prototype; it is registered only when this env var is "1".
PROTOTYPE_SESSION_ENV = "FRONTIER_PROBE_ENABLE_PROTOTYPE_SESSION"
PROBE_SCHEMA = "terminal_heavy_probe.v1"
MODES: tuple[str, ...] = ("ordinary", "joystick_near")
# v2 session start classes (start_mode="anchor"): the arm is already at a verified
# session anchor; a retained anchor from another component is never relabelled.
SESSION_START_CLASSES: tuple[str, ...] = ("ordinary_home", "joystick_near", "retained_anchor_cross_component")
POLICY_REQUEST_KEYS: tuple[str, ...] = ("observation/image", "observation/wrist_image", "observation/state", "prompt")
IDENTITY_FIELDS: tuple[str, ...] = ("model_id", "checkpoint_path", "norm_sha256", "config", "action_horizon", "decoded_action_dim", "action_semantics")
STOP_BAND_ALWAYS_PROTECTED = True


# ---------------------------------------------------------------------------
# Probe configuration
# ---------------------------------------------------------------------------


@dataclass
class NativeStopRule:
    n_consec: int
    delta_thresh: float
    grip_thresh: float

    def to_dict(self) -> dict[str, Any]:
        return {"n_consec": self.n_consec, "delta_thresh": self.delta_thresh, "grip_thresh": self.grip_thresh}


@dataclass
class GripperCapProfile:
    """Execution-only gripper policy.

    ``approach_cap_enabled`` bounds the physical approach-band gripper target
    for the listed components. Independently, raw values at or above
    ``stop_band_lower_norm`` are stop-channel semantics and are *always*
    withheld from the physical gripper, for every component and every profile.
    """

    name: str
    approach_cap_enabled: bool
    value_norm: float
    stop_band_lower_norm: float
    components: tuple[str, ...]
    initial_held_gripper_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "approach_cap_enabled": self.approach_cap_enabled,
            "value_norm": self.value_norm,
            "stop_band_lower_norm": self.stop_band_lower_norm,
            "stop_band_protected": STOP_BAND_ALWAYS_PROTECTED,
            "components": list(self.components),
            "initial_held_gripper_norm": self.initial_held_gripper_norm,
        }


@dataclass
class ProbeConfig:
    raw: dict[str, Any]
    path: str = ""

    @property
    def model_id(self) -> str:
        return str(self.raw["model"]["model_id"])

    @property
    def runtime(self) -> dict[str, Any]:
        return dict(self.raw["runtime_profile"])

    def stop_rule(self, component: str) -> NativeStopRule:
        rules = self.raw.get("native_stop_rules") or {}
        if component not in rules:
            raise UnboundConfigError([f"native_stop_rules.{component} missing; do not copy another component's rule"])
        r = rules[component]
        return NativeStopRule(int(r["n_consec"]), float(r["delta_thresh"]), float(r["grip_thresh"]))

    def gripper_cap(self) -> GripperCapProfile:
        name = self.runtime.get("gripper_cap_profile")
        profiles = self.raw.get("gripper_cap_profiles") or {}
        if is_unbound(name) or name not in profiles:
            raise UnboundConfigError([f"runtime_profile.gripper_cap_profile {name!r} not in gripper_cap_profiles"])
        p = profiles[name]
        for key in ("approach_cap_enabled", "value_norm", "stop_band_lower_norm"):
            if is_unbound(p.get(key)):
                raise UnboundConfigError([f"gripper_cap_profiles.{name}.{key} unbound"])
        if p.get("stop_band_protected") is False:
            raise UnboundConfigError([f"gripper_cap_profiles.{name}: stop_band_protected=false is not permitted in the probe"])
        return GripperCapProfile(
            name=str(name),
            approach_cap_enabled=bool(p["approach_cap_enabled"]),
            value_norm=float(p["value_norm"]),
            stop_band_lower_norm=float(p["stop_band_lower_norm"]),
            components=tuple(p.get("components", ())),
            initial_held_gripper_norm=float(p.get("initial_held_gripper_norm", 0.0)),
        )

    def expected_server_metadata(self) -> dict[str, Any]:
        m = self.raw["model"]
        e = self.raw.get("expected_server_metadata") or {}
        return {
            "model_id": m["model_id"],
            "checkpoint_path": m["checkpoint_path"],
            "norm_sha256": m["norm_stats_sha256"],
            "config": m["openpi_config"],
            "action_horizon": int(e.get("action_horizon", 10)),
            "decoded_action_dim": int(e.get("decoded_action_dim", 7)),
            "action_semantics": str(e.get("action_semantics", "absolute_joint_and_normalized_gripper")),
        }

    def problems(self) -> list[str]:
        p: list[str] = []
        r = self.raw
        if r.get("schema_version") != PROBE_SCHEMA:
            p.append(f"schema_version must be {PROBE_SCHEMA!r}")
        model = r.get("model") or {}
        for key in ("model_id", "checkpoint_path", "norm_stats_path", "norm_stats_sha256", "openpi_config", "action_format"):
            if is_unbound(model.get(key)):
                p.append(f"model.{key} unbound")
        if model.get("action_format") not in (None, "openpi_absolute_joint_h10x7"):
            p.append("model.action_format must be 'openpi_absolute_joint_h10x7'")
        server = r.get("policy_server") or {}
        for key in ("host", "port"):
            if is_unbound(server.get(key)):
                p.append(f"policy_server.{key} unbound (bind to the parent terminal-heavy server's declared port after operator model selection)")
        rt = r.get("runtime_profile") or {}
        for key in ("fps", "open_loop_horizon", "max_steps", "gripper_cap_profile", "max_joint_delta_rad_per_step"):
            if is_unbound(rt.get(key)):
                p.append(f"runtime_profile.{key} unbound")
        if rt.get("open_loop_horizon") not in (None, 10):
            p.append("runtime_profile.open_loop_horizon must stay 10 (native H10 chunk semantics)")
        if is_unbound(r.get("task_registry_path")):
            p.append("task_registry_path unbound (donor src/stage_b_pre/config.py)")
        for c in COMPONENTS:
            if c not in (r.get("native_stop_rules") or {}):
                p.append(f"native_stop_rules.{c} missing")
        try:
            self.gripper_cap()
        except UnboundConfigError as exc:
            p.extend(exc.problems)
        return p

    def validate(self) -> None:
        problems = self.problems()
        if problems:
            raise UnboundConfigError(problems)


def load_probe_config(path: str | Path) -> ProbeConfig:
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"probe config not found: {p}"])
    return ProbeConfig(raw=json.loads(p.read_text()), path=str(p))


def check_assets(cfg: ProbeConfig) -> dict[str, Any]:
    """Read-only existence and SHA-256 check of the declared native norm asset.
    This checks local files only; it does not establish what a port serves."""
    model = cfg.raw["model"]
    ckpt = Path(model["checkpoint_path"])
    norm = Path(model["norm_stats_path"])
    out: dict[str, Any] = {"checkpoint_exists": ckpt.exists(), "norm_stats_exists": norm.exists(), "norm_sha256_matches": None, "norm_sha256_actual": None, "proves_served_identity": False}
    if norm.exists():
        digest = hashlib.sha256(norm.read_bytes()).hexdigest()
        out["norm_sha256_actual"] = digest
        out["norm_sha256_matches"] = digest == model["norm_stats_sha256"]
    return out


def verify_served_identity(metadata: dict[str, Any] | None, cfg: ProbeConfig) -> list[str]:
    """Compare the server's published metadata with the expected identity. Empty list = match."""
    expected = cfg.expected_server_metadata()
    if not isinstance(metadata, dict) or not metadata:
        return ["server published no metadata"]
    mismatches: list[str] = []
    for key in IDENTITY_FIELDS:
        if key not in metadata:
            mismatches.append(f"{key}: missing from server metadata")
        elif str(metadata[key]) != str(expected[key]):
            mismatches.append(f"{key}: served {metadata[key]!r} != expected {expected[key]!r}")
    return mismatches


def load_task_registry(path: str | Path) -> dict[str, str]:
    """Read ``TASK_INSTRUCTIONS`` from the donor config file without importing it.
    Prompts are looked up by component name only; no task index is assumed."""
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"task registry not found: {p}"])
    tree = ast.parse(p.read_text())
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id == "TASK_INSTRUCTIONS":
                reg = ast.literal_eval(value)
                if not isinstance(reg, dict):
                    raise UnboundConfigError(["TASK_INSTRUCTIONS is not a dict literal"])
                return {str(k): str(v) for k, v in reg.items()}
    raise UnboundConfigError([f"TASK_INSTRUCTIONS not found in {p}"])


# ---------------------------------------------------------------------------
# Native rule, gripper policy, clamp
# ---------------------------------------------------------------------------


def check_native_stop(chunk: Sequence[Sequence[float]], current_q: Sequence[float], rule: NativeStopRule) -> bool:
    """Donor ``VLAAgent._check_chunk_stop`` for OpenPI: ``n_consec`` consecutive
    proposals within one chunk with joint delta <= ``delta_thresh`` and raw
    gripper > ``grip_thresh``. Evaluated on the raw chunk before any cap."""
    acts = [np.asarray(a, dtype=float).reshape(-1) for a in chunk]
    cq = np.asarray(current_q, dtype=float).reshape(-1)[:6]
    n = rule.n_consec
    if len(acts) < n:
        return False
    for i in range(len(acts) - n + 1):
        ok = True
        for k in range(n):
            a = acts[i + k]
            if a.size < 7:
                ok = False
                break
            if float(np.linalg.norm(a[:6] - cq)) > rule.delta_thresh:
                ok = False
                break
            if not (float(a[6]) > rule.grip_thresh):
                ok = False
                break
        if ok:
            return True
    return False


def apply_gripper_cap(action: Sequence[float], component: str, profile: GripperCapProfile, last_valid: float) -> tuple[np.ndarray, dict[str, Any], float]:
    """Execution-only gripper policy. The raw action is never mutated.

    1. Stop band (raw >= ``stop_band_lower_norm``): held at the last valid
       physical value for every component and every profile. Never a close.
    2. Approach cap: only when ``approach_cap_enabled`` and the component is
       listed (``cpu`` is never capped), values above ``value_norm`` are capped.
    """
    raw = np.asarray(action, dtype=float).reshape(-1)
    info: dict[str, Any] = {"profile": profile.name, "approach_cap_enabled": profile.approach_cap_enabled, "stop_band_protected": STOP_BAND_ALWAYS_PROTECTED, "raw_gripper": float(raw[6]) if raw.size >= 7 else None, "executed_gripper": None, "reason": "not_applicable", "stop_band_held": False, "cap_applied": False}
    if raw.size < 7:
        info["reason"] = "invalid_shape"
        return raw.copy(), info, last_valid
    g = float(raw[6])
    if g >= profile.stop_band_lower_norm:
        held = raw.copy()
        held[6] = last_valid
        info.update({"executed_gripper": last_valid, "reason": "stop_band_held", "stop_band_held": True})
        return held, info, last_valid
    if not profile.approach_cap_enabled:
        info.update({"executed_gripper": g, "reason": "approach_cap_disabled"})
        return raw.copy(), info, g
    if component == "cpu" or component not in profile.components:
        info.update({"executed_gripper": g, "reason": f"component_exempt:{component}"})
        return raw.copy(), info, g
    if g <= profile.value_norm:
        info.update({"executed_gripper": g, "reason": "raw_below_cap"})
        return raw.copy(), info, g
    capped = raw.copy()
    capped[6] = profile.value_norm
    info.update({"executed_gripper": profile.value_norm, "reason": "approach_band_capped", "cap_applied": True})
    return capped, info, profile.value_norm


def clamp_joint_delta(target: Sequence[float], current_q: Sequence[float], max_delta: float) -> tuple[np.ndarray, bool]:
    t = np.asarray(target, dtype=float).reshape(-1).copy()
    cq = np.asarray(current_q, dtype=float).reshape(-1)[:6]
    delta = t[:6] - cq
    clipped = np.clip(delta, -max_delta, max_delta)
    changed = bool(np.any(np.abs(clipped - delta) > 1e-12))
    t[:6] = cq + clipped
    if t.size >= 7:
        t[6] = float(np.clip(t[6], 0.0, 1.0))
    return t, changed


# ---------------------------------------------------------------------------
# Policy transports
# ---------------------------------------------------------------------------


def build_policy_request(obs: Observation, prompt: str) -> dict[str, Any]:
    """Native request: two 256 squashed images, 7-D state, prompt. Nothing else.

    The signature deliberately has no reference/goal parameter; hidden G can
    never reach the policy through this function.
    """
    state = np.concatenate([np.asarray(obs.joint_positions, dtype=np.float32)[:6], [np.float32(obs.gripper_norm)]])
    return {
        "observation/image": derive_full_frame(obs.base_rgb),
        "observation/wrist_image": derive_full_frame(obs.wrist_rgb),
        "observation/state": state,
        "prompt": prompt,
    }


class PolicyTransport:
    def metadata(self) -> dict[str, Any] | None:  # pragma: no cover - interface
        raise NotImplementedError

    def infer(self, request: dict[str, Any]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class PolicyTimeout(RuntimeError):
    """A bounded wait on the policy server expired. The connection is closed so a
    late response can never be consumed as a later chunk."""


# --- msgpack-numpy wire encoding, identical to openpi_client.msgpack_numpy ---


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def wire_packb(obj: Any) -> bytes:
    import msgpack  # noqa: WPS433 - wire codec only

    return msgpack.packb(obj, default=_pack_array)


def wire_unpackb(data: bytes) -> Any:
    import msgpack  # noqa: WPS433

    return msgpack.unpackb(data, object_hook=_unpack_array)


class WireConnection:
    """Minimal synchronous websocket surface: ``send(bytes)``, ``recv(timeout)``, ``close()``."""

    def send(self, data: bytes) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def recv(self, timeout: float | None = None) -> bytes | str:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


def connect_websocket(uri: str, open_timeout_s: float) -> WireConnection:
    """Real connector: ``websockets.sync.client.connect`` with a bounded open timeout,
    the same ``compression=None, max_size=None`` options as the OpenPI SDK client."""
    import websockets.sync.client  # noqa: WPS433 - live only

    return websockets.sync.client.connect(uri, compression=None, max_size=None, open_timeout=open_timeout_s)


class FakeWire(WireConnection):
    """Scripted wire for CPU tests: metadata bytes first, then one response per request.
    A ``None`` response hangs (raises ``TimeoutError`` like the sync websocket)."""

    def __init__(self, metadata: dict[str, Any] | None, responses: Sequence[Any]):
        self._queue: list[Any] = ([wire_packb(metadata)] if metadata is not None else []) + list(responses)
        self.sent: list[bytes] = []
        self.recv_timeouts: list[float | None] = []
        self.closed = False

    def send(self, data: bytes) -> None:
        if self.closed:
            raise ConnectionError("send on closed wire")
        self.sent.append(data)

    def recv(self, timeout: float | None = None) -> bytes | str:
        if self.closed:
            raise ConnectionError("recv on closed wire")
        self.recv_timeouts.append(timeout)
        if not self._queue:
            raise TimeoutError("fake wire: no response")
        item = self._queue.pop(0)
        if item is None:
            raise TimeoutError("fake wire: response never arrived")
        return item

    def close(self) -> None:
        self.closed = True


class FakePolicy(PolicyTransport):
    """Scripted H10x7 absolute chunks with declared metadata. Records every request."""

    def __init__(self, metadata: dict[str, Any] | None, chunks: Sequence[np.ndarray] | None = None, mode: str = "hold", step_rad: float = 0.01, stop_after_queries: int | None = None, fail_at_query: int | None = None, infer_side_effect: Callable[[int], None] | None = None):
        self._metadata = metadata
        self.chunks = [np.asarray(c, dtype=float) for c in (chunks or [])]
        self.mode = mode
        self.step_rad = step_rad
        self.stop_after_queries = stop_after_queries
        self.fail_at_query = fail_at_query
        self.infer_side_effect = infer_side_effect  # simulates events during a blocking inference
        self.requests: list[dict[str, Any]] = []
        self.queries = 0
        self.closed = False

    def metadata(self) -> dict[str, Any] | None:
        return self._metadata

    def close(self) -> None:
        self.closed = True

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        self.requests.append({k: (v.shape if isinstance(v, np.ndarray) else v) for k, v in request.items()} | {"_keys": sorted(request.keys())})
        self.queries += 1
        if self.infer_side_effect is not None:
            self.infer_side_effect(self.queries)
        if self.fail_at_query is not None and self.queries == self.fail_at_query:
            raise ConnectionError("fake policy server unavailable")
        if self.chunks:
            return self.chunks[min(self.queries - 1, len(self.chunks) - 1)]
        state = np.asarray(request["observation/state"], dtype=float)
        q = state[:6]
        chunk = np.zeros((10, 7))
        if self.stop_after_queries is not None and self.queries > self.stop_after_queries:
            chunk[:, :6] = q
            chunk[:, 6] = 0.99  # stop-channel value above every component's grip threshold
            return chunk
        for i in range(10):
            chunk[i, :6] = q + (i + 1) * self.step_rad * np.array([1, 0, 0, 0, 0, 0]) if self.mode == "drift" else q
            chunk[i, 6] = 0.5
        return chunk


class LiveOpenPIPolicy(PolicyTransport):
    """Bounded websocket transport speaking the OpenPI msgpack-numpy protocol.

    Differences from the SDK client, all deliberate: a bounded open timeout
    instead of an infinite retry loop, a bounded metadata wait, a separate
    cold-start (first inference) timeout, a bounded per-inference timeout, and
    on any timeout or protocol error the owned socket is closed so an abandoned
    request can never deliver a chunk into a later step. ``close`` really closes.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 10.0,
        metadata_timeout_s: float = 10.0,
        warmup_timeout_s: float = 120.0,
        infer_timeout_s: float = 2.0,
        connector: Callable[[str, float], WireConnection] = connect_websocket,
    ):
        self.uri = host if str(host).startswith("ws") else f"ws://{host}:{int(port)}"
        self.connect_timeout_s = float(connect_timeout_s)
        self.metadata_timeout_s = float(metadata_timeout_s)
        self.warmup_timeout_s = float(warmup_timeout_s)
        self.infer_timeout_s = float(infer_timeout_s)
        self._connector = connector
        self._conn: WireConnection | None = None
        self._metadata: dict[str, Any] | None = None
        self._inferences = 0
        self.closed = False
        self.last_error: str | None = None

    # -- lifecycle --
    def open(self) -> dict[str, Any] | None:
        try:
            self._conn = self._connector(self.uri, self.connect_timeout_s)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"connect:{type(exc).__name__}:{exc}"
            raise PolicyTimeout(f"could not connect to {self.uri} within {self.connect_timeout_s}s: {exc!r}") from exc
        try:
            raw = self._conn.recv(timeout=self.metadata_timeout_s)
        except Exception as exc:  # noqa: BLE001
            self._poison(f"metadata:{type(exc).__name__}:{exc}")
            raise PolicyTimeout(f"no server metadata within {self.metadata_timeout_s}s") from exc
        if isinstance(raw, str):
            self._poison("metadata:server_sent_text")
            raise RuntimeError(f"server sent text instead of metadata: {raw[:200]}")
        md = wire_unpackb(raw)
        self._metadata = dict(md) if isinstance(md, dict) else None
        return self._metadata

    def metadata(self) -> dict[str, Any] | None:
        if self._conn is None and not self.closed:
            self.open()
        return self._metadata

    def _poison(self, reason: str) -> None:
        self.last_error = reason
        self.close()

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        if self.closed or self._conn is None:
            raise ConnectionError(f"policy connection closed ({self.last_error})")
        timeout = self.warmup_timeout_s if self._inferences == 0 else self.infer_timeout_s
        try:
            self._conn.send(wire_packb(request))
            raw = self._conn.recv(timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            self._poison(f"infer:{type(exc).__name__}:{exc}")
            kind = "cold_start" if self._inferences == 0 else "inference"
            raise PolicyTimeout(f"{kind} response not received within {timeout}s; connection closed") from exc
        if isinstance(raw, str):
            self._poison("infer:server_error_text")
            raise RuntimeError(f"Error in inference server:\n{raw}")
        result = wire_unpackb(raw)
        self._inferences += 1
        if not isinstance(result, dict) or "actions" not in result:
            self._poison("infer:malformed_response")
            raise RuntimeError("policy response has no 'actions'")
        return np.asarray(result["actions"], dtype=float)

    def close(self) -> None:
        self.closed = True
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - closing is best effort, state is already closed
                pass


# ---------------------------------------------------------------------------
# Trial execution
# ---------------------------------------------------------------------------


@dataclass
class TrialOutcome:
    trial_id: str
    mode: str
    component: str
    stop_source: str
    steps: int
    queries: int
    native_stop_fired: bool
    hard_abort: bool
    fault: str | None
    stop: dict[str, Any] | None
    home: dict[str, Any] | None
    geometry_summary: dict[str, Any] | None
    joystick_receipt: dict[str, Any] | None
    interventions: list[dict[str, Any]] = field(default_factory=list)
    stale_events: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _obs_frame(obs: Observation, step: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "step": step,
        "timestamp": obs.captured_at,
        "state_timestamp": obs.state_timestamp,
        "state_timestamp_source": obs.state_timestamp_source,
        "wrist_timestamp": obs.wrist_timestamp,
        "base_timestamp": obs.base_timestamp,
        "joint_positions": obs.joint_positions,
        "gripper_raw": obs.gripper_raw,
        "tcp_pose_fk": obs.tcp_pose_fk,
        "tcp_pose_recorded": obs.tcp_pose_recorded,
        "fresh": obs.fresh,
        **(extra or {}),
    }


def run_trial(
    rt: Runtime,
    *,
    probe: ProbeConfig,
    component: str,
    mode: str,
    trial_id: str,
    trial_dir: Path,
    prompt: str,
    policy: PolicyTransport,
    reference: Reference | None,
    joystick_owner: Any | None,
    home_after: bool,
    save_all_native: bool = False,
    start_mode: str = "declared",
    interrupt_is_hard_abort: bool = False,
    trial_extra: dict[str, Any] | None = None,
) -> TrialOutcome:
    """One probe trial. ``start_mode="declared"`` is the v1 lifecycle (HOME / joystick
    start, typed confirmations, optional HOME after). ``start_mode="anchor"`` is the
    v2 session lifecycle: the caller has verified the arm is settled at the session
    anchor and the menu Enter confirmed the trial, so there is no HOME, joystick,
    start confirmation or reset inside; the session owns reset. The inference,
    dispatch, STOP, gripper and terminal-record code is identical in both."""
    if start_mode not in ("declared", "anchor"):
        raise UnboundConfigError([f"start_mode {start_mode!r} invalid"])
    if mode not in MODES and not (start_mode == "anchor" and mode in SESSION_START_CLASSES):
        raise UnboundConfigError([f"mode {mode!r} not in {MODES}"])
    cell = rt.cell
    motion = cell.motion()
    rtp = probe.runtime
    fps = int(rtp["fps"])
    horizon = int(rtp["open_loop_horizon"])
    max_steps = int(rtp["max_steps"])
    max_delta = float(rtp["max_joint_delta_rad_per_step"])
    max_stale = int(rtp.get("max_consecutive_stale", 5))
    rule = probe.stop_rule(component)
    cap = probe.gripper_cap()
    profile = cell.component(component)
    # Evaluator-only bindings: needed only when a reference G is bound. A G-free
    # qualitative probe needs only images/state/prompt plus the shared safeguards.
    axis_map = profile.axis_map() if reference is not None else None
    region = profile.region() if reference is not None else None
    target_instance = None if is_unbound(profile.raw.get("target_instance_id")) else profile.target_instance_id
    workspace = cell.workspace()  # target-independent admission box for every dispatched command
    trial_dir.mkdir(parents=True, exist_ok=True)
    frames_path = trial_dir / "frames.jsonl"
    trace_path = trial_dir / "action_trace.jsonl"
    ownership = MotionOwnership(rt.journal)
    journal = rt.journal
    journal.write("trial_begin", trial_id=trial_id, mode=mode, component=component, model_id=probe.model_id, gripper_cap_profile=cap.name, native_stop_rule=rule.to_dict())

    def trace(**row: Any) -> None:
        with trace_path.open("a") as f:
            f.write(json.dumps(row, default=_default) + "\n")

    def frame(row: dict[str, Any]) -> None:
        with frames_path.open("a") as f:
            f.write(json.dumps(row, default=_default) + "\n")

    interventions: list[dict[str, Any]] = []
    stop_source = "timeout"
    hard = False
    fault: str | None = None
    motion_uncertain = False
    steps = 0
    queries = 0
    native_fired = False
    stale_events = 0
    joystick_receipt: dict[str, Any] | None = None
    per_frame_errors: list[dict[str, Any]] = []
    inspection_errors: list[dict[str, Any]] = []
    stop_result: StopResult | None = None
    final_settle = None

    def eval_geometry(obs: Observation, tag: str, step: int) -> dict[str, Any] | None:
        if reference is None:
            return None
        g, _ = geometry_block(obs, reference, axis_map, region)
        if g is None:
            return None
        row = {"tag": tag, "step": step, "translation_error_m": g["translation_error_m"], "rotation_error_rad": g["rotation_error_rad"], "floor_ok": g["floor_ok"], "normalized_error": g["detail"]["normalized_error"], "inside_region": g["detail"]["inside_region"]}
        per_frame_errors.append(row)
        return row

    try:
        # ---------------- preparation: declared start -----------------
        if start_mode == "declared":
            if not rt.confirm_motion(f"[{mode}] move to HOME to begin trial {trial_id}"):
                raise CellFault("operator declined trial start")
            ownership.acquire("script")
            try:
                rt.clients.robot.set_gripper_speed(255)
                rt.clients.robot.set_gripper(cell.home_gripper_pos)
                rt.clients.robot.move_joints(list(cell.home_joints_rad), speed=motion.joint_speed, accel=motion.joint_accel)
            except Exception as exc:  # noqa: BLE001
                motion_uncertain = True
                raise CellFault(f"HOME primitive fault: {type(exc).__name__}:{exc}") from exc
            home_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
            ownership.release("script")
            journal.write("declared_start_home", **home_settle.to_dict())
            if not home_settle.settled:
                raise CellFault("robot did not settle at HOME")
        else:
            journal.write("session_anchor_start", trial_id=trial_id, start_class=mode)

        if start_mode == "declared" and mode == "joystick_near":
            if joystick_owner is None:
                raise UnboundConfigError(["joystick_near requires a joystick owner"])
            if not rt.confirm_motion("enable joystick for near-start positioning (press R34 to finish)"):
                raise CellFault("operator declined joystick positioning")
            joystick_receipt = run_joystick_owner(rt, ownership, joystick_owner)
            # No HOME between near positioning and inference: only settle.
            near_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
            journal.write("near_start_settled", **near_settle.to_dict())
            if not near_settle.settled:
                raise CellFault("robot did not settle after joystick positioning")

        start_obs = rt.observe()
        if not start_obs.fresh:
            raise CellFault(f"start observation not fresh: {start_obs.freshness['reasons']}")
        start_record = _obs_frame(start_obs, -1, {"tag": "fresh_measured_start", "mode": mode})
        start_record["geometry_eval_only"] = eval_geometry(start_obs, "start", -1)
        write_json(trial_dir / "start_state.json", start_record)
        journal.write("fresh_measured_start", tcp_pose_recorded=start_obs.tcp_pose_recorded, mode=mode)

        if start_mode == "declared" and not rt.confirm_motion(f"start native VLA inference ({probe.model_id}) from the measured start"):
            raise CellFault("operator declined VLA start")

        # ---------------- VLA segment -----------------
        ownership.acquire("vla")
        dt = 1.0 / fps
        queue: list[np.ndarray] = []
        queue_query = -1
        idx_in_chunk = 0
        # STOP-band hold is seeded from the fresh measured start gripper, so a
        # reserved first row can never open or close the gripper away from the
        # state the operator (or HOME) actually left it in.
        last_valid = float(start_obs.gripper_norm)
        journal.write("stop_band_hold_seed", value_norm=last_valid, source="fresh_measured_start_gripper", profile_initial_ignored=cap.initial_held_gripper_norm)
        consecutive_stale = 0
        consecutive_slow_infer = 0  # refusals because inference outlived its source observation
        chunk_source_captured_at = 0.0
        vla_started_at = rt.clock()
        budget_s = float(rtp.get("trial_time_budget_s", max_steps / fps + 30.0))
        max_source_age = float(rtp.get("max_dispatch_source_age_s", motion.stale_max_age_s))
        max_chunk_age = float(rtp.get("max_chunk_source_age_s", 2.0 * horizon / fps))
        journal.write("dispatch_limits", trial_time_budget_s=budget_s, max_dispatch_source_age_s=max_source_age, max_chunk_source_age_s=max_chunk_age, workspace=rt.cell.workspace().to_dict())

        def operator_interrupt(where: str, step: int) -> bool:
            """Poll s/q. Returns True when the loop must stop. q always wins."""
            nonlocal stop_source, hard
            key = rt.operator.poll()
            if key == "q":
                stop_source = "unsafe_abort"
                hard = True
                interventions.append({"step": step, "type": "operator_q_hard_abort", "where": where})
                return True
            if key == "s":
                stop_source = "manual_stop"
                interventions.append({"step": step, "type": "operator_s_manual_stop", "where": where})
                return True
            return False

        def budget_expired(where: str, step: int) -> bool:
            nonlocal stop_source
            if rt.clock() - vla_started_at > budget_s:
                stop_source = "budget_exhausted"
                interventions.append({"step": step, "type": "trial_time_budget_exhausted", "where": where})
                return True
            return False

        for step in range(max_steps):
            t0 = rt.clock()
            if operator_interrupt("step_start", step) or budget_expired("step_start", step):
                break
            obs = rt.observe()
            steps += 1
            if not obs.fresh:
                stale_events += 1
                consecutive_stale += 1
                journal.write("stale_observation", step=step, **obs.freshness)
                frame(_obs_frame(obs, step, {"dispatched": False, "reason": "stale_observation"}))
                if consecutive_stale >= max_stale:
                    stop_source = "stale_observation_fault"
                    fault = f"{consecutive_stale} consecutive stale observations"
                    break
                rt.sleep(dt)
                continue
            consecutive_stale = 0
            chunk_boundary = not queue
            frow = _obs_frame(obs, step, {"chunk_boundary": chunk_boundary})
            if chunk_boundary:
                settled_now = is_settled([np.asarray(f) for f in _recent_joints(frames_path, obs)], motion.settle.dq_threshold_rad, 1)
                frow["settled_at_boundary"] = settled_now
                g = eval_geometry(obs, "chunk_boundary", step)
                if g is not None:
                    g["settled"] = settled_now
                    if settled_now:
                        inspection_errors.append(g)
                if save_all_native or step == 0:
                    frow["images"] = save_observation_images(obs, trial_dir, f"{trial_id}__step{step:05d}", profile.crop)
            else:
                eval_geometry(obs, "mid_chunk", step)
            frame(frow)
            if chunk_boundary:
                request = build_policy_request(obs, prompt)
                assert set(request.keys()) == set(POLICY_REQUEST_KEYS)
                q_t0 = rt.clock()
                try:
                    raw_chunk = np.asarray(policy.infer(request), dtype=float)
                except Exception as exc:  # noqa: BLE001
                    fault = f"policy_fault:{type(exc).__name__}:{exc}"
                    stop_source = "policy_fault"
                    journal.write("policy_fault", error=fault)
                    break
                latency = rt.clock() - q_t0
                if raw_chunk.ndim != 2 or raw_chunk.shape[1] != 7:
                    fault = f"policy_bad_shape:{raw_chunk.shape}"
                    stop_source = "policy_fault"
                    break
                raw_chunk = raw_chunk[:horizon]
                native_now = check_native_stop(raw_chunk, obs.joint_positions, rule)
                # Recheck after the blocking call: a queued operator key beats
                # everything, including a native STOP in this very chunk.
                interrupted = operator_interrupt("after_infer", step)
                now_after = rt.clock()
                source_age = now_after - obs.oldest_source_timestamp  # oldest real wrist/base/state sample
                acquisition_age = now_after - obs.captured_at  # metadata only: when this process built the record
                source_stale = source_age > max_source_age
                over_budget = (not interrupted) and budget_expired("after_infer", step)
                acted = not (interrupted or over_budget or source_stale)
                trace(type="policy_query", query_index=queries, step=step, raw_action_chunk=raw_chunk.tolist(), chunk_length=int(raw_chunk.shape[0]), open_loop_horizon=horizon, native_stop_result=native_now, native_stop_rule=rule.to_dict(), latency_s=latency, source_observation_age_s=source_age, acquisition_record_age_s=acquisition_age, request_keys=sorted(request.keys()), max_raw_gripper=float(raw_chunk[:, 6].max()), acted_on=acted, superseded_by=(stop_source if (interrupted or over_budget) else ("stale_source_observation" if source_stale else None)))
                queries += 1
                if interrupted or over_budget:
                    break
                if source_stale:
                    stale_events += 1
                    consecutive_slow_infer += 1
                    trace(type="dispatch_refused", step=step, query_index=queries - 1, reason="stale_source_observation", source_observation_age_s=source_age, acquisition_record_age_s=acquisition_age, max_dispatch_source_age_s=max_source_age, latency_s=latency)
                    journal.write("dispatch_refused", step=step, reason="stale_source_observation", source_observation_age_s=source_age, acquisition_record_age_s=acquisition_age, latency_s=latency)
                    if consecutive_slow_infer >= max_stale:
                        stop_source = "stale_observation_fault"
                        fault = f"{consecutive_slow_infer} consecutive stale observations (slow inference)"
                        break
                    continue  # chunk discarded; next step observes afresh
                consecutive_slow_infer = 0
                if native_now:
                    native_fired = True
                    stop_source = "model_stop_token"
                    journal.write("native_stop", step=step, query_index=queries - 1)
                    break
                queue = [raw_chunk[i].copy() for i in range(raw_chunk.shape[0])]
                queue_query = queries - 1
                idx_in_chunk = 0
                chunk_source_captured_at = obs.oldest_source_timestamp
            # ---- dispatch boundary: every action, boundary or mid-chunk ----
            action = queue.pop(0)
            executed, cap_info, last_valid = apply_gripper_cap(action, component, cap, last_valid)
            clamped, clamp_changed = clamp_joint_delta(executed, obs.joint_positions, max_delta)
            predicted_tcp = [float(v) for v in fk_tcp_pose6(clamped[:6], rt.transform)] if rt.transform is not None else None
            current_tcp = obs.tcp_pose_fk if obs.tcp_pose_fk is not None else obs.tcp_pose_recorded
            now_dispatch = rt.clock()
            chunk_age = now_dispatch - chunk_source_captured_at  # oldest producer sample behind this chunk
            step_source_age = now_dispatch - obs.oldest_source_timestamp  # oldest producer sample behind this step's state
            refusal = None
            if operator_interrupt("dispatch", step) or budget_expired("dispatch", step):
                refusal = stop_source
            elif step_source_age > max_source_age:
                refusal = "stale_source_observation"
            elif chunk_age > max_chunk_age:
                refusal = "chunk_source_too_old"
            elif not workspace.contains(current_tcp[:3]):
                refusal = "current_tcp_outside_workspace"
            elif predicted_tcp is not None and not workspace.contains(predicted_tcp[:3]):
                refusal = "predicted_tcp_outside_workspace"
            attempted = dict(step=step, query_index=queue_query, action_index_within_chunk=idx_in_chunk, raw_action=[float(v) for v in action], post_gripper_cap_action=[float(v) for v in executed], post_safety_clamp_action=[float(v) for v in clamped], safety_clamp_changed=clamp_changed, gripper_cap=cap_info, predicted_tcp_fk=predicted_tcp, current_tcp_fk=current_tcp, chunk_source_age_s=chunk_age, step_source_age_s=step_source_age, acquisition_record_age_s=now_dispatch - obs.captured_at, timestamp=now_dispatch)
            if refusal is not None:
                trace(type="dispatch_refused", reason=refusal, **attempted)
                journal.write("dispatch_refused", step=step, reason=refusal)
                idx_in_chunk += 1
                if refusal in ("unsafe_abort", "manual_stop", "budget_exhausted"):
                    break
                fault = f"workspace_refusal:{refusal}" if "workspace" in refusal else f"dispatch_refusal:{refusal}"
                stop_source = "dispatch_refused_fault"
                break
            try:
                rt.clients.robot.command_joint_state(clamped)
                dispatch_status = "dispatched"
            except Exception as exc:  # noqa: BLE001
                dispatch_status = f"exception:{type(exc).__name__}:{exc}"
            trace(type="executed_action", dispatch=dispatch_status, **attempted)
            idx_in_chunk += 1
            if dispatch_status != "dispatched":
                fault = f"robot_fault:{dispatch_status}"
                stop_source = "robot_fault"
                motion_uncertain = True
                break
            elapsed = rt.clock() - t0
            if elapsed < dt:
                rt.sleep(dt - elapsed)
        else:
            stop_source = "timeout"
    except CellFault as exc:
        fault = str(exc)
        if stop_source == "timeout":
            stop_source = "fault"
    except Exception as exc:  # noqa: BLE001
        fault = f"{type(exc).__name__}:{exc}"
        stop_source = "fault"
        motion_uncertain = True
    except KeyboardInterrupt:
        if not interrupt_is_hard_abort:
            raise  # v1 lifecycle unchanged
        # v2 session: Ctrl+C is an operator hard abort (full stop stack, never a reset).
        hard = True
        stop_source = "unsafe_abort"
        interventions.append({"step": steps, "type": "operator_ctrl_c_hard_abort", "where": "keyboard_interrupt"})
    finally:
        if hard:
            stop_result = hard_abort(rt.clients.robot)
            journal.write("hard_abort", **stop_result.to_dict())
        else:
            stop_result = stop_and_release(rt.clients.robot, ownership.owner, sleep=rt.sleep, motion_uncertain=motion_uncertain)
            journal.write("stop_release", **stop_result.to_dict())
        if ownership.owner != "none":
            if stop_result.ok:
                ownership.release(ownership.owner)
            else:
                journal.write("ownership_retained_unparked", owner=ownership.owner, reason="stop_not_confirmed")
        trace(type="rollout_stop", stop_source=stop_source, steps=steps, queries=queries, native_stop_fired=native_fired, hard_abort=hard, fault=fault, stop=stop_result.to_dict(), timestamp=rt.clock())

    # ---------------- terminal data (before any HOME) -----------------
    geometry_summary: dict[str, Any] | None = None
    if not hard:
        try:
            final_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
            term = rt.observe()
            images = save_observation_images(term, trial_dir, f"{trial_id}__terminal", profile.crop)
            geometry, reason = geometry_block(term, reference, axis_map, region)
            term_err = eval_geometry(term, "terminal", steps)
            record = build_capture_record(
                sample_id=f"{trial_id}__terminal",
                parent_id=trial_id,
                capture_session_id=trial_id.rsplit("__", 1)[0],
                split="unassigned",
                component=component,
                board_id=cell.board_id,
                target_instance_id=target_instance,
                reference_id=None if reference is None else reference.reference_id,
                control_source=f"model_{probe.model_id}",
                phase="terminal_probe_state",
                settled=final_settle.settled,
                obs=term,
                images=images,
                reference=reference,
                geometry=geometry,
                geometry_reason=reason,
                target_consistency=None,
                target_label_source="operator_observation_pending" if reference is None else "unassessed_autonomous_terminal",
                provenance={"trial_id": trial_id, "mode": mode, "stop_source": stop_source, "native_stop_fired": native_fired, "manual_stop_is_not_native_stop": True, "model_id": probe.model_id, "gripper_cap_profile": cap.to_dict(), "native_stop_rule": rule.to_dict(), "freshness": term.freshness, "state_timestamp_source": term.state_timestamp_source, "label_from": "measured_terminal_state", "mode_clients": rt.clients.mode, "package_version": PACKAGE_VERSION},
            )
            write_json(trial_dir / "terminal_record.json", record)
            with (trial_dir.parent.parent / "terminal_records.jsonl").open("a") as f:  # run root
                f.write(json.dumps(record) + "\n")
            if reference is not None and per_frame_errors:
                min_row = min(per_frame_errors, key=lambda r: r["translation_error_m"])
                geometry_summary = {
                    "reference_id": reference.reference_id,
                    "evaluator_only": True,
                    "minimum_translation_error_m": min_row["translation_error_m"],
                    "minimum_error_step": min_row["step"],
                    "minimum_error_inside_region": min_row["inside_region"],
                    "terminal": term_err,
                    "eligible_inspection_errors": inspection_errors,
                    "region_ever_reached_at_settled_boundary": any(r["inside_region"] for r in inspection_errors),
                    "frames_evaluated": len(per_frame_errors),
                }
            elif reference is None:
                geometry_summary = {"value": None, "reason": "reference_unbound_operator_observation_only"}
        except CellFault as exc:
            fault = fault or str(exc)
    else:
        geometry_summary = {"value": None, "reason": "hard_abort_no_terminal_capture"}
        journal.write("hard_abort_terminal_capture_skipped")

    if start_mode == "anchor":
        home = {"attempted": False, "ok": False, "reason": "reset_owned_by_session_after_saved_outcome", "settle": None}
    else:
        authorized = bool(home_after and not hard and fault is None and rt.confirm_motion("return to HOME and open the next-trial gate"))
        home = go_home(rt.clients.robot, rt.clients.obs, cell, ownership, stop_result=stop_result, pre_settle=final_settle, authorized=authorized, clock=rt.clock, sleep=rt.sleep).to_dict()
    journal.write("home", **home)
    outcome = TrialOutcome(trial_id=trial_id, mode=mode, component=component, stop_source=stop_source, steps=steps, queries=queries, native_stop_fired=native_fired, hard_abort=hard, fault=fault, stop=stop_result.to_dict() if stop_result else None, home=home, geometry_summary=geometry_summary, joystick_receipt=joystick_receipt, interventions=interventions, stale_events=stale_events)
    write_json(trial_dir / "trial.json", {**outcome.to_dict(), "board_id": cell.board_id, "target_instance_id": target_instance, "target_instance_attribution": "declared_in_cell" if target_instance is not None else "unknown_not_attributed", "prompt": prompt, "model_id": probe.model_id, "runtime_profile": rtp, "gripper_cap_profile": cap.to_dict(), "native_stop_rule": rule.to_dict(), "no_skill_executed": True, "hidden_reference_fed_to_policy": False, "policy_request_keys": list(POLICY_REQUEST_KEYS), **(trial_extra or {})})
    journal.write("trial_end", **outcome.to_dict())
    return outcome


def _recent_joints(frames_path: Path, obs: Observation) -> list[list[float]]:
    """Last recorded joints plus the current one, for a one-step settle estimate."""
    last: list[float] | None = None
    if frames_path.exists():
        lines = frames_path.read_text().splitlines()
        if lines:
            try:
                last = json.loads(lines[-1]).get("joint_positions")
            except json.JSONDecodeError:
                last = None
    return ([last] if last else []) + [obs.joint_positions]


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)


# ---------------------------------------------------------------------------
# Session (identity gate, trials, next-trial gate)
# ---------------------------------------------------------------------------


def run_session(
    rt: Runtime,
    *,
    probe: ProbeConfig,
    component: str,
    mode: str,
    trials: int,
    run_dir: Path,
    run_id: str,
    policy: PolicyTransport,
    reference: Reference | None,
    joystick_owner_factory: Callable[[], Any] | None,
    home_after: bool,
    save_all_native: bool,
) -> list[TrialOutcome]:
    registry = load_task_registry(probe.raw["task_registry_path"])
    if component not in registry:
        raise UnboundConfigError([f"component {component!r} has no native task prompt in the registry"])
    prompt = registry[component]

    # Served identity gate: before any motion, including HOME.
    served = policy.metadata()
    mismatches = verify_served_identity(served, probe)
    identity = {"served_metadata": served, "expected": probe.expected_server_metadata(), "mismatches": mismatches, "verified": not mismatches}
    write_json(run_dir / "served_identity.json", identity)
    rt.journal.write("served_identity", **identity)
    if mismatches:
        raise UnboundConfigError([f"served policy identity does not match the probe configuration: {m}" for m in mismatches])

    profile = rt.cell.component(component)
    manifest = {
        "schema_version": "terminal_heavy_probe_run.v1",
        "run_id": run_id,
        "mode": mode,
        "component": component,
        "board_id": rt.cell.board_id,
        "target_instance_id": profile.target_instance_id,
        "cell_id": rt.cell.cell_id,
        "prompt": prompt,
        "model": probe.raw["model"],
        "served_identity": identity,
        "runtime_profile": probe.runtime,
        "gripper_cap_profile": probe.gripper_cap().to_dict(),
        "native_stop_rule": probe.stop_rule(component).to_dict(),
        "reference_id": None if reference is None else reference.reference_id,
        "reference_hash": None if reference is None else reference.hash(),
        "reference_role": "evaluator_only_never_policy_input",
        "cell_config_hash": canonical_hash(rt.cell.raw),
        "probe_config_hash": canonical_hash(probe.raw),
        "clients_mode": rt.clients.mode,
        "package_version": PACKAGE_VERSION,
        "no_skill_executed": True,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    outcomes: list[TrialOutcome] = []
    for i in range(trials):
        trial_id = f"{run_id}__trial{i:03d}"
        owner = joystick_owner_factory() if (mode == "joystick_near" and joystick_owner_factory) else None
        outcome = run_trial(rt, probe=probe, component=component, mode=mode, trial_id=trial_id, trial_dir=run_dir / "trials" / trial_id, prompt=prompt, policy=policy, reference=reference, joystick_owner=owner, home_after=home_after, save_all_native=save_all_native)
        outcomes.append(outcome)
        if outcome.hard_abort or outcome.fault:
            rt.journal.write("session_halt", reason="hard_abort_or_fault_requires_operator", trial_id=trial_id)
            break
        if i + 1 < trials:
            if rt.live and not rt.operator.confirm(f"Trial {trial_id} done. Inspect the cell. Start next trial?", "NEXT"):
                rt.journal.write("session_halt", reason="operator_declined_next_trial")
                break
            rt.journal.write("next_trial_gate_passed", next_index=i + 1)
    write_json(run_dir / "session_summary.json", {"run_id": run_id, "trials": [o.to_dict() for o in outcomes], "manifest": manifest})
    return outcomes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m frontier_disassembly.probe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show-config", help="print the resolved runtime profile; optional read-only asset check")
    s.add_argument("--config", required=True)
    s.add_argument("--check-assets", action="store_true")
    r = sub.add_parser("run", help="run preliminary probe trials (no skill)")
    r.add_argument("--config", required=True)
    r.add_argument("--cell", required=True)
    r.add_argument("--component", required=True, choices=COMPONENTS)
    r.add_argument("--mode", required=True, choices=MODES)
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--reference", default=None, help="evaluator-only reference JSON; never passed to the policy")
    r.add_argument("--run-root", required=True)
    r.add_argument("--run-id", default=None)
    r.add_argument("--home-after", action="store_true", help="authorize a normal HOME after a clean trial")
    r.add_argument("--save-all-native", action="store_true")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--live", action="store_true")
    r.add_argument("--confirm-hardware", action="store_true")
    r.add_argument("--sim-policy", default="hold", choices=("hold", "drift", "stop_after_2", "fail", "wrong_identity"), help="fake policy behaviour in --sim")
    if os.environ.get(PROTOTYPE_SESSION_ENV) == "1":
        # UNPROMOTED PROTOTYPE (probe_session.py): hidden unless explicitly enabled. The selected
        # experiment-A entry is the donor-first adapter `python -m frontier_disassembly.experiment_a`.
        from . import probe_session  # noqa: WPS433 - late import avoids a cycle

        probe_session.add_parser(sub)
    return ap


def cmd_run(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, policy: PolicyTransport | None = None, joystick_owner_factory: Callable[[], Any] | None = None, sim_overrides: dict[str, Any] | None = None) -> int:
    probe = load_probe_config(args.config)
    probe.validate()
    cell = load_cell_config(args.cell)
    cell.validate([args.component])
    reference = load_reference(args.reference, expected_component=args.component) if args.reference else None
    run_id = args.run_id or new_run_id(f"probe_{args.component}_{args.mode}")
    run_dir = Path(args.run_root) / run_id
    if run_dir.exists():
        raise UnboundConfigError([f"run dir exists, refusing overwrite: {run_dir}"])
    run_dir.mkdir(parents=True)
    journal = Journal(run_dir / "journal.jsonl", clock=clock)
    rt = make_runtime(cell, [args.component], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=operator, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder)
    try:
        if policy is None:
            if args.live:
                srv = probe.raw["policy_server"]
                to = probe.runtime.get("policy_timeouts_s") or {}
                policy = LiveOpenPIPolicy(
                    str(srv["host"]), int(srv["port"]),
                    connect_timeout_s=float(to.get("connect", 10.0)),
                    metadata_timeout_s=float(to.get("metadata", 10.0)),
                    warmup_timeout_s=float(to.get("cold_start_inference", 120.0)),
                    infer_timeout_s=float(to.get("inference", 2.0)),
                )
            else:
                expected = probe.expected_server_metadata()
                wrong = {**expected, "model_id": "vanilla_sft_other_model"}
                policy = {
                    "hold": FakePolicy(expected, mode="hold"),
                    "drift": FakePolicy(expected, mode="drift"),
                    "stop_after_2": FakePolicy(expected, mode="hold", stop_after_queries=2),
                    "fail": FakePolicy(expected, fail_at_query=1),
                    "wrong_identity": FakePolicy(wrong, mode="hold"),
                }[args.sim_policy]
        if joystick_owner_factory is None and args.mode == "joystick_near":
            if args.live:
                from .cell import LiveJoystickOwner

                jp = cell.joystick_paths()
                joystick_owner_factory = lambda: LiveJoystickOwner(rt.clients.robot, jp["donor_root"], default_button_map=jp["default_button_map"], correction_button_map=jp["correction_button_map"], clock=clock, sleep=sleep)  # noqa: E731
            else:
                joystick_owner_factory = lambda: FakeJoystickOwner(rt.clients.robot, moves=[([0.02, 0.0, 0.0, 0.0, 0.0, 0.0], 0.5)])  # noqa: E731
        outcomes = run_session(rt, probe=probe, component=args.component, mode=args.mode, trials=args.trials, run_dir=run_dir, run_id=run_id, policy=policy, reference=reference, joystick_owner_factory=joystick_owner_factory, home_after=args.home_after, save_all_native=args.save_all_native)
    finally:
        rt.clients.close()
        if policy is not None:
            policy.close()
    print(json.dumps({"run_dir": str(run_dir), "trials": [o.to_dict() for o in outcomes]}, indent=2, default=_default))
    return 3 if any(o.hard_abort or o.fault for o in outcomes) else 0


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.cmd == "show-config":
            probe = load_probe_config(args.config)
            problems = probe.problems()
            out: dict[str, Any] = {"config": args.config, "problems": problems, "model_id": probe.raw.get("model", {}).get("model_id"), "runtime_profile": probe.raw.get("runtime_profile")}
            try:
                out["gripper_cap_profile"] = probe.gripper_cap().to_dict()
                out["native_stop_rules"] = {c: probe.stop_rule(c).to_dict() for c in COMPONENTS}
                out["expected_server_metadata"] = probe.expected_server_metadata()
            except (UnboundConfigError, KeyError):
                pass
            if args.check_assets:
                out["assets"] = check_assets(probe)
            print(json.dumps(out, indent=2))
            return 0 if not problems else 2
        if args.cmd == "run":
            return cmd_run(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "live_builder", "policy", "joystick_owner_factory", "sim_overrides")})
        if args.cmd == "session" and os.environ.get(PROTOTYPE_SESSION_ENV) == "1":
            from . import probe_session  # noqa: WPS433

            return probe_session.cmd_session(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "live_builder", "policy", "joystick_owner_factory", "sim_overrides")})
    except HardwareConfirmationRequired as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except UnboundConfigError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except CellFault as exc:
        print(f"FAULT: {exc}", file=sys.stderr)
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
