"""Static near-handoff capture for the local VLM judge.

Public CLI::

    python -m frontier_disassembly.capture --help
    python -m frontier_disassembly.capture bind-tcp ...        # run-fixed native TCP transform
    python -m frontier_disassembly.capture teach-reference ...
    python -m frontier_disassembly.capture plan ...
    python -m frontier_disassembly.capture run --session train_session ...
    python -m frontier_disassembly.capture verify ...
    python -m frontier_disassembly.capture config-plan / config-run ...   # v2 B (config_capture.py)
    python -m frontier_disassembly.capture expert ...                     # v2 manual raw SOURCE expert-approach recorder (expert.py)

``--sim`` uses in-memory fake clients and never touches a socket. ``--live``
requires ``--confirm-hardware`` and a fully bound cell/collection configuration;
every motion-dispatching step in live mode also requires a typed operator
confirmation.

Label path: geometry is computed from the **fixed repaired FK of measured
joints** for both the current state and the reference. The controller's
recorded TCP is preserved alongside as cross-check provenance and is the frame
in which motion targets are commanded. Labels never come from the commanded pose.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from . import __version__ as PACKAGE_VERSION
from .cell import (
    TRANSFORM_SCHEMA,
    CellConfig,
    CellFault,
    Clients,
    HardAbortRequested,
    HardwareConfirmationRequired,
    Journal,
    MotionOwnership,
    Observation,
    OperatorInput,
    ScriptedOperator,
    StdinOperator,
    StopResult,
    UnboundConfigError,
    bind_native_tcp_transform,
    build_live_clients,
    build_sim_clients,
    fresh_observation,
    go_home,
    hard_abort,
    is_unbound,
    load_cell_config,
    stop_and_release,
    wait_settled,
    write_json,
)
from .geometry import (
    COMPONENTS,
    COMPONENT_AXIS_NAMES,
    BoundTarget,
    ComponentBinding,
    FixedTcpTransform,
    GeometryError,
    PlannedOffset,
    approach_away_vector_base,
    bind_static_target,
    pose_discrepancy,
    pose_error,
    waypoints_lift_lateral_descend,
)

CAPTURE_SCHEMA = "judge_capture.v1"
COLLECTION_SCHEMA = "collection.v1"
REFERENCE_SCHEMA = "judge_reference.v1"
BOUND_PLAN_SCHEMA = "bound_static_plan.v1"
SPLITS: tuple[str, ...] = ("train", "calib", "test", "unassigned")
DERIVED_FULL_FRAME_SIZE = 256
RESIZE_FILTER_NAME = "PIL.Image.LANCZOS"  # same squash as donor run_inference._resize_rgb
LABEL_POSE_SOURCE = "fixed_fk_from_measured_joints"


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


@dataclass
class ImageRef:
    path: str
    sha256: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "width": self.width, "height": self.height}


def _as_rgb_uint8(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"{name} must be HxWx3, got shape {a.shape}")
    if a.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8 as received, got {a.dtype}")
    return a


def save_png_lossless(arr: Any, path: Path, run_root: Path, name: str = "image") -> ImageRef:
    """Save the array exactly as received (lossless PNG) and hash the file bytes."""
    a = _as_rgb_uint8(arr, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format="PNG", compress_level=1)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ImageRef(path=str(path.relative_to(run_root)), sha256=digest, width=int(a.shape[1]), height=int(a.shape[0]))


def derive_full_frame(arr: Any, size: int = DERIVED_FULL_FRAME_SIZE) -> np.ndarray:
    """Square LANCZOS squash of the whole frame, the archive/inference transform."""
    a = _as_rgb_uint8(arr, "full frame")
    return np.array(Image.fromarray(a).resize((size, size), Image.LANCZOS))


def derive_crop(arr: Any, center_px: Sequence[int], side_px: int, out_size: int = DERIVED_FULL_FRAME_SIZE) -> tuple[np.ndarray, dict[str, Any]]:
    """Crop a square of ``side_px`` native pixels around ``center_px`` then resize
    to ``out_size``. Refuses to upscale: ``side_px`` must be >= ``out_size``.
    A box that would leave the frame is shifted inside and the shift recorded."""
    a = _as_rgb_uint8(arr, "crop source")
    side = int(side_px)
    if side < out_size:
        raise ValueError(f"crop side {side} < output {out_size}: upscaling is not native detail")
    h, w = a.shape[:2]
    if side > min(h, w):
        raise ValueError(f"crop side {side} exceeds frame {w}x{h}")
    cx, cy = int(center_px[0]), int(center_px[1])
    x0 = min(max(cx - side // 2, 0), w - side)
    y0 = min(max(cy - side // 2, 0), h - side)
    box = (x0, y0, x0 + side, y0 + side)
    crop = a[y0:y0 + side, x0:x0 + side]
    if side != out_size:
        crop = np.array(Image.fromarray(crop).resize((out_size, out_size), Image.LANCZOS))
    meta = {
        "requested_center_px": [cx, cy],
        "native_box_xyxy": list(box),
        "shifted_to_fit": bool(x0 != cx - side // 2 or y0 != cy - side // 2),
        "side_px": side,
        "output_size": out_size,
        "scale": float(out_size) / float(side),
        "resize_filter": RESIZE_FILTER_NAME if side != out_size else "none",
    }
    return crop, meta


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


@dataclass
class Reference:
    raw: dict[str, Any]
    path: str = ""

    @property
    def reference_id(self) -> str:
        return str(self.raw["reference_id"])

    @property
    def component(self) -> str:
        return str(self.raw["component"])

    @property
    def tcp_pose6(self) -> list[float]:
        """Label reference G: fixed FK of the taught joints."""
        return [float(v) for v in self.raw["tcp_pose_fk"]]

    @property
    def command_pose6(self) -> list[float]:
        """Command reference: the controller TCP recorded at teach time."""
        return [float(v) for v in self.raw["tcp_pose_recorded"]]

    @property
    def joint_positions(self) -> list[float]:
        return [float(v) for v in self.raw["joint_positions"]]

    @property
    def target_instance_id(self) -> str:
        return str(self.raw["target_instance_id"])

    @property
    def board_id(self) -> str:
        return str(self.raw["board_id"])

    @property
    def transform_id(self) -> str:
        return str(self.raw["tcp_transform"]["transform_id"])

    def hash(self) -> str:
        return canonical_hash(self.raw)


def load_reference(path: str | Path, expected_component: str | None = None) -> Reference:
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"reference file not found: {p}"])
    raw = json.loads(p.read_text())
    problems = []
    if raw.get("schema_version") != REFERENCE_SCHEMA:
        problems.append(f"reference schema_version must be {REFERENCE_SCHEMA!r}")
    for key in ("reference_id", "component", "board_id", "target_instance_id", "tcp_pose_fk", "tcp_pose_recorded", "joint_positions", "tcp_transform"):
        if is_unbound(raw.get(key)):
            problems.append(f"reference.{key} unbound")
    for key in ("tcp_pose_fk", "tcp_pose_recorded"):
        if isinstance(raw.get(key), list) and len(raw[key]) != 6:
            problems.append(f"reference.{key} must have 6 values")
    if raw.get("method") == "last_recording_frame":
        problems.append("reference derived from a last recording frame is not accepted")
    if expected_component and raw.get("component") != expected_component:
        problems.append(f"reference component {raw.get('component')!r} != {expected_component!r}")
    if problems:
        raise UnboundConfigError(problems)
    return Reference(raw=raw, path=str(p))


# ---------------------------------------------------------------------------
# Collection configuration
# ---------------------------------------------------------------------------


@dataclass
class CollectionConfig:
    raw: dict[str, Any]
    path: str = ""

    def component_raw(self, component: str) -> dict[str, Any]:
        comps = self.raw.get("components") or {}
        if component not in comps:
            raise UnboundConfigError([f"collection.components.{component} missing"])
        return dict(comps[component])

    def binding(self, component: str, axis_map) -> ComponentBinding:
        c = self.component_raw(component)
        pb = c.get("plan_binding") or {}
        problems: list[str] = []
        for key in ("axis_1_component_axis", "axis_2_component_axis", "rotation_axis", "clearance_m"):
            if is_unbound(pb.get(key)):
                problems.append(f"collection.components.{component}.plan_binding.{key} unbound")
        scale = pb.get("scale_mm") or {}
        allowed = pb.get("allowed_mm") or {}
        for ax in COMPONENT_AXIS_NAMES:
            if is_unbound(scale.get(ax)):
                problems.append(f"collection.components.{component}.plan_binding.scale_mm.{ax} unbound")
            if is_unbound(allowed.get(ax)) or not (isinstance(allowed.get(ax), list) and len(allowed[ax]) == 2):
                problems.append(f"collection.components.{component}.plan_binding.allowed_mm.{ax} unbound")
        rr = pb.get("rotation_deg_range")
        if is_unbound(rr) or not (isinstance(rr, list) and len(rr) == 2):
            problems.append(f"collection.components.{component}.plan_binding.rotation_deg_range unbound")
        if problems:
            raise UnboundConfigError(problems)
        try:
            return ComponentBinding(
                component=component,
                axis_map=axis_map,
                axis_1_component_axis=str(pb["axis_1_component_axis"]),
                axis_2_component_axis=str(pb["axis_2_component_axis"]),
                scale_mm={ax: float(scale[ax]) for ax in COMPONENT_AXIS_NAMES},
                allowed_mm={ax: (float(allowed[ax][0]), float(allowed[ax][1])) for ax in COMPONENT_AXIS_NAMES},
                rotation_axis=str(pb["rotation_axis"]),
                rotation_deg_range=(float(rr[0]), float(rr[1])),
                clearance_m=float(pb["clearance_m"]),
                approach_away_min_mm=float(pb.get("approach_away_min_mm", 0.0)),
            )
        except GeometryError as exc:
            raise UnboundConfigError([f"collection.components.{component}.plan_binding: {exc}"]) from exc

    def split_for_session(self, session: str) -> str:
        mapping = self.raw.get("session_split_map") or {}
        if session not in mapping:
            raise UnboundConfigError([f"planned_session {session!r} has no entry in collection.session_split_map {sorted(mapping)}"])
        split = mapping[session]
        if split not in SPLITS:
            raise UnboundConfigError([f"session_split_map[{session}]={split!r} not in {SPLITS}"])
        return split

    def target_consistency_policy(self) -> dict[str, Any]:
        return dict(self.raw.get("target_consistency_policy") or {"mode": "unassessed"})

    def problems(self) -> list[str]:
        p: list[str] = []
        if self.raw.get("schema_version") != COLLECTION_SCHEMA:
            p.append(f"collection schema_version must be {COLLECTION_SCHEMA!r}")
        if is_unbound(self.raw.get("plan_csv")):
            p.append("collection.plan_csv unbound")
        if not isinstance(self.raw.get("session_split_map"), dict) or not self.raw["session_split_map"]:
            p.append("collection.session_split_map unbound")
        return p


def load_collection_config(path: str | Path) -> CollectionConfig:
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"collection config not found: {p}"])
    raw = json.loads(p.read_text())
    cfg = CollectionConfig(raw=raw, path=str(p))
    problems = cfg.problems()
    if problems:
        raise UnboundConfigError(problems)
    return cfg


# ---------------------------------------------------------------------------
# Plan loading and binding
# ---------------------------------------------------------------------------


def load_plan_rows(csv_path: str | Path, component: str) -> list[PlannedOffset]:
    p = Path(csv_path)
    if not p.exists():
        raise UnboundConfigError([f"plan csv not found: {p}"])
    rows: list[PlannedOffset] = []
    with p.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("component") != component:
                continue
            rows.append(PlannedOffset.from_csv_row(row))
    return rows


def bind_plan(rows: Sequence[PlannedOffset], binding: ComponentBinding, reference: Reference, workspace) -> list[BoundTarget]:
    """Targets are commanded in the controller TCP frame: bind against the recorded command pose."""
    return [bind_static_target(r, binding, reference.command_pose6, workspace) for r in rows]


def write_bound_plan(path: Path, targets: Sequence[BoundTarget], *, component: str, reference: Reference, binding: ComponentBinding, cell: CellConfig, collection: CollectionConfig, plan_csv: str) -> dict[str, Any]:
    sessions = sorted({t.planned_session for t in targets})
    doc = {
        "schema_version": BOUND_PLAN_SCHEMA,
        "component": component,
        "plan_csv": plan_csv,
        "plan_csv_sha256": file_hash(Path(plan_csv)) if Path(plan_csv).exists() else None,
        "reference_id": reference.reference_id,
        "reference_hash": reference.hash(),
        "command_reference_pose": reference.command_pose6,
        "label_reference_pose_fk": reference.tcp_pose6,
        "command_vs_label_reference": dict(zip(("translation_m", "rotation_rad"), pose_discrepancy(reference.command_pose6, reference.tcp_pose6))),
        "planned_sessions": sessions,
        "session_split_map": {s: collection.split_for_session(s) for s in sessions},
        "binding": {
            "axis_map": binding.axis_map.to_dict(),
            "axis_1_component_axis": binding.axis_1_component_axis,
            "axis_2_component_axis": binding.axis_2_component_axis,
            "scale_mm": binding.scale_mm,
            "allowed_mm": {k: list(v) for k, v in binding.allowed_mm.items()},
            "rotation_axis": binding.rotation_axis,
            "rotation_deg_range": list(binding.rotation_deg_range),
            "clearance_m": binding.clearance_m,
            "approach_away_min_mm": binding.approach_away_min_mm,
        },
        "cell_config_hash": canonical_hash(cell.raw),
        "collection_config_hash": canonical_hash(collection.raw),
        "counts": {
            "total": len(targets),
            "ok": sum(1 for t in targets if t.ok),
            "rejected": sum(1 for t in targets if not t.ok),
            "per_session": {s: sum(1 for t in targets if t.planned_session == s and t.ok) for s in sessions},
        },
        "targets": [t.to_dict() for t in targets],
        "note": "Scaled plan offsets were multiplied by bound per-axis mm scales and expressed on bound component axes of the goal frame. Preview mm columns were ignored. Targets are in the controller TCP frame of the recorded command reference.",
    }
    write_json(path, doc)
    return doc


def load_bound_plan(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"bound plan not found: {p}"])
    doc = json.loads(p.read_text())
    if doc.get("schema_version") != BOUND_PLAN_SCHEMA:
        raise UnboundConfigError([f"bound plan schema must be {BOUND_PLAN_SCHEMA!r}"])
    return doc


# ---------------------------------------------------------------------------
# Record builder (judge_capture.v1)
# ---------------------------------------------------------------------------


def build_capture_record(
    *,
    sample_id: str,
    parent_id: str,
    capture_session_id: str,
    split: str,
    component: str,
    board_id: str,
    target_instance_id: str,
    reference_id: str | None,
    control_source: str,
    phase: str,
    settled: bool,
    obs: Observation,
    images: dict[str, Any],
    reference: Reference | None,
    geometry: dict[str, Any] | None,
    geometry_reason: str | None,
    target_consistency: bool | None,
    target_label_source: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"split {split!r} not in {SPLITS}")
    return {
        "schema_version": CAPTURE_SCHEMA,
        "sample_id": sample_id,
        "parent_id": parent_id,
        "capture_session_id": capture_session_id,
        "split": split,
        "component": component,
        "board_id": board_id,
        "target_instance_id": target_instance_id,
        "reference_id": reference_id,
        "control_source": control_source,
        "phase": phase,
        "settled": bool(settled),
        "timestamp": obs.captured_at,
        "state_timestamp": obs.state_timestamp,
        "state_timestamp_source": obs.state_timestamp_source,
        "wrist_timestamp": obs.wrist_timestamp,
        "base_timestamp": obs.base_timestamp,
        "images": images,
        "joint_positions": list(obs.joint_positions),
        "gripper_raw": int(obs.gripper_raw),
        "tcp_pose": list(obs.tcp_pose6),
        "tcp_pose_source": LABEL_POSE_SOURCE if obs.tcp_pose_fk is not None else "recorded_controller_tcp_no_transform",
        "tcp_pose_recorded": list(obs.tcp_pose_recorded),
        "reference_tcp_pose": None if reference is None else reference.tcp_pose6,
        "reference_tcp_pose_recorded": None if reference is None else reference.command_pose6,
        "geometry": geometry if geometry is not None else {"value": None, "reason": geometry_reason or "unknown"},
        "target_consistency": target_consistency,
        "target_label_source": target_label_source,
        "provenance": provenance,
    }


def geometry_block(obs: Observation, reference: Reference | None, axis_map, region) -> tuple[dict[str, Any] | None, str | None]:
    """Geometry from the fixed-FK label poses (measured joints vs taught joints)."""
    if reference is None:
        return None, "reference_unbound"
    if obs.tcp_pose_fk is None:
        return None, "no_fixed_tcp_transform_for_fk_label"
    try:
        err = pose_error(obs.tcp_pose_fk, reference.tcp_pose6, axis_map, region)
    except GeometryError as exc:
        return None, f"geometry_error:{exc}"
    d = err.to_dict()
    return {
        "translation_error_m": d["translation_error_m"],
        "rotation_error_rad": d["rotation_error_rad"],
        "error_base_m": d["error_base_m"],
        "error_goal_m": d["error_goal_m"],
        "correction_tool_m": d["correction_tool_m"],
        "floor_ok": d["floor_ok"],
        "label_pose_source": LABEL_POSE_SOURCE,
        "detail": {k: v for k, v in d.items() if k not in ("translation_error_m", "rotation_error_rad", "error_base_m", "error_goal_m", "correction_tool_m", "floor_ok")},
    }, None


def save_observation_images(obs: Observation, run_root: Path, sample_id: str, crop_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Native lossless saves plus declared 256 derivations from the same arrays."""
    native_dir = run_root / "images" / "native"
    derived_dir = run_root / "images" / "derived"
    wrist = save_png_lossless(obs.wrist_rgb, native_dir / f"{sample_id}__wrist.png", run_root, "wrist_native")
    base = save_png_lossless(obs.base_rgb, native_dir / f"{sample_id}__base.png", run_root, "base_native")
    derived: dict[str, Any] = {
        "transform": "square_squash",
        "resize_filter": RESIZE_FILTER_NAME,
        "output_size": DERIVED_FULL_FRAME_SIZE,
        "wrist_full": save_png_lossless(derive_full_frame(obs.wrist_rgb), derived_dir / f"{sample_id}__wrist_full{DERIVED_FULL_FRAME_SIZE}.png", run_root).to_dict(),
        "base_full": save_png_lossless(derive_full_frame(obs.base_rgb), derived_dir / f"{sample_id}__base_full{DERIVED_FULL_FRAME_SIZE}.png", run_root).to_dict(),
    }
    if crop_cfg and not is_unbound(crop_cfg.get("center_px")) and not is_unbound(crop_cfg.get("side_px")):
        crop_arr, crop_meta = derive_crop(obs.wrist_rgb, crop_cfg["center_px"], int(crop_cfg["side_px"]))
        ref = save_png_lossless(crop_arr, derived_dir / f"{sample_id}__wrist_crop{DERIVED_FULL_FRAME_SIZE}.png", run_root)
        derived["wrist_crop"] = {**ref.to_dict(), **crop_meta, "source": "same_native_wrist_frame"}
    else:
        derived["wrist_crop"] = None
    return {"wrist_native": wrist.to_dict(), "base_native": base.to_dict(), "derived": derived}


# ---------------------------------------------------------------------------
# Runtime context
# ---------------------------------------------------------------------------


@dataclass
class Runtime:
    cell: CellConfig
    clients: Clients
    operator: OperatorInput
    journal: Journal
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    live: bool = False
    transform: FixedTcpTransform | None = None
    _last_wrist_ts: float = 0.0
    _last_base_ts: float = 0.0

    def observe(self) -> Observation:
        motion = self.cell.motion()
        obs = fresh_observation(
            self.clients.obs,
            self.clients.cameras,
            last_wrist_ts=self._last_wrist_ts,
            last_base_ts=self._last_base_ts,
            max_wait_s=motion.fresh_obs_max_wait_s,
            max_age_s=motion.stale_max_age_s,
            clock=self.clock,
            sleep=self.sleep,
            robot_for_tcp_raw=self.clients.robot,
            transform=self.transform,
        )
        self._last_wrist_ts = max(self._last_wrist_ts, obs.wrist_timestamp)
        self._last_base_ts = max(self._last_base_ts, obs.base_timestamp)
        return obs

    def confirm_motion(self, what: str) -> bool:
        """Live mode: the operator's Enter before dispatching motion. Sim: always true."""
        if not self.live:
            return True
        return self.operator.confirm(f"[LIVE] About to dispatch: {what}", "GO")


def make_runtime(
    cell: CellConfig,
    components: Sequence[str],
    *,
    sim: bool,
    live: bool,
    confirm_hardware: bool,
    journal: Journal,
    operator: OperatorInput | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    sim_overrides: dict[str, Any] | None = None,
    live_builder: Callable[..., Clients] = build_live_clients,
    require_transform: bool = True,
) -> Runtime:
    if sim == live:
        raise UnboundConfigError(["choose exactly one of --sim or --live"])
    if live:
        # Order: confirmation, then validation, then (and only then) clients.
        if not confirm_hardware:
            raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
        cell.validate(components, require_transform=require_transform)
        clients = live_builder(cell, components, confirm_hardware=True)
        op = operator or StdinOperator()
    else:
        cell.validate(components, require_transform=True)
        clients = build_sim_clients(cell, clock=clock, **(sim_overrides or {}))
        op = operator or ScriptedOperator()
    transform = cell.tcp_transform() if (not live or require_transform) else None
    journal.write("runtime_ready", mode=clients.mode, components=list(components), package_version=PACKAGE_VERSION, transform_id=None if transform is None else transform.transform_id)
    return Runtime(cell=cell, clients=clients, operator=op, journal=journal, clock=clock, sleep=sleep, live=live, transform=transform)


# ---------------------------------------------------------------------------
# Joystick ownership helper (shared by teach-reference and the probe)
# ---------------------------------------------------------------------------


def run_joystick_owner(rt: Runtime, ownership: MotionOwnership, joystick_owner: Any) -> dict[str, Any]:
    """Give motion to the joystick owner, wait for its finish, then stop/release.

    A ``q`` during ownership runs the full stop stack and raises ``CellFault``;
    a failed ``speed_stop`` also raises so no later step treats the arm as
    released. The receipt records that the owner closed and the map restored.
    """
    ownership.acquire("joystick")
    receipt: dict[str, Any] | None = None
    hard = False
    stop: StopResult | None = None
    try:
        receipt = joystick_owner.run_until_finish(rt.operator, rt.journal)
    except HardAbortRequested as exc:
        hard = True
        stop = hard_abort(rt.clients.robot)
        rt.journal.write("hard_abort", **stop.to_dict(), during="joystick_ownership")
        raise CellFault(f"hard abort during joystick ownership: {exc}") from exc
    finally:
        if not hard:
            stop = stop_and_release(rt.clients.robot, "joystick", sleep=rt.sleep)
            rt.journal.write("joystick_owner_closed", **stop.to_dict(), receipt=receipt)
            ownership.release("joystick")
        else:
            ownership.release("joystick", reason="hard_abort_unparked")
    assert stop is not None
    if not stop.ok:
        raise CellFault(f"joystick owner stop/release failed: {stop.errors}")
    return {**(receipt or {}), "stop": stop.to_dict(), "joystick_owner_closed": True}


# ---------------------------------------------------------------------------
# Bounded synchronous moveL legs (session reset routes, v2 config collection)
# ---------------------------------------------------------------------------


def execute_linear_legs(rt: Runtime, ownership: MotionOwnership, legs: Sequence[tuple[str, Sequence[float]]], *, tag: str, poll_keys: bool = True) -> dict[str, Any]:
    """Execute operator-bound waypoint legs with the same primitive, timeout,
    settle-receipt and stop conventions as the static capture run.

    Every waypoint is admitted against the workspace BEFORE any motion. Operator
    keys are polled between legs only (a synchronous primitive cannot be
    preempted; the physical e-stop remains the real preemption): ``q`` = full
    stop stack, ``s`` = stop after the current leg. Never homes, never retries.

    With ``motion.blend_radius_m`` > 0 and two or more legs, all legs are ONE
    blended ``move_linear_path`` (blend on every waypoint but the last), then one
    settle, one ``route_path`` event and one key poll after the whole path.
    """
    motion = rt.cell.motion()
    workspace = rt.cell.workspace()
    out: dict[str, Any] = {"tag": tag, "legs_requested": [[n, [float(v) for v in p]] for n, p in legs], "receipts": [], "fault": None, "hard_abort": False, "operator_stop": False, "stop": None, "ok": False}
    outside = [n for n, p in legs if not workspace.contains(list(p)[:3])]
    if outside:
        out["fault"] = f"waypoint_outside_workspace:{outside}"
        rt.journal.write("route_refused_before_motion", tag=tag, reason=out["fault"])
        return out
    if motion.blend_radius_m > 0 and len(legs) >= 2:
        # Safe by construction: a blend arc lies inside the convex hull of its two
        # segments, so a rise->lateral or lateral->descend corner never dips below
        # the clearance plane the unblended legs keep.
        # UR refuses a blend radius that is not smaller than half of either adjacent segment ("blend radius too large" stops
        # the program), and B's legs can be millimetres long (a cpu_fan descent is 8 mm): clamp every blend to 45 % of the
        # shorter neighbouring segment, 0 where a segment is degenerate. The segment before the first waypoint starts at the TCP now.
        pts = [np.asarray(rt.clients.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:3]] + [np.asarray(p, dtype=float)[:3] for _, p in legs]
        seg = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(legs))]  # seg[i] ends at waypoint i
        def blend(i: int) -> float:
            if i == len(legs) - 1:
                return 0.0
            shortest = min(seg[i], seg[i + 1])
            return 0.0 if shortest < 1e-3 else min(motion.blend_radius_m, 0.45 * shortest)
        path = [[*(float(v) for v in p), motion.linear_speed, motion.linear_accel, blend(i)] for i, (_, p) in enumerate(legs)]
        moves = [("route_path", "path_not_settled:" + "+".join(n for n, _ in legs), {"legs": [n for n, _ in legs], "waypoints": path},
                  lambda: rt.clients.robot.move_linear_path(path, asynchronous=False))]
    else:
        moves = [("route_leg", f"leg_not_settled:{n}", {"leg": n, "requested_pose": [float(v) for v in p]},
                  lambda p=p: rt.clients.robot.move_linear(np.asarray(p, dtype=float), speed=motion.linear_speed, accel=motion.linear_accel, asynchronous=False)) for n, p in legs]
    uncertain = False
    ownership.acquire("script")
    stop: StopResult | None = None
    try:
        for event, not_settled, what, command in moves:
            t0 = rt.clock()
            try:
                command()
                status = "returned"
            except Exception as exc:  # noqa: BLE001
                status = f"exception:{type(exc).__name__}:{exc}"
            elapsed = rt.clock() - t0
            timed_out = elapsed > motion.primitive_timeout_s
            settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
            receipt = {**what, "status": status, "elapsed_s": elapsed, "exceeded_primitive_timeout": timed_out, "settle": settle.to_dict()}
            out["receipts"].append(receipt)
            rt.journal.write(event, tag=tag, **receipt)
            if status != "returned" or timed_out:
                out["fault"] = status if status != "returned" else "primitive_timeout"
                uncertain = True
                break
            if not settle.settled:
                out["fault"] = not_settled
                break
            key = rt.operator.poll() if poll_keys else None
            if key == "q":
                out["hard_abort"] = True
                break
            if key == "s":
                out["operator_stop"] = True
                break
    except KeyboardInterrupt:
        out["hard_abort"] = True
    except Exception as exc:  # noqa: BLE001
        out["fault"] = f"{type(exc).__name__}:{exc}"
        uncertain = True
    finally:
        if out["hard_abort"]:
            stop = hard_abort(rt.clients.robot)
            rt.journal.write("hard_abort", tag=tag, **stop.to_dict())
        else:
            stop = stop_and_release(rt.clients.robot, ownership.owner, sleep=rt.sleep, motion_uncertain=uncertain)
            rt.journal.write("stop_release", tag=tag, **stop.to_dict())
        if ownership.owner == "script":
            if stop.ok:
                ownership.release("script")
            else:
                rt.journal.write("ownership_retained_unparked", owner="script", reason="stop_not_confirmed", tag=tag)
    out["stop"] = stop.to_dict()
    out["ok"] = bool(out["fault"] is None and not out["hard_abort"] and not out["operator_stop"] and stop.ok and len(out["receipts"]) == len(moves))
    return out


# ---------------------------------------------------------------------------
# Bind the native TCP transform (acquisition binding)
# ---------------------------------------------------------------------------


def bind_tcp(rt: Runtime, *, transform_id: str, out_path: Path, note: str) -> dict[str, Any]:
    """Measure one settled, fresh (q, controller TCP) pair and persist X.

    This binds the TCP convention in force on the controller right now as the
    run-fixed transform. It is not a repair and reinterprets no old data.
    """
    if out_path.exists():
        raise UnboundConfigError([f"refusing to overwrite existing transform {out_path}"])
    settle = wait_settled(rt.clients.obs, rt.cell.motion().settle, clock=rt.clock, sleep=rt.sleep)
    rt.journal.write("bind_tcp_settle", **settle.to_dict())
    if not settle.settled:
        raise CellFault("robot did not settle; transform not bound")
    if rt.live and not rt.operator.confirm(f"[LIVE] Bind the controller's current TCP convention as transform {transform_id!r}?", "BIND"):
        raise CellFault("operator declined transform binding")
    obs = rt.observe()
    if not obs.fresh:
        raise CellFault(f"observation not fresh: {obs.freshness}")
    X = bind_native_tcp_transform(obs.joint_positions, obs.tcp_pose_recorded, transform_id=transform_id, source_note=note)
    check = pose_discrepancy(fk_tcp(obs.joint_positions, X), obs.tcp_pose_recorded)
    doc = {
        "schema_version": TRANSFORM_SCHEMA,
        **X.to_dict(),
        "bound_from": {
            "joint_positions": obs.joint_positions,
            "tcp_pose_recorded": obs.tcp_pose_recorded,
            "tcp_pose_raw_live": obs.tcp_pose_raw_live,
            "state_timestamp": obs.state_timestamp,
            "captured_at": obs.captured_at,
            "settle": settle.to_dict(),
            "mode": rt.clients.mode,
        },
        "self_check": {"translation_m": check[0], "rotation_rad": check[1]},
        "binding_kind": "controller_native_tcp_at_acquisition_time",
        "package_version": PACKAGE_VERSION,
    }
    write_json(out_path, doc)
    rt.journal.write("bind_tcp_saved", path=str(out_path), transform_id=transform_id)
    return doc


def fk_tcp(joints: Sequence[float], X: FixedTcpTransform) -> list[float]:
    from .geometry import fk_tcp_pose6

    return [float(v) for v in fk_tcp_pose6(joints, X)]


# ---------------------------------------------------------------------------
# Teach reference
# ---------------------------------------------------------------------------


def teach_reference(
    rt: Runtime,
    *,
    component: str,
    reference_id: str,
    out_path: Path,
    method: str,
    joystick_owner: Any | None = None,
) -> dict[str, Any]:
    """Capture the confirmed current settled state as reference G.

    Stores both the fixed-FK label pose (from measured joints) and the recorded
    controller TCP (command frame). No recording frame is ever picked implicitly.
    """
    if component not in COMPONENTS:
        raise UnboundConfigError([f"unknown component {component!r}"])
    if out_path.exists():
        raise UnboundConfigError([f"refusing to overwrite existing reference {out_path}"])
    if rt.transform is None:
        raise UnboundConfigError(["a bound tcp_transform is required to teach a reference (run `capture bind-tcp` first)"])
    profile = rt.cell.component(component)
    ownership = MotionOwnership(rt.journal)
    rt.journal.write("teach_begin", component=component, reference_id=reference_id, method=method)

    joystick_receipt: dict[str, Any] | None = None
    if method == "joystick":
        if joystick_owner is None:
            raise UnboundConfigError(["joystick method requires a joystick owner (sim: FakeJoystickOwner; live: LiveJoystickOwner)"])
        joystick_receipt = run_joystick_owner(rt, ownership, joystick_owner)
    elif method != "capture_current":
        raise UnboundConfigError([f"unknown teach method {method!r}"])

    settle = wait_settled(rt.clients.obs, rt.cell.motion().settle, clock=rt.clock, sleep=rt.sleep)
    rt.journal.write("teach_settle", **settle.to_dict())
    if not settle.settled:
        raise CellFault("robot did not settle; reference not captured")
    if rt.live and not rt.operator.confirm(
        f"[LIVE] Capture current settled state as reference {reference_id!r} for {component}?", "TEACH"
    ):
        rt.journal.write("teach_declined")
        raise CellFault("operator declined reference capture")
    obs = rt.observe()
    if not obs.fresh:
        rt.journal.write("teach_stale_observation", **obs.freshness)
        raise CellFault(f"observation not fresh: {obs.freshness}")

    ref_root = out_path.parent
    sample_id = f"{reference_id}__teach"
    images = save_observation_images(obs, ref_root, sample_id, profile.crop)
    disc_t, disc_r = pose_discrepancy(obs.tcp_pose_fk, obs.tcp_pose_recorded)
    doc = {
        "schema_version": REFERENCE_SCHEMA,
        "reference_id": reference_id,
        "component": component,
        "board_id": rt.cell.board_id,
        "source_config_id": rt.cell.source_config_id,
        "target_instance_id": profile.target_instance_id,
        "cell_id": rt.cell.cell_id,
        "method": method,
        "taught_at": obs.captured_at,
        "joint_positions": obs.joint_positions,
        "gripper_raw": obs.gripper_raw,
        "tcp_pose_fk": obs.tcp_pose_fk,
        "tcp_pose_recorded": obs.tcp_pose_recorded,
        "tcp_pose_raw_live": obs.tcp_pose_raw_live,
        "label_pose_source": LABEL_POSE_SOURCE,
        "command_pose_source": "recorded_controller_tcp_at_camera_time",
        "fk_vs_recorded": {"translation_m": disc_t, "rotation_rad": disc_r, "note": "cross-check between label FK and recorded controller TCP"},
        "tcp_transform": rt.transform.to_dict(),
        "settle": settle.to_dict(),
        "freshness": obs.freshness,
        "state_timestamp": obs.state_timestamp,
        "state_timestamp_source": obs.state_timestamp_source,
        "images": images,
        "joystick_receipt": joystick_receipt,
        "axis_map": profile.axis_map().to_dict(),
        "region": profile.region().to_dict(),
        "crop": profile.crop,
        "mode": rt.clients.mode,
        "package_version": PACKAGE_VERSION,
    }
    write_json(out_path, doc)
    rt.journal.write("teach_saved", path=str(out_path), reference_hash=canonical_hash(doc))
    return doc


# ---------------------------------------------------------------------------
# Static capture run
# ---------------------------------------------------------------------------


@dataclass
class RunSummary:
    run_id: str
    run_dir: str
    planned_session: str
    split: str
    requested: int
    completed: int
    skipped_completed_before: int
    rejected_targets: int
    stop_reason: str
    hard_abort: bool
    fault: str | None
    stop: dict[str, Any] | None
    home: dict[str, Any] | None
    unsettled_records: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def completed_pose_ids(run_dir: Path) -> set[str]:
    rec = run_dir / "records.jsonl"
    done: set[str] = set()
    if rec.exists():
        for line in rec.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = (d.get("provenance") or {}).get("plan_pose_id")
            if pid:
                done.add(pid)
    return done


def select_session(bound_plan: dict[str, Any], requested: str | None) -> str:
    sessions = sorted({t["planned_session"] for t in bound_plan["targets"]})
    if requested is None:
        if len(sessions) == 1:
            return sessions[0]
        raise UnboundConfigError([f"bound plan contains several planned sessions {sessions}; one actual capture run covers exactly one, pass --session"])
    if requested not in sessions:
        raise UnboundConfigError([f"--session {requested!r} not in bound plan sessions {sessions}"])
    return requested


def execute_static_run(
    rt: Runtime,
    *,
    run_dir: Path,
    run_id: str,
    component: str,
    reference: Reference,
    collection: CollectionConfig,
    bound_plan: dict[str, Any],
    session: str | None,
    max_poses: int | None,
    resume: bool,
    home_after: bool,
) -> RunSummary:
    profile = rt.cell.component(component)
    axis_map = profile.axis_map()
    region = profile.region()
    transform = rt.transform
    if transform is None:
        raise UnboundConfigError(["bound tcp_transform required for FK labels"])
    motion = rt.cell.motion()
    workspace = rt.cell.workspace()
    if bound_plan.get("component") != component:
        raise UnboundConfigError([f"bound plan component {bound_plan.get('component')!r} != {component!r}"])
    if bound_plan.get("reference_hash") != reference.hash():
        raise UnboundConfigError(["bound plan was built against a different reference (hash mismatch); re-run plan"])
    if reference.transform_id != transform.transform_id:
        raise UnboundConfigError([f"reference transform {reference.transform_id!r} != run transform {transform.transform_id!r}"])
    planned_session = select_session(bound_plan, session)
    split = collection.split_for_session(planned_session)

    records_path = run_dir / "records.jsonl"
    manifests_dir = run_dir / "manifests"
    if resume:
        prior = json.loads((run_dir / "run_manifest.json").read_text())
        if prior.get("planned_session") != planned_session:
            raise UnboundConfigError([f"resume session {planned_session!r} != run's session {prior.get('planned_session')!r}"])
    done = completed_pose_ids(run_dir) if resume else set()
    targets = [BoundTarget(**{k: v for k, v in t.items() if k != "ok"}) for t in bound_plan["targets"] if t["planned_session"] == planned_session]
    executable = [t for t in targets if t.ok]
    rejected = len(targets) - len(executable)
    todo = [t for t in executable if t.plan_pose_id not in done]
    if max_poses is not None:
        todo = todo[: max(0, int(max_poses))]

    manifest = {
        "schema_version": "judge_capture_run.v1",
        "run_id": run_id,
        "mode": rt.clients.mode,
        "component": component,
        "planned_session": planned_session,
        "split": split,
        "board_id": rt.cell.board_id,
        "target_instance_id": profile.target_instance_id,
        "reference_id": reference.reference_id,
        "reference_hash": reference.hash(),
        "reference_snapshot": reference.raw,
        "cell_config_snapshot": rt.cell.raw,
        "cell_config_hash": canonical_hash(rt.cell.raw),
        "collection_config_snapshot": collection.raw,
        "collection_config_hash": canonical_hash(collection.raw),
        "component_profile_hash": canonical_hash(profile.raw),
        "tcp_transform": transform.to_dict(),
        "label_pose_source": LABEL_POSE_SOURCE,
        "bound_plan_counts": bound_plan.get("counts"),
        "requested_this_session": len(todo),
        "resume": resume,
        "package_version": PACKAGE_VERSION,
        "started_at": rt.clock(),
    }
    write_json(run_dir / "run_manifest.json", manifest)
    rt.journal.write("run_begin", run_id=run_id, component=component, planned_session=planned_session, split=split, requested=len(todo), rejected_targets=rejected, resume=resume)

    ownership = MotionOwnership(rt.journal)
    approach_base = approach_away_vector_base(reference.command_pose6, axis_map)
    completed = 0
    unsettled = 0
    stop_reason = "plan_exhausted"
    hard = False
    fault: str | None = None
    motion_uncertain = False
    stop_result: StopResult | None = None
    final_settle = None

    def poll_operator() -> str | None:
        key = rt.operator.poll()
        if key in ("s", "q"):
            rt.journal.write("operator_key", key=key)
        return key

    try:
        if todo:
            if not rt.confirm_motion(f"set gripper {profile.gripper_capture_raw} and begin {len(todo)} static poses for {component} ({planned_session})"):
                stop_reason = "operator_declined_start"
                todo = []
            else:
                ownership.acquire("script")
                rt.clients.robot.set_gripper_speed(profile.gripper_speed)
                rt.clients.robot.set_gripper(profile.gripper_capture_raw)
        for target in todo:
            key = poll_operator()
            if key == "q":
                stop_reason = "hard_abort_operator"
                hard = True
                break
            if key == "s":
                stop_reason = "operator_stop"
                break
            rt.journal.write("pose_begin", plan_pose_id=target.plan_pose_id, requested_pose=target.target_pose6, offsets_mm=target.offsets_mm, rotation_deg=target.rotation_deg)
            current = [float(v) for v in np.asarray(rt.clients.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
            legs = waypoints_lift_lateral_descend(current, target.target_pose6, approach_base, bound_plan["binding"]["clearance_m"])
            receipts: list[dict[str, Any]] = []
            leg_fault = None
            for leg_name, pose in legs:
                if not workspace.contains(pose[:3]):
                    leg_fault = f"waypoint_outside_workspace:{leg_name}"
                    break
                t0 = rt.clock()
                try:
                    rt.clients.robot.move_linear(np.asarray(pose), speed=motion.linear_speed, accel=motion.linear_accel, asynchronous=False)
                    status = "returned"
                except Exception as exc:  # noqa: BLE001
                    status = f"exception:{type(exc).__name__}:{exc}"
                elapsed = rt.clock() - t0
                timed_out = elapsed > motion.primitive_timeout_s
                settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
                receipt = {"leg": leg_name, "requested_pose": pose, "status": status, "elapsed_s": elapsed, "exceeded_primitive_timeout": timed_out, "settle": settle.to_dict()}
                receipts.append(receipt)
                rt.journal.write("motion_receipt", plan_pose_id=target.plan_pose_id, **receipt)
                if status != "returned" or timed_out:
                    leg_fault = status if status != "returned" else "primitive_timeout"
                    motion_uncertain = True
                    break
                if poll_operator() == "q":
                    leg_fault = "hard_abort_operator"
                    break
            if leg_fault:
                if leg_fault == "hard_abort_operator":
                    stop_reason = leg_fault
                    hard = True
                    break
                fault = leg_fault
                stop_reason = "fault"
                break
            final_leg_settle = receipts[-1]["settle"]
            settled = bool(final_leg_settle["settled"])
            if not settled:
                unsettled += 1
            obs = rt.observe()
            if not obs.fresh:
                rt.journal.write("stale_observation", plan_pose_id=target.plan_pose_id, **obs.freshness)
                fault = f"stale_observation:{obs.freshness['reasons']}"
                stop_reason = "fault"
                break
            sample_id = f"{run_id}__{target.plan_pose_id}"
            images = save_observation_images(obs, run_dir, sample_id, profile.crop)
            geometry, reason = geometry_block(obs, reference, axis_map, region)
            tc, tc_source = _target_consistency(geometry, collection.target_consistency_policy())
            disc_t, disc_r = pose_discrepancy(obs.tcp_pose_fk, obs.tcp_pose_recorded)
            record = build_capture_record(
                sample_id=sample_id,
                parent_id=f"{reference.reference_id}:{planned_session}",
                capture_session_id=run_id,
                split=split,
                component=component,
                board_id=rt.cell.board_id,
                target_instance_id=profile.target_instance_id,
                reference_id=reference.reference_id,
                control_source="scripted_static_offset",
                phase="static_near_handoff",
                settled=settled,
                obs=obs,
                images=images,
                reference=reference,
                geometry=geometry,
                geometry_reason=reason,
                target_consistency=tc,
                target_label_source=tc_source,
                provenance={
                    "run_id": run_id,
                    "plan_pose_id": target.plan_pose_id,
                    "planned_session": planned_session,
                    "requested_pose": target.target_pose6,
                    "requested_pose_frame": "controller_tcp_of_recorded_command_reference",
                    "requested_offsets_mm": target.offsets_mm,
                    "requested_rotation_deg": target.rotation_deg,
                    "label_pose_source": LABEL_POSE_SOURCE,
                    "tcp_pose_raw_live": obs.tcp_pose_raw_live,
                    "fk_vs_recorded": {"translation_m": disc_t, "rotation_rad": disc_r},
                    "tcp_transform_id": transform.transform_id,
                    "tcp_transform_hash": canonical_hash(transform.to_dict()),
                    "reference_hash": reference.hash(),
                    "component_profile_hash": canonical_hash(profile.raw),
                    "cell_config_hash": canonical_hash(rt.cell.raw),
                    "collection_config_hash": canonical_hash(collection.raw),
                    "freshness": obs.freshness,
                    "state_timestamp_source": obs.state_timestamp_source,
                    "motion_receipts": receipts,
                    "label_from": "measured_settled_state_not_command",
                    "mode": rt.clients.mode,
                    "package_version": PACKAGE_VERSION,
                },
            )
            with records_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
            write_json(manifests_dir / f"{sample_id}.json", record)
            completed += 1
            rt.journal.write("record_written", plan_pose_id=target.plan_pose_id, sample_id=sample_id, settled=settled)
    except CellFault as exc:
        fault = str(exc)
        stop_reason = "fault"
        motion_uncertain = True
    except Exception as exc:  # noqa: BLE001 - every fault becomes evidence
        fault = f"{type(exc).__name__}:{exc}"
        stop_reason = "fault"
        motion_uncertain = True
    finally:
        if hard:
            stop_result = hard_abort(rt.clients.robot)
            rt.journal.write("hard_abort", **stop_result.to_dict())
        else:
            stop_result = stop_and_release(rt.clients.robot, ownership.owner, sleep=rt.sleep, motion_uncertain=motion_uncertain)
            rt.journal.write("stop_release", **stop_result.to_dict())
        if ownership.owner == "script":
            if stop_result.ok:
                ownership.release("script")
            else:
                rt.journal.write("ownership_retained_unparked", owner="script", reason="stop_not_confirmed")

    home: dict[str, Any] | None = None
    if not hard and fault is None:
        try:
            final_settle = wait_settled(rt.clients.obs, motion.settle, clock=rt.clock, sleep=rt.sleep)
        except CellFault as exc:
            fault = str(exc)
    authorized = bool(home_after and not hard and fault is None and rt.confirm_motion("return to HOME"))
    home_res = go_home(
        rt.clients.robot,
        rt.clients.obs,
        rt.cell,
        ownership,
        stop_result=stop_result,
        pre_settle=final_settle,
        authorized=authorized,
        clock=rt.clock,
        sleep=rt.sleep,
    )
    home = home_res.to_dict()
    rt.journal.write("home", **home)
    summary = RunSummary(
        run_id=run_id,
        run_dir=str(run_dir),
        planned_session=planned_session,
        split=split,
        requested=len(todo),
        completed=completed,
        skipped_completed_before=len(done),
        rejected_targets=rejected,
        stop_reason=stop_reason,
        hard_abort=hard,
        fault=fault,
        stop=stop_result.to_dict() if stop_result else None,
        home=home,
        unsettled_records=unsettled,
    )
    manifest.update({"ended_at": rt.clock(), "summary": summary.to_dict()})
    write_json(run_dir / "run_manifest.json", manifest)
    rt.journal.write("run_end", **summary.to_dict())
    return summary


def _target_consistency(geometry: dict[str, Any] | None, policy: dict[str, Any]) -> tuple[bool | None, str]:
    mode = policy.get("mode", "unassessed")
    if mode == "declared_instance_within_d_hat" and geometry is not None:
        max_d = float(policy.get("max_d_hat", 1.0))
        d = geometry["detail"]["normalized_error"]
        if d <= max_d:
            return True, f"scripted_offset_from_declared_reference_within_d_hat<={max_d}"
        return None, f"scripted_offset_beyond_d_hat>{max_d}_unassessed"
    return None, "unassessed_scripted_offset"


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


def verify_run(run_dir: Path) -> dict[str, Any]:
    records = run_dir / "records.jsonl"
    out: dict[str, Any] = {"run_dir": str(run_dir), "records": 0, "images_checked": 0, "sha_mismatch": [], "missing": [], "schema_bad": 0, "sessions": set(), "splits": set()}
    if not records.exists():
        out["missing"].append("records.jsonl")
        out["ok"] = False
        out["sessions"], out["splits"] = [], []
        return out
    for line in records.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out["records"] += 1
        if rec.get("schema_version") != CAPTURE_SCHEMA:
            out["schema_bad"] += 1
        out["sessions"].add(rec["provenance"].get("planned_session"))
        out["splits"].add(rec.get("split"))
        for key in ("wrist_native", "base_native"):
            ref = rec["images"][key]
            p = run_dir / ref["path"]
            if not p.exists():
                out["missing"].append(ref["path"])
                continue
            out["images_checked"] += 1
            if file_hash(p) != ref["sha256"]:
                out["sha_mismatch"].append(ref["path"])
    out["sessions"], out["splits"] = sorted(out["sessions"]), sorted(out["splits"])
    out["single_acquisition_session"] = len(out["sessions"]) <= 1 and len(out["splits"]) <= 1
    out["ok"] = not out["sha_mismatch"] and not out["missing"] and out["schema_bad"] == 0 and out["single_acquisition_session"]
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_mode_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="in-memory fake robot/cameras; no sockets")
    g.add_argument("--live", action="store_true", help="real T1/T2 clients; needs --confirm-hardware and a bound config")
    p.add_argument("--confirm-hardware", action="store_true", help="explicit operator confirmation that live hardware use is intended")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m frontier_disassembly.capture", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bind-tcp", help="bind the controller's current native TCP convention as the run-fixed transform file")
    b.add_argument("--cell", required=True)
    b.add_argument("--transform-id", required=True)
    b.add_argument("--out", required=True, help="transform JSON path; reference it from cell.tcp_transform.path")
    b.add_argument("--note", default="bound from measured q + controller TCP at acquisition")
    _add_mode_args(b)

    t = sub.add_parser("teach-reference", help="capture the confirmed current settled state as reference G")
    t.add_argument("--cell", required=True)
    t.add_argument("--component", required=True, choices=COMPONENTS)
    t.add_argument("--reference-id", required=True)
    t.add_argument("--out", required=True, help="output reference JSON path (refuses overwrite)")
    t.add_argument("--method", default="capture_current", choices=("capture_current", "joystick"))
    _add_mode_args(t)

    pl = sub.add_parser("plan", help="bind the dimensionless static plan to bounded targets (no motion, no clients)")
    pl.add_argument("--cell", required=True)
    pl.add_argument("--collection", required=True)
    pl.add_argument("--component", required=True, choices=COMPONENTS)
    pl.add_argument("--plan-csv", default=None, help="defaults to collection.plan_csv")
    pl.add_argument("--reference", required=True)
    pl.add_argument("--out", required=True)

    r = sub.add_parser("run", help="execute bound static poses of ONE planned session, settle, capture, record")
    r.add_argument("--cell", required=True)
    r.add_argument("--collection", required=True)
    r.add_argument("--component", required=True, choices=COMPONENTS)
    r.add_argument("--reference", required=True)
    r.add_argument("--bound-plan", required=True)
    r.add_argument("--session", default=None, help="planned_session to capture in this run (required when the plan has several)")
    r.add_argument("--run-root", required=True)
    r.add_argument("--run-id", default=None)
    r.add_argument("--resume", default=None, help="existing run dir to resume (skips completed plan_pose_ids)")
    r.add_argument("--max-poses", type=int, default=None, help="commissioning limit on poses this session")
    r.add_argument("--home-after", action="store_true", help="authorize a normal HOME after a clean stop")
    _add_mode_args(r)

    v = sub.add_parser("verify", help="check records against image hashes and single-session rule")
    v.add_argument("--run-dir", required=True)

    # v2 entries (explicit new modes; v1 plan/run/--session and their records are unchanged)
    from . import config_capture, expert  # noqa: WPS433 - late import avoids a cycle

    config_capture.add_parsers(sub, _add_mode_args)
    expert.add_parser(sub, _add_mode_args)
    return ap


def cmd_bind_tcp(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, sim_overrides: dict[str, Any] | None = None) -> int:
    cell = load_cell_config(args.cell)
    out = Path(args.out)
    journal = Journal(out.parent / f"{out.stem}.journal.jsonl", clock=clock)
    # The transform is what we are about to bind: validate everything else.
    cell.validate([], require_transform=False)
    if args.sim:
        # Sim needs a transform to simulate a controller; a sim bind reads back the configured one.
        cell.validate([], require_transform=True)
    rt = make_runtime(cell, [], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=operator, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder, require_transform=False)
    try:
        doc = bind_tcp(rt, transform_id=args.transform_id, out_path=out, note=args.note)
    finally:
        rt.clients.close()
    print(json.dumps({"transform_id": doc["transform_id"], "path": str(out), "translation_m": doc["translation_m"], "rotvec_rad": doc["rotvec_rad"], "self_check": doc["self_check"]}, indent=2))
    return 0


def cmd_teach(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, joystick_owner: Any | None = None, sim_overrides: dict[str, Any] | None = None) -> int:
    cell = load_cell_config(args.cell)
    out = Path(args.out)
    journal = Journal(out.parent / f"{out.stem}.journal.jsonl", clock=clock)
    cell.validate([args.component])
    rt = make_runtime(cell, [args.component], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=operator, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder)
    try:
        doc = teach_reference(rt, component=args.component, reference_id=args.reference_id, out_path=out, method=args.method, joystick_owner=joystick_owner)
    finally:
        rt.clients.close()
    print(json.dumps({"reference_id": doc["reference_id"], "path": str(out), "tcp_pose_fk": doc["tcp_pose_fk"], "tcp_pose_recorded": doc["tcp_pose_recorded"], "settled": doc["settle"]["settled"]}, indent=2))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    cell = load_cell_config(args.cell)
    cell.validate([args.component], require_reference=False)
    collection = load_collection_config(args.collection)
    reference = load_reference(args.reference, expected_component=args.component)
    profile = cell.component(args.component)
    binding = collection.binding(args.component, profile.axis_map())
    plan_csv = args.plan_csv or collection.raw.get("plan_csv")
    rows = load_plan_rows(plan_csv, args.component)
    if not rows:
        raise UnboundConfigError([f"no plan rows for component {args.component!r} in {plan_csv}"])
    targets = bind_plan(rows, binding, reference, cell.workspace())
    doc = write_bound_plan(Path(args.out), targets, component=args.component, reference=reference, binding=binding, cell=cell, collection=collection, plan_csv=str(plan_csv))
    print(json.dumps({"out": args.out, "planned_sessions": doc["planned_sessions"], **doc["counts"]}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, sim_overrides: dict[str, Any] | None = None) -> int:
    cell = load_cell_config(args.cell)
    cell.validate([args.component], require_reference=False)
    collection = load_collection_config(args.collection)
    reference = load_reference(args.reference, expected_component=args.component)
    bound_plan = load_bound_plan(args.bound_plan)
    run_root = Path(args.run_root)
    if args.resume:
        run_dir = Path(args.resume)
        if not (run_dir / "run_manifest.json").exists():
            raise UnboundConfigError([f"--resume target has no run_manifest.json: {run_dir}"])
        run_id = json.loads((run_dir / "run_manifest.json").read_text())["run_id"]
        resume = True
    else:
        run_id = args.run_id or new_run_id(f"cap_{args.component}")
        run_dir = run_root / run_id
        if run_dir.exists():
            raise UnboundConfigError([f"run dir exists, refusing overwrite: {run_dir} (use --resume)"])
        run_dir.mkdir(parents=True)
        resume = False
    journal = Journal(run_dir / "journal.jsonl", clock=clock)
    rt = make_runtime(cell, [args.component], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=operator, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder)
    try:
        summary = execute_static_run(rt, run_dir=run_dir, run_id=run_id, component=args.component, reference=reference, collection=collection, bound_plan=bound_plan, session=args.session, max_poses=args.max_poses, resume=resume, home_after=args.home_after)
    finally:
        rt.clients.close()
    print(json.dumps(summary.to_dict(), indent=2))
    if summary.hard_abort or summary.fault:
        return 3
    return 0


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    common = {k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "live_builder", "sim_overrides")}
    try:
        if args.cmd == "bind-tcp":
            return cmd_bind_tcp(args, **common)
        if args.cmd == "teach-reference":
            return cmd_teach(args, **common, **{k: v for k, v in injected.items() if k == "joystick_owner"})
        if args.cmd == "plan":
            return cmd_plan(args)
        if args.cmd == "run":
            return cmd_run(args, **common)
        if args.cmd == "verify":
            print(json.dumps(verify_run(Path(args.run_dir)), indent=2))
            return 0
        if args.cmd in ("config-plan", "config-run"):
            from . import config_capture  # noqa: WPS433

            return config_capture.dispatch(args, **common)
        if args.cmd == "expert":
            from . import expert  # noqa: WPS433

            return expert.cmd_expert(args, **common, **{k: v for k, v in injected.items() if k in ("joystick_owner_factory", "observer_builder")})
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
