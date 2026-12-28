"""Experiment B: AUTOMATIC nearby collection around a taught reference (thin adapter).

    source-board placement/config  ->  component  ->  automatic nearby collection

    python -m frontier_disassembly.experiment_b teach --config configs/experiment_b.example.json --config-id config_001 --board-id boardA --component cpu_fan --out G.json (--sim | --live --confirm-hardware)
    python -m frontier_disassembly.experiment_b run   --config configs/experiment_b.example.json --config-id config_001 --component cpu_fan --reference G.json --num-positions 20 --output-root data/b_raw (--dry-run | --sim | --live --confirm-hardware)
    python -m frontier_disassembly.experiment_b run   ... --reference G.json --num-positions 20 --shell ...   (static visits in the outside shell)
    python -m frontier_disassembly.experiment_b run   --config configs/experiment_b.example.json --config-id config_001 --component cpu_fan --reference G.json --mode approach --num-excursions 10 --output-root data/b_raw [--seed S] [--ledger L] (--dry-run | --sim | --live --confirm-hardware)
    python -m frontier_disassembly.experiment_b run   ... --mode approach --num-excursions 5 --shell ...   (correction excursions: every start in the shell ring, own ledger cell)
    python -m frontier_disassembly.experiment_b bind-workspace --config configs/experiment_b.json --reference G_cpu.json   (workspace_bounds from the taught cpu G)
    python -m frontier_disassembly.experiment_b teach-all --config configs/experiment_b.json --config-id config_001 --board-id boardA --out-dir refs/config_001 (--sim | --live --confirm-hardware)   (teach all five in the order cpu_fan, ram, connector, graphic_card, cpu, skipping existing references, then bind workspace_bounds)
    python -m frontier_disassembly.experiment_b collect --config configs/experiment_b.json --config-id config_001 --board-id boardA --refs refs/config_001 --output-root data/b_raw [--ledger L] (--dry-run | --sim | --live --confirm-hardware)   (per component in that order: transfer, approach and shell runs for what the ledger says remains, then remove the part and press Enter)

The original collection pipeline (authenticated, see ``ORIGINAL_PIPELINE``) is
SEA-VLA ``scripts/run_collection.py``: ``FrameRecorder`` (camera-arrival AND
trigger, robot state snapped to the camera time via ``get_observations_at``),
``EpisodeBuffer`` and ``DatasetWriter`` (one ``frame_NNNN.pkl`` per frame plus
``episode_meta.json`` under ``<root>/<component>/episode_<MMDD_HHMMSS>/``). This
module imports that script unchanged and only adds

* the automatic position sequence: positions are drawn (seeded uniform) INSIDE
  the component's X/Y/Z intervals (mm, relative to the taught reference G; v2
  configs: x/y in G's horizontal tool frame, rotated by G's yaw about base Z;
  v1 configs: robot-base x/y, never rotated, read only for old records: both run modes need a v2 config; z is always base Z).
  ENDPOINTS are only ever inside that region (never widened). The TRANSFER
  between endpoints implements rise -> align -> descend with three
  ``moveL`` legs: LIFT base +Z by 0.10 m (current orientation kept), LATERAL to
  the endpoint's XY at ``max(z_current, z_target) + 0.10`` (G's orientation is
  adopted on THIS leg), DESCEND purely vertically onto the endpoint. The lifted
  waypoints may sit above the region; every waypoint of every planned transfer
  must lie inside ``workspace_bounds`` (checked before the first motion).
  PROVENANCE: ONLY the 0.10 m lift and the moveL speed/accel (0.05 m/s, 0.1 m/s^2)
  are donor-proven (the collection-runtime's run_collection.py, read-only citation,
  never imported; SEA-VLA run_stage_b_pre_collection.py, where the value
  is read from). The original run_collection.py has no lift constant. The
  lateral-at-height and vertical-descent legs are NOT donor behaviour: they
  implement rise-align-descend using this project's v1
  lift-lateral-descend pattern (geometry.waypoints_lift_lateral_descend semantics).
  START: the arm's XY must already be inside the region's XY footprint
  around G (the interval box, or the RAM strip footprint, in the same frame);
  otherwise the run is refused before any motion (exit 2), because the donor's
  0.10 m lift is proven only as a vertical retreat, not as a cross-board transit
  height. The start z is free (the lift handles height). After ``teach`` the arm is at G, which is
  inside. Orientation is G's; the rotation difference between the start pose and
  G is shown before the first leg. RAM is a strip (long axis in G's horizontal
  tool frame, v1: base frame; half-length, half-width, z range) and is NEVER run as a
  plain box. Automatic motion is refused until every needed value of the component is
  bound (``configs/experiment_b.example.json`` binds all five components' tool-frame
  regions; ``workspace_bounds`` stays UNBOUND until measured);
* a THIRD view per frame: ``wrist_roi_rgb`` = ``native_wrist[95:450,555:1180]``
  cut from the very array the donor recorder received (``_build_frame`` gets the
  native frame before its 256x256 resize), stored resized to
  256x256 (``experiment_b_roi.resize_wrist_roi``, the size the policy consumes; the
  355x625 crop was 63% of every frame file), with its source wrist timestamp, the
  bbox and the sample identity. No extra camera read. The original pair
  (base, wrist) and their donor-resized pixels are unchanged;
* static mode, v3: with a v2 reference the gripper is set to the config's ``components.<c>.gripper_raw`` and verified
  first (as in approach mode; the reference's gripper values are records only), and ``board_id`` is recorded
  (null for a v1 reference). Each visit's settled hold lasts ``recording.hold_goal_s`` (and at least ``hold_frames`` frames) and stores ``keyframes.per_hold`` native pairs plus
  one ``judge_capture.v1`` row per keyframe in ``records.jsonl``. ``--shell`` (needs the component's bound
  ``shell_mm`` and ``shell_min_height_mm``) puts the endpoints in the ring ``shell_mm`` outside the region's XY,
  z from ``shell_min_height_mm`` to ``approach_clearance_mm`` above G, flagged ``inside_success_region: false``;
* labelling: every STORED frame carries ``phase = "b_auto_interval_sampling"``,
  ``control_source = "scripted_b_interval"`` and its sample/target identity.
  This is deliberately NOT one of the donor's teleop/skill/correction phases (the
  unchanged converter treats "teleop" as positive planner BC).

Motion, stop and workspace behaviour reuse the existing project primitives
(``capture.execute_linear_legs``: workspace admission of every waypoint, settle
receipt, ``s`` stop / ``q`` full stop stack after the current leg (approach mode:
also at the end of a hold and before each episode), never homes, never
retries). Speeds come from the config ``motion`` block (the existing 0.05 m/s,
0.1 m/s^2). Unknown physical values are UNBOUND and are never guessed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import random
import re
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import __version__ as PACKAGE_VERSION
from .capture import Runtime, execute_linear_legs
from .cell import (
    CellConfig,
    CellFault,
    Clients,
    FakeRobot,
    HardwareConfirmationRequired,
    Journal,
    MotionOwnership,
    OperatorInput,
    ReadOnlyObsView,
    TerminalOperator,
    UnboundConfigError,
    assert_src_root,
    hard_abort,
    is_unbound,
    wait_settled,
    write_json,
)
from .experiment_b_keyframes import KeyframePolicy, KeyframeWriter
from .experiment_b_roi import WRIST_ROI_BBOX_XYXY, WRIST_ROI_SOURCE, WRIST_ROI_STORED_SHAPE, crop_wrist_roi, resize_wrist_roi, third_view_description
from .geometry import FixedTcpTransform, GeometryError, WorkspaceBounds, pose6_to_matrix, rotation_geodesic_rad

CONFIG_SCHEMAS = ("experiment_b.v1", "experiment_b.v2")
REFERENCE_SCHEMAS = ("experiment_b_reference.v1", "experiment_b_reference.v2")
RUN_SCHEMA = "experiment_b_run.v1"
COMPONENTS: tuple[str, ...] = ("cpu_fan", "ram", "connector", "graphic_card", "cpu")
COMPONENT_ORDER: tuple[str, ...] = ("cpu_fan", "ram", "connector", "graphic_card", "cpu")  # the disassembly order of teach-all and collect
REMOVAL_ZONES = {"cpu_fan": "yellow", "ram": "blue", "connector": "yellow", "graphic_card": "green"}  # the zone each skill's absolute rows encode; cpu is only collected
GRAPHIC_CARD_DIRECT_EXEC = {"verify_at_wp_idx": 2, "grasp_threshold": 220, "grasp_settle_s": 2.0, "first_absolute_use_movej": True}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
AXES: tuple[str, str, str] = ("x", "y", "z")
SAMPLING_PHASE = "b_auto_interval_sampling"
CONTROL_SOURCE = "scripted_b_interval"
DONOR_LIFT_SOURCE = ("scripts/run_stage_b_pre_collection.py", "POST_TRIAL_LIFT_Z_M")  # authenticated 0.10 m rise
TRANSFER_PROVENANCE = {
    "donor_proven": "the 0.10 m lift (the collection-runtime's run_collection.py, cited read-only, never imported; SEA-VLA run_stage_b_pre_collection.py, read from here) and the moveL speed/accel 0.05 m/s, 0.1 m/s^2",
    "operator_described_project_pattern": "lateral-at-height and vertical-descent legs implement rise -> align -> descend using this project's accepted v1 lift-lateral-descend pattern (geometry.waypoints_lift_lateral_descend semantics); NOT donor unchanged",
    "original_pipeline_note": "the original SEA-VLA run_collection.py has no lift constant and no automatic positioning",
}
NATIVE_WRIST_SHAPE = (720, 1280, 3)
# The donor recorder only records while its phase is one of ITS valid phases. "skill" is used purely as the
# open-gate token for the donor recorder; every recorded frame is relabelled SAMPLING_PHASE at the buffer seam.
RECORDER_GATE_PHASE = "skill"
ORIGINAL_PIPELINE = {
    "entry": "scripts/run_collection.py",
    "recorder": "FrameRecorder.run (native wrist/base read), _build_frame (LANCZOS 256 resize)",
    "storage": "src/data/dataset_writer.py DatasetWriter.save_unified_episode_from_frames: <root>/<component>/episode_<MMDD_HHMMSS>/frame_NNNN.pkl + episode_meta.json",
    "buffer": "src/data/episode_buffer.py EpisodeBuffer",
    "view_order": ["base", "wrist"],
}
CONFIG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
TELEOP_GRIPPER_SPEED = 80  # donor SEA-VLA scripts/run_collection.py TELEOP_GRIPPER_SPEED (a test pins it to the donor source)


# ---------------------------------------------------------------------------
# Config, intervals, sampling (pure)
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        raw = json.loads(p.read_text())
    except FileNotFoundError as exc:
        raise UnboundConfigError([f"experiment B config not found: {p}"]) from exc
    except json.JSONDecodeError as exc:
        raise UnboundConfigError([f"experiment B config is not valid JSON: {exc}"]) from exc
    if not isinstance(raw, dict) or raw.get("schema_version") not in CONFIG_SCHEMAS:
        raise UnboundConfigError([f"config schema_version must be one of {list(CONFIG_SCHEMAS)!r}"])
    return raw


def require_v2_config(cfg: dict[str, Any], mode: str) -> None:
    """Both run modes need a v2 config; v1 is read only for old records."""
    if cfg["schema_version"] != "experiment_b.v2":
        raise UnboundConfigError([f"--mode {mode} needs an experiment_b.v2 config, got {cfg['schema_version']!r}"])


def check_config_id(config_id: str) -> str:
    if not CONFIG_ID_RE.match(config_id or ""):
        raise UnboundConfigError([f"config id {config_id!r} must match {CONFIG_ID_RE.pattern}"])
    return config_id


def _pair(v: Any) -> tuple[float, float] | None:
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in v):
        return float(v[0]), float(v[1])
    return None


def component_geometry(cfg: dict[str, Any], component: str) -> tuple[dict[str, Any] | None, list[str]]:
    """The bound region of one component (mm, relative to G), or what is unbound/invalid.

    cpu_fan / connector / graphic_card / cpu: ``intervals_mm`` {x,y,z} -> a box.
    ram: ``strip`` {long_axis_tool x|y, half_length_mm, half_width_mm, z_mm} -> an elongated strip along that
    axis (v1 configs spell the key ``long_axis_base``); a ram entry with ``intervals_mm`` and no ``strip`` key (a region
    taught in the frontier session) is a box like the others. Nothing is defaulted; the taught reference (offset 0)
    must lie inside. Every returned geometry carries ``axis_frame``: ``"tool"`` for v2 configs (x/y in G's
    horizontal tool frame), ``"base"`` for v1 configs (robot-base x/y).
    """
    comps = cfg.get("components") or {}
    if component not in COMPONENTS:
        return None, [f"unknown component {component!r}"]
    if component not in comps:
        return None, [f"components.{component} missing from the experiment B config"]
    problems: list[str] = []
    is_v1 = cfg.get("schema_version") == "experiment_b.v1"
    axis_frame = "base" if is_v1 else "tool"
    if component == "ram" and ("strip" in comps[component] or "intervals_mm" not in comps[component]):
        st = comps[component].get("strip") or {}
        pre = "components.ram.strip"
        axis_key = "long_axis_base" if is_v1 else "long_axis_tool"
        long_axis = st.get(axis_key)
        if is_unbound(long_axis):
            problems.append(f"{pre}.{axis_key} UNBOUND ({axis_frame} direction of the RAM slot, x or y, not supplied)")
        elif long_axis not in ("x", "y"):
            problems.append(f"{pre}.{axis_key} must be 'x' or 'y' (a {axis_frame}-frame axis)")
        half: dict[str, float] = {}
        for key in ("half_length_mm", "half_width_mm"):
            v = st.get(key)
            if is_unbound(v):
                problems.append(f"{pre}.{key} UNBOUND")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                problems.append(f"{pre}.{key} must be a positive number")
            else:
                half[key] = float(v)
        z = st.get("z_mm")
        zr = None
        if is_unbound(z):
            problems.append(f"{pre}.z_mm UNBOUND (base-Z range)")
        else:
            zr = _pair(z)
            if zr is None or zr[0] > zr[1] or not (zr[0] <= 0.0 <= zr[1]):
                problems.append(f"{pre}.z_mm must be [min_mm, max_mm] containing the taught reference (0)")
        if problems:
            return None, problems
        return {"kind": "strip", "long_axis": long_axis, "axis_frame": axis_frame, "half_length_mm": half["half_length_mm"], "half_width_mm": half["half_width_mm"], "z_mm": zr}, []
    raw = comps[component].get("intervals_mm") or {}
    out: dict[str, tuple[float, float]] = {}
    for ax in AXES:
        v = raw.get(ax)
        if is_unbound(v):
            problems.append(f"components.{component}.intervals_mm.{ax} UNBOUND (interval along robot-base {ax.upper()} not supplied)")
            continue
        pr = _pair(v)
        if pr is None:
            problems.append(f"components.{component}.intervals_mm.{ax} must be [min_mm, max_mm]")
        elif pr[0] > pr[1]:
            problems.append(f"components.{component}.intervals_mm.{ax} has min > max")
        elif not (pr[0] <= 0.0 <= pr[1]):
            problems.append(f"components.{component}.intervals_mm.{ax}={list(pr)} does not contain the taught reference (offset 0)")
        else:
            out[ax] = pr
    return ({"kind": "box", "axis_frame": axis_frame, "intervals_mm": out} if not problems else None), problems


def geometry_bounds_mm(geom: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Axis-aligned bounds of the allowed region in its own ``axis_frame`` (for records and checks)."""
    if geom["kind"] == "box":
        return dict(geom["intervals_mm"])
    long_axis = geom["long_axis"]
    short_axis = "y" if long_axis == "x" else "x"
    return {long_axis: (-geom["half_length_mm"], geom["half_length_mm"]), short_axis: (-geom["half_width_mm"], geom["half_width_mm"]), "z": tuple(geom["z_mm"])}


def sample_offsets_mm(geom: dict[str, Any], n: int, seed: int) -> list[dict[str, float]]:
    """``n`` offsets (in the geometry's ``axis_frame``) drawn uniformly inside the region (deterministic for a seed)."""
    if n < 1:
        raise UnboundConfigError(["--num-positions must be >= 1"])
    bounds = geometry_bounds_mm(geom)
    rng = random.Random(int(seed))
    return [{ax: float(min(max(rng.uniform(*bounds[ax]), bounds[ax][0]), bounds[ax][1])) for ax in AXES} for _ in range(n)]


def target_pose(reference_pose6: Sequence[float], offset_mm: dict[str, float], geom: dict[str, Any] | None = None) -> list[float]:
    """G plus the offset, x/y in ``geom["axis_frame"]`` (``None``: base frame, for v1 callers); orientation is G's."""
    from .experiment_b_approach import offset_pose  # that module imports this one

    return offset_pose(reference_pose6, offset_mm, axis_frame="base" if geom is None else geom["axis_frame"])


def donor_constant(donor_root: str | Path, name: str = DONOR_LIFT_SOURCE[1], script: str = DONOR_LIFT_SOURCE[0]) -> float:
    """Read an authenticated donor constant WITHOUT importing the donor script (no copy, no execution)."""
    import ast

    path = Path(donor_root) / script
    try:
        tree = ast.parse(path.read_text())
    except OSError as exc:
        raise UnboundConfigError([f"cannot read donor constant {name} from {path}: {exc}"]) from exc
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            v = ast.literal_eval(node.value)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return float(v)
    raise UnboundConfigError([f"donor constant {name} not found in {path}"])


def transfer_legs(current_pose6: Sequence[float], target_pose6: Sequence[float], lift_m: float) -> list[tuple[str, list[float]]]:
    """Rise -> align -> descend, three moveL legs (never moveJ), all along base axes.

    ``lift``: base +Z by exactly ``lift_m`` from the current pose, current orientation kept.
    ``lateral``: to the target XY at ``max(z_current, z_target) + lift_m``, adopting G's orientation on THIS leg.
    ``descend``: purely vertical (x, y and orientation constant) onto the endpoint.
    Only the 0.10 m lift and the moveL speeds are donor-proven; the lateral and descend legs implement
    rise-align-descend using the project's accepted v1 ``geometry.waypoints_lift_lateral_descend`` pattern (lateral
    height raised to max(current, target) so the lateral leg never starts or ends below the lifted height).
    """
    if not (math.isfinite(lift_m) and lift_m > 0):
        raise GeometryError("lift must be positive")
    cur = np.asarray(current_pose6, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target_pose6, dtype=np.float64).reshape(-1)
    if cur.size != 6 or tgt.size != 6 or not (np.all(np.isfinite(cur)) and np.all(np.isfinite(tgt))):
        raise GeometryError("poses must be 6 finite numbers")
    lift = cur.copy()
    lift[2] = cur[2] + lift_m
    lateral = tgt.copy()
    lateral[2] = max(cur[2], tgt[2]) + lift_m
    return [("lift", [float(v) for v in lift]), ("lateral", [float(v) for v in lateral]), ("descend", [float(v) for v in tgt])]


def plan_transfers(start_pose6: Sequence[float], targets: Sequence[Sequence[float]], lift_m: float) -> list[list[tuple[str, list[float]]]]:
    """All planned transfers, chained (each starts where the previous endpoint is), for the pre-motion admission."""
    cur = list(start_pose6)
    out = []
    for t in targets:
        out.append(transfer_legs(cur, t, lift_m))
        cur = list(t)
    return out


def start_xy_inside(start_pose6: Sequence[float], G_pose6: Sequence[float], bounds_xy_mm: dict[str, Sequence[float]], axis_frame: str) -> tuple[bool, list[float]]:
    """Is the start's XY offset from G, expressed in ``axis_frame``, inside ``bounds_xy_mm``? (z is free: the lift handles height.)"""
    from .experiment_b_approach import g_yaw_rad  # that module imports this one

    d = (np.asarray(start_pose6[:2], dtype=np.float64) - np.asarray(G_pose6[:2], dtype=np.float64)) * 1000.0
    if axis_frame == "tool":
        yaw = g_yaw_rad(G_pose6)
        c, s = math.cos(yaw), math.sin(yaw)
        d = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    ok = all(bounds_xy_mm[a][0] <= d[i] <= bounds_xy_mm[a][1] for i, a in enumerate(("x", "y")))
    return ok, [float(v) for v in d]


def rotation_difference_deg(start_pose6: Sequence[float], reference_pose6: Sequence[float]) -> float:
    """Geodesic angle between the start orientation and G's (the first leg adopts G's orientation)."""
    return float(math.degrees(rotation_geodesic_rad(pose6_to_matrix(start_pose6)[:3, :3], pose6_to_matrix(reference_pose6)[:3, :3])))


def run_problems(cfg: dict[str, Any], component: str) -> tuple[list[str], dict[str, Any] | None]:
    """Everything that must be bound before ANY automatic motion for this component."""
    geom, problems = component_geometry(cfg, component)
    try:
        WorkspaceBounds.from_dict(cfg.get("workspace_bounds") or {})
    except GeometryError as exc:
        problems.append(f"workspace_bounds: {exc}")
    motion = cfg.get("motion") or {}
    for key in ("linear_speed", "linear_accel", "primitive_timeout_s"):
        v = motion.get(key)
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0):
            problems.append(f"motion.{key} must be a positive number")
    for key in ("host", "port", "obs_port"):
        if is_unbound((cfg.get("robot") or {}).get(key)):
            problems.append(f"robot.{key} unbound")
    for cam in ("wrist", "base"):
        for key in ("host", "port"):
            if is_unbound(((cfg.get("cameras") or {}).get(cam) or {}).get(key)):
                problems.append(f"cameras.{cam}.{key} unbound")
    native = (cfg.get("cameras") or {}).get("native") or {}
    if (native.get("height"), native.get("width")) != NATIVE_WRIST_SHAPE[:2]:
        problems.append(f"cameras.native must declare {NATIVE_WRIST_SHAPE[1]}x{NATIVE_WRIST_SHAPE[0]} (the ROI rectangle is defined on it)")
    return problems, geom


def shell_problems(comp_cfg: dict[str, Any], comp: str) -> list[str]:
    """Why ``--shell`` cannot run for this component (unbound shell values, ``shell_mm <= 0``, floor above the clearance)."""
    unbound = [k for k in ("shell_mm", "shell_min_height_mm", "approach_clearance_mm") if is_unbound(comp_cfg.get(k))]
    problems = [f"--shell needs components.{comp}.{k} (UNBOUND)" for k in unbound]
    if not unbound and comp_cfg["shell_mm"] <= 0:
        problems.append(f"components.{comp}.shell_mm={comp_cfg['shell_mm']} must be > 0")
    if not unbound and comp_cfg["shell_min_height_mm"] > comp_cfg["approach_clearance_mm"]:
        problems.append(f"components.{comp}.shell_min_height_mm={comp_cfg['shell_min_height_mm']} must be <= approach_clearance_mm={comp_cfg['approach_clearance_mm']}")
    return problems


def load_reference(path: str | Path, config_id: str, component: str, expected_mode: str | None, *, require_v2: bool = False) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise UnboundConfigError([f"reference file not found: {p}"])
    raw = json.loads(p.read_text())
    problems = []
    if raw.get("schema_version") not in REFERENCE_SCHEMAS:
        problems.append(f"reference schema_version must be one of {list(REFERENCE_SCHEMAS)!r} (taught with `experiment_b teach`)")
    elif require_v2 and raw["schema_version"] != REFERENCE_SCHEMAS[1]:
        problems.append(f"approach mode needs a {REFERENCE_SCHEMAS[1]!r} reference (board_id, gripper_raw): re-teach with --board-id")
    if raw.get("config_id") != config_id:
        problems.append(f"reference config_id {raw.get('config_id')!r} != {config_id!r}: a new placement needs its own taught reference")
    if raw.get("component") != component:
        problems.append(f"reference component {raw.get('component')!r} != {component!r}")
    pose = raw.get("tcp_pose")
    if not (isinstance(pose, list) and len(pose) == 6 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)):
        problems.append("reference tcp_pose must be 6 finite numbers")
    if expected_mode is not None and raw.get("mode") != expected_mode:
        problems.append(f"reference was taught in {raw.get('mode')!r} mode; a {expected_mode} run needs a {expected_mode}-taught reference")
    if problems:
        raise UnboundConfigError(problems)
    raw["_hash"] = hashlib.sha256(json.dumps({k: v for k, v in raw.items() if k != "_hash"}, sort_keys=True).encode()).hexdigest()
    return raw


# ---------------------------------------------------------------------------
# Donor seam: import the original pipeline unchanged; thin subclasses add the third view / the label
# ---------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Donor:
    module: Any
    identity: dict[str, Any]

    @property
    def FrameRecorder(self):  # noqa: N802 - donor class name
        return self.module.FrameRecorder


def load_donor(donor_root: str | Path) -> Donor:
    """Import SEA-VLA ``scripts/run_collection.py`` as a module (one ``src`` root per process; no edits)."""
    root = Path(donor_root).resolve()
    script = root / "scripts" / "run_collection.py"
    if not script.is_file():
        raise UnboundConfigError([f"original collection entry not found: {script}"])
    text = script.read_text()
    if "class FrameRecorder" not in text or "collection-runtime" in str(root):
        raise UnboundConfigError([f"{script} is not the original collection pipeline (no FrameRecorder): refusing to import it"])
    try:
        assert_src_root(root)
    except CellFault as exc:
        raise UnboundConfigError([str(exc)]) from exc
    name = "sea_vla_run_collection"
    mod = sys.modules.get(name)
    if mod is None or Path(getattr(mod, "__file__", "")).resolve() != script:
        spec = importlib.util.spec_from_file_location(name, script)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:  # noqa: BLE001
            sys.modules.pop(name, None)
            raise UnboundConfigError([f"original collection entry could not be imported: {type(exc).__name__}: {exc}"]) from exc
    missing = [n for n in ("FrameRecorder", "EpisodeBuffer", "DatasetWriter", "generate_instruction", "ZMQClientRobot", "ZMQClientCamera", "_resize_rgb") if not hasattr(mod, n)]
    if missing:
        raise UnboundConfigError([f"original collection entry lacks {missing}: refusing"])
    identity = {
        "root": str(root),
        "entry": str(script),
        "entry_sha256": file_sha256(script),
        "episode_buffer_sha256": file_sha256(root / "src" / "data" / "episode_buffer.py"),
        "dataset_writer_sha256": file_sha256(root / "src" / "data" / "dataset_writer.py"),
        "pipeline": ORIGINAL_PIPELINE,
    }
    return Donor(module=mod, identity=identity)


def make_roi_recorder_class(donor: Donor) -> type:
    """Donor ``FrameRecorder`` + the third view, cut from the native frame the donor itself received."""

    class RoiFrameRecorder(donor.module.FrameRecorder):
        identity: dict[str, Any] = {}
        drop_count: int = 0
        drop_error: str | None = None

        def _build_frame(self, w_ts, w_img, b_ts, b_img):  # noqa: ANN001
            # The donor loop swallows exceptions from here AND advances its timestamps, so every failure is counted
            # and re-raised: the run aborts instead of silently recording nothing.
            try:
                shape = tuple(np.asarray(w_img).shape)
                if shape != NATIVE_WRIST_SHAPE:
                    raise ValueError(f"native wrist frame is {shape}, required exactly {NATIVE_WRIST_SHAPE}; refusing (no pad, no scale)")
                base_shape = tuple(np.asarray(b_img).shape)
                if base_shape != NATIVE_WRIST_SHAPE:
                    raise ValueError(f"native base frame is {base_shape}, required exactly {NATIVE_WRIST_SHAPE} (its keyframes are stored at that size)")
                frame = super()._build_frame(w_ts, w_img, b_ts, b_img)  # unchanged donor frame (256x256 resized pair + state)
                crop, meta = crop_wrist_roi(w_img)  # w_img is the native array from cam_wrist.read(), pre-resize
                stored = resize_wrist_roi(crop)  # the frame keeps the policy-size view; natives are kept for keyframes only
            except Exception as exc:  # noqa: BLE001
                self.drop_count += 1
                self.drop_error = f"{type(exc).__name__}: {exc}"
                raise
            frame["wrist_roi_rgb"] = stored
            frame["wrist_roi_stored_shape"] = list(WRIST_ROI_STORED_SHAPE)
            frame["wrist_roi_timestamp"] = float(w_ts)  # source wrist timestamp (same native frame)
            frame["wrist_roi_bbox_xyxy"] = list(WRIST_ROI_BBOX_XYXY)
            frame["wrist_roi_source"] = WRIST_ROI_SOURCE
            frame["wrist_roi_native_shape"] = list(meta["native_shape"])
            frame["sample_identity"] = dict(self.identity)
            frame["wrist_native"] = w_img  # popped by the buffer: handed to the keyframe writer, never stored in a pkl
            frame["base_native"] = b_img
            return frame

    return RoiFrameRecorder


class SegmentLabel:
    """The current segment, set by the run loop (main thread) and read once per frame by the recorder thread.

    ``current`` = ``(phase, control_source, index, role, moving)``, replaced in one statement so a reader never sees a mix.
    """

    def __init__(self) -> None:
        self.set(SAMPLING_PHASE, CONTROL_SOURCE, 0)  # the v2 static-mode constants

    def set(self, phase: str, control_source: str, index: int, role: str | None = None, moving: bool = False) -> None:
        self.current = (phase, control_source, index, role, moving)


def make_sampling_buffer_class(donor: Donor, label: SegmentLabel | None = None, keyframes: Sequence[Any] | None = None) -> type:
    """Donor ``EpisodeBuffer`` that labels each frame with the current segment and hands keyframe natives to the writer.

    ``keyframes`` is ``(KeyframePolicy, KeyframeWriter)``; the approach run passes a list and swaps the writer per
    excursion (``None`` = no keyframes, e.g. during the preflight).
    """
    label = label or SegmentLabel()

    class SamplingBuffer(donor.module.EpisodeBuffer):
        def record_frame(self, frame, phase=None):  # noqa: ANN001
            wrist, base = frame.pop("wrist_native"), frame.pop("base_native")
            seg_phase, source, index, role, moving = label.current
            frame["phase"], frame["phase_label"], frame["control_source"], frame["segment_index"], frame["segment_role"] = seg_phase, seg_phase, source, index, role
            if keyframes and keyframes[1] is not None and keyframes[0].is_keyframe(frame["wrist_timestamp"]):
                state = {k: frame[k] for k in ("joint_positions", "tcp_pose", "gripper_pos", "timestamp", "wrist_timestamp", "base_timestamp")}
                state.update(phase=seg_phase, control_source=source, segment_index=index, segment_role=role, moving=moving)
                keyframes[1].submit(len(self._frames), frame["wrist_timestamp"], wrist, base, state)
            self._frames.append(frame)

    return SamplingBuffer


# ---------------------------------------------------------------------------
# Worlds: live donor clients or inert sim
# ---------------------------------------------------------------------------


class SimCamera:
    """Inert camera with the donor ``read()`` contract: (timestamp, native RGB, depth); 30 Hz arrivals."""

    def __init__(self, name: str, shape: tuple[int, int, int] = (720, 1280, 3), fps: float = 30.0, seed: int = 0, clock: Callable[[], float] = time.time):
        self.camera_name = name
        self.shape = tuple(shape)
        self.fps = float(fps)
        self._clock = clock
        self._rng = np.random.default_rng(seed)
        self._base = self._rng.integers(0, 255, size=self.shape, dtype=np.uint8)
        self._cache: tuple[float, np.ndarray] | None = None
        self._lock = threading.Lock()
        self.reads = 0
        self.closed = False

    def read(self, img_size=None):  # noqa: ANN001
        with self._lock:
            self.reads += 1
            idx = int(self._clock() * self.fps)
            ts = idx / self.fps
            if self._cache is None or self._cache[0] != ts:
                img = self._base.copy()
                img[0, :8, 0] = idx % 256
                self._cache = (ts, img)
            return self._cache[0], self._cache[1], np.zeros((self.shape[0], self.shape[1], 1), dtype=np.uint16)

    def close(self) -> None:
        self.closed = True


SIM_TRANSFORM = FixedTcpTransform("sim_fixed_tcp", (0.0, 0.0, 0.18), (0.0, 0.0, 0.0), "inert sim only")


@dataclass
class World:
    mode: str
    robot: Any  # motion client (main thread only)
    obs_main: Any  # read-only obs client for the main thread (settle polling)
    obs_recorder: Any  # read-only obs client owned by the recorder thread
    cam_wrist: Any
    cam_base: Any
    extra_close: list[Any] = field(default_factory=list)

    def close(self) -> None:
        for c in (self.robot, self.obs_main, self.obs_recorder, self.cam_wrist, self.cam_base, *self.extra_close):
            fn = getattr(c, "close", None)
            if callable(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass


def build_sim_world(cfg: dict[str, Any], *, clock: Callable[[], float] = time.time, joints_rad: Sequence[float] | None = None, camera_cls: type = SimCamera) -> World:
    sim = cfg.get("sim") or {}
    q = joints_rad if joints_rad is not None else sim.get("joints_rad")
    if q is None or is_unbound(q):
        raise UnboundConfigError(["sim needs config sim.joints_rad (or explicit joints) for the inert arm"])
    robot = FakeRobot(joints_rad=q, transform=SIM_TRANSFORM, gripper_raw=int(sim.get("gripper_raw", 3)), settle_lag_samples=2, home_joints_rad=q, clock=clock)
    native = (cfg.get("cameras") or {}).get("native") or {}
    shape = (int(native.get("height", 720)), int(native.get("width", 1280)), 3)
    return World("sim", robot, robot, ReadOnlyObsView(robot, clock=clock), camera_cls("wrist", shape, seed=1, clock=clock), camera_cls("base", shape, seed=2, clock=clock))


def build_live_world(cfg: dict[str, Any], donor: Donor, *, confirm_hardware: bool) -> World:
    """Real clients from the ORIGINAL pipeline's own imports (donor.module): three robot connections
    (motion; main-thread read-only obs; recorder-owned read-only obs) and the two camera subscribers."""
    if not confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    rc = donor.module
    r, cams = cfg["robot"], cfg["cameras"]
    robot = rc.ZMQClientRobot(port=int(r["port"]), host=str(r["host"]))
    obs_main = rc.ZMQClientRobot(port=int(r["obs_port"]), host=str(r["host"]))
    obs_rec = rc.ZMQClientRobot(port=int(r["obs_port"]), host=str(r["host"]))
    wrist = rc.ZMQClientCamera(port=int(cams["wrist"]["port"]), host=str(cams["wrist"]["host"]), camera_name="wrist")
    base = rc.ZMQClientCamera(port=int(cams["base"]["port"]), host=str(cams["base"]["host"]), camera_name="base")
    return World("live", robot, obs_main, obs_rec, wrist, base)


def build_world(args: argparse.Namespace, cfg: dict[str, Any], donor: Donor | None, world_builder: Callable[..., World] | None, *, clock, sim_joints) -> World:
    """``--live``: the original pipeline's clients; otherwise the inert sim (``world_builder`` replaces either, for tests)."""
    if args.live:
        return (world_builder or (lambda c, d, confirm_hardware: build_live_world(c, d, confirm_hardware=confirm_hardware)))(cfg, donor, confirm_hardware=True)
    return (world_builder or (lambda c, d, confirm_hardware: build_sim_world(c, clock=clock, joints_rad=sim_joints)))(cfg, donor, confirm_hardware=False)


def open_run(args: argparse.Namespace, cfg: dict[str, Any], donor: Donor, out_root: Path, config_id: str, run_id: str, world_builder: Callable[..., World] | None, *, clock, sim_joints) -> tuple[CellConfig, Path, Path, World]:
    """Refuse an existing run dir, then build the world; returns ``(cell, session_dir, run_dir, world)``."""
    cell = CellConfig(raw=cfg, path=str(args.config))
    session_dir = out_root / config_id
    run_dir = session_dir / "_auto_runs" / run_id
    if run_dir.exists():
        raise UnboundConfigError([f"run dir exists, refusing overwrite: {run_dir}"])
    return cell, session_dir, run_dir, build_world(args, cfg, donor, world_builder, clock=clock, sim_joints=sim_joints)


def run_runtime(run_dir: Path, cell: CellConfig, world: World, op: OperatorInput, live: bool, *, clock, sleep) -> tuple[Journal, Runtime]:
    """The run's journal and the motion ``Runtime`` over the world's clients."""
    journal = Journal(run_dir / "journal.jsonl", clock=clock)
    clients = Clients(robot=world.robot, obs=world.obs_main, cameras={"wrist": world.cam_wrist, "base": world.cam_base}, mode=world.mode)
    return journal, Runtime(cell=cell, clients=clients, operator=op, journal=journal, clock=clock, sleep=sleep, live=live)


def stop_run(world: World, recorder: Any, recorder_started: bool, close_world: bool = True) -> None:
    """Close the recorder gate and stop its thread, then close every client (always, unless the world is shared: ``close_world`` False)."""
    try:
        if recorder is not None:
            recorder.set_phase(None)
            if recorder_started:
                recorder.stop()
    finally:
        if close_world:
            world.close()


# ---------------------------------------------------------------------------
# teach
# ---------------------------------------------------------------------------


def gripper_problem(current_raw: int, taught_raw: int, tolerance: int) -> str | None:
    if abs(current_raw - taught_raw) > tolerance:
        return f"gripper at {current_raw} raw, needs {taught_raw} +- {tolerance} counts"
    return None


def set_and_verify_gripper(robot: Any, obs: Any, value: int, tolerance: int, *, settle_s: float, clock, sleep) -> dict[str, Any]:
    """Command ``value`` at the donor teleop speed, wait ``settle_s``, read the gripper back from ``obs``."""
    robot.set_gripper_speed(TELEOP_GRIPPER_SPEED)
    robot.set_gripper(value)
    sleep(settle_s)
    measured = round(float(obs.get_observations()["gripper_position"][0]) * 255)
    return {"commanded": value, "measured": measured, "ok": gripper_problem(measured, value, tolerance) is None}


def load_joystick(donor_root: str | Path) -> types.SimpleNamespace:
    """SEA-VLA's joystick agent, GUID resolver and teleop driver, imported from the donor's own ``src`` root (as experiment A does)."""
    root = assert_src_root(donor_root)
    importlib.invalidate_caches()
    return types.SimpleNamespace(root=root, joystick=importlib.import_module("src.agents.joystick_agent"), resolver=importlib.import_module("src.agents.joystick_resolver"),
                                 teleop=importlib.import_module("src.stage_b_pre.teleop_capture"))


def load_skill_executor(donor_root: str | Path) -> types.ModuleType:
    """SEA-VLA's own ``src.skills.csv_skill_executor``, imported from the donor's ``src`` root (as the joystick is)."""
    assert_src_root(donor_root)
    importlib.invalidate_caches()
    return importlib.import_module("src.skills.csv_skill_executor")


def build_removal_executor(cfg: dict[str, Any], robot: Any) -> Any:
    """The donor ``CSVSkillExecutor`` as ``run_collection.py`` builds it (its relative counts and raw execution config, ``removal.move_speed``),
    reading the donor CSVs for cpu_fan, ram and connector in place and Frontier's direct-grasp CSV for graphic_card."""
    root = assert_src_root(cfg["donor_root"])
    skills = root / "configs" / "skills"
    csvs = {c: str(skills / f"{c}.csv") for c in ("cpu_fan", "ram", "connector")}
    csvs["graphic_card"] = str(PROJECT_ROOT / cfg["removal"]["graphic_card_direct_csv"])
    counts = {k: v for k, v in json.loads((skills / "relative_counts.json").read_text()).items() if not k.startswith("_") and v is not None}
    exec_cfg = json.loads((skills / "execution_config.json").read_text())
    return load_skill_executor(root).CSVSkillExecutor(skill_csvs=csvs, robot_client=robot, relative_counts={**counts, "graphic_card": 4},
                                                      execution_configs={**exec_cfg, "graphic_card": GRAPHIC_CARD_DIRECT_EXEC}, move_speed=float(cfg["removal"]["move_speed"]))


def open_joystick(donor_root: str | Path, operator: OperatorInput, *, joystick_factory: Callable[[], Any] | None = None, sleep=time.sleep, calibration_wait_s: float = 3.5) -> Any:
    """Construct the donor's ``JoystickAgent`` (or ``joystick_factory()``) and wait for its axis calibration; the caller closes it."""
    if joystick_factory is None:
        js = load_joystick(donor_root)
        mapping = js.root / "configs" / "joystick_mapping.json"
        try:
            js.resolver.load_mapping(mapping)
            js.resolver.resolve_left_right(mapping)  # GUID mapping; SystemExit means the sticks are not plugged in / not resolvable
        except BaseException as exc:  # noqa: BLE001 - SystemExit on purpose
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise UnboundConfigError([f"joystick not available: {exc}"]) from exc
        operator.show("HANDS OFF THE STICKS: the joystick calibrates its axis centres now.")
        agent = js.joystick.JoystickAgent(button_map_path=str(js.root / "configs" / "button_mapping.json"))
    else:
        agent = joystick_factory()
    for _ in range(max(1, int(calibration_wait_s / 0.05))):
        if getattr(agent, "calibration_complete", True):
            break
        sleep(0.05)
    else:
        agent.close()
        raise UnboundConfigError([f"joystick did not finish calibrating within {calibration_wait_s:.1f}s (two sticks needed)"])
    return agent


def teleop_until_confirmed(robot: Any, donor_root: str | Path, operator: OperatorInput, prompt: str, *, agent: Any = None, joystick_factory: Callable[[], Any] | None = None, sleep=time.sleep, calibration_wait_s: float = 3.5) -> bool:
    """Drive the arm with the donor's joystick (speedL via ``TeleopCaptureController``) until the operator answers the prompt.

    ``agent``: an already-open joystick (``teach-all`` opens one for the whole command and closes it); without it one is
    opened here and closed on return. The driver thread is stopped and joined before the donor's ``speed_stop`` is sent,
    so the robot's REQ socket is never used from two threads. Returns the operator's answer (Enter = True)."""
    js = load_joystick(donor_root)
    owned = agent is None
    if owned:
        agent = open_joystick(donor_root, operator, joystick_factory=joystick_factory, sleep=sleep, calibration_wait_s=calibration_wait_s)
    controller = js.teleop.TeleopCaptureController(agent, robot)
    thread = js.teleop.TeleopThread(controller)
    thread.start()
    controller.set_active(True)
    try:
        answer = operator.confirm(prompt, "GO")
    finally:
        thread.stop()
        thread.join(timeout=2.0)
        controller.set_active(False)  # donor: speed_stop, the pairing for speedL
        if owned:
            agent.close()
    if thread.last_error is not None:
        raise CellFault(f"joystick driver failed: {thread.last_error!r}")
    return answer


def cmd_teach(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, world_builder: Callable[..., World] | None = None, sim_joints: Sequence[float] | None = None, joystick_factory: Callable[[], Any] | None = None) -> int:
    cfg = load_config(args.config)
    check_config_id(args.config_id)
    if not CONFIG_ID_RE.match(args.board_id):
        raise UnboundConfigError([f"board id {args.board_id!r} must match {CONFIG_ID_RE.pattern}"])
    out = Path(args.out)
    if out.exists():
        raise UnboundConfigError([f"refusing to overwrite {out}"])
    if args.component not in COMPONENTS:
        raise UnboundConfigError([f"unknown component {args.component!r}"])
    gripper_raw = ((cfg.get("components") or {}).get(args.component) or {}).get("gripper_raw")
    tolerance = (cfg.get("approach") or {}).get("gripper_tolerance_counts")
    if is_unbound(gripper_raw) or is_unbound(tolerance):
        raise UnboundConfigError([f"teach commands components.{args.component}.gripper_raw within approach.gripper_tolerance_counts: bind both"])
    if args.live and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    world = build_world(args, cfg, load_donor(cfg["donor_root"]) if args.live else None, world_builder, clock=clock, sim_joints=sim_joints)
    try:
        doc = teach_component(world, cfg, args.component, args.board_id, args.config_id, out, operator, live=args.live, joystick=None, joystick_factory=joystick_factory, clock=clock, sleep=sleep)
    finally:
        world.close()
    print(json.dumps({"reference": str(out), "tcp_pose": doc["tcp_pose"], "mode": world.mode}, indent=2))
    return 0


def teach_component(world: World, cfg: dict[str, Any], comp: str, board_id: str, config_id: str, out: Path, operator: OperatorInput | None, *, live: bool, joystick: Any,
                    joystick_factory: Callable[[], Any] | None = None, clock=time.time, sleep=time.sleep) -> dict[str, Any]:
    """Set and verify the component's gripper; live: the donor joystick drives the arm until Enter (``joystick`` = an open
    agent, or None to open one here); settle; write the reference G to ``out``. Returns the reference document."""
    gripper_raw = cfg["components"][comp]["gripper_raw"]
    tolerance = cfg["approach"]["gripper_tolerance_counts"]
    grip = set_and_verify_gripper(world.robot, world.obs_main, gripper_raw, tolerance, settle_s=cfg["motion"].get("gripper_settle_s", 1.5), clock=clock, sleep=sleep)
    problem = gripper_problem(grip["measured"], grip["commanded"], tolerance)
    if problem:
        raise UnboundConfigError([f"reference not taught: {problem}"])
    # live: the donor's joystick drives the arm (experiment A's reposition pattern) until the operator presses Enter
    if live:
        ok = teleop_until_confirmed(
            world.robot, cfg["donor_root"], operator or TerminalOperator(),
            f"gripper at {grip['measured']} raw. JOYSTICK ACTIVE: bring the tool to G for {comp} (board {board_id}, config {config_id}), release the sticks, then press Enter to record it",
            agent=joystick, joystick_factory=joystick_factory, sleep=sleep,
        )
        if not ok:
            raise UnboundConfigError(["reference not taught: not confirmed"])
    cell = CellConfig(raw=cfg)
    settle = wait_settled(world.obs_main, cell.motion().settle, clock=clock, sleep=sleep)
    if not settle.settled:
        raise CellFault(f"robot did not settle; reference not taught ({settle.reason})")
    pose = [float(v) for v in np.asarray(world.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
    obs = world.obs_main.get_observations()
    joints = [float(v) for v in np.asarray(obs["joint_positions"], dtype=float).reshape(-1)[:6]]
    doc = {
        "schema_version": REFERENCE_SCHEMAS[1],
        "config_id": config_id,
        "board_id": board_id,
        "component": comp,
        "mode": world.mode,
        "tcp_pose": pose,
        "tcp_pose_source": "get_tcp_pose_raw (controller TCP, the frame moveL commands use)",
        "joint_positions": joints,
        "gripper_raw_commanded": grip["commanded"],
        "gripper_raw": int(world.robot.get_actual_gripper_pos()),  # read at G, after the operator's teleop
        "taught_at": float(clock()),
        "settle": settle.to_dict(),
        "package_version": PACKAGE_VERSION,
    }
    write_json(out, doc)
    return doc


def cmd_bind_workspace(args: argparse.Namespace) -> int:
    """Bind workspace_bounds in place from the taught cpu G: floor = cpu G.z - 5 mm (cpu is the
    lowest point on the board); XY +-0.5 m and top +0.5 m (a backstop the arm never reaches)."""
    raw = json.loads(Path(args.reference).read_text())
    if raw.get("component") != "cpu":
        print(f"REFUSED: bind-workspace needs the cpu reference (cpu is the lowest point on the board); got component {raw.get('component')!r}", file=sys.stderr)
        return 2
    ref = load_reference(args.reference, raw.get("config_id"), "cpu", None)
    x, y, z = (float(v) for v in ref["tcp_pose"][:3])
    bounds = {"low": [x - 0.5, y - 0.5, z - 0.005], "high": [x + 0.5, y + 0.5, z + 0.5]}
    source = f"cpu G {args.reference} z-5mm; xy +-0.5 m, top +0.5 m"
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    cfg["workspace_bounds"] = bounds
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k != "workspace_bounds_source":
            out[k] = v
        if k == "workspace_bounds":
            out["workspace_bounds_source"] = source
    with cfg_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"workspace_bounds": bounds, "workspace_bounds_source": source}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _wait_for_frames(buffer: Any, target: int, timeout_s: float, *, clock, sleep, abort: Callable[[], bool] = lambda: False) -> bool:
    t0 = clock()
    while buffer.num_frames < target:
        if abort() or clock() - t0 > timeout_s:
            return False
        sleep(0.005)
    return True


def measured_fps(frames: Sequence[dict[str, Any]]) -> float | None:
    if len(frames) < 2:
        return None
    dt = float(frames[-1]["wrist_timestamp"]) - float(frames[0]["wrist_timestamp"])
    return float((len(frames) - 1) / dt) if dt > 0 else None


def check_output_root(root: str | Path, donor_root: str | Path) -> Path:
    r = Path(root).resolve()
    d = Path(donor_root).resolve()
    if "raw_data" in r.parts or r == d / "data" or (d / "data") in r.parents:
        raise UnboundConfigError([f"{r}: experiment B writes to its own project-local root, never to a raw_data tree or under {d / 'data'}"])
    return r


def recorder_preflight(recorder: Any, buffer: Any, identity: dict[str, Any], timeout_s: float, manifest: dict[str, Any], *, clock, sleep) -> None:
    """Open the donor gate while the arm is stationary and require a good frame (NO extra camera read); frames discarded."""
    recorder.identity = identity
    buffer.start()
    recorder.set_phase(RECORDER_GATE_PHASE)
    ok = _wait_for_frames(buffer, 1, timeout_s, clock=clock, sleep=sleep, abort=lambda: bool(recorder.drop_count))
    recorder.set_phase(None)
    sleep(0.05)
    frames = list(buffer.frames)
    manifest["preflight"] = {"frames": len(frames), "drop_count": recorder.drop_count, "drop_error": recorder.drop_error, "wrist_timestamp": frames[0]["wrist_timestamp"] if frames else None, "wrist_native_shape": frames[0]["wrist_roi_native_shape"] if frames else None}
    buffer.export()  # discard: the stationary preflight is not data
    if not ok or recorder.drop_count or not frames:
        raise UnboundConfigError([f"recorder preflight failed before any motion: frames={len(frames)} dropped={recorder.drop_count} {recorder.drop_error or '(no frame arrived: cameras not publishing?)'}"])


def cmd_run(
    args: argparse.Namespace,
    *,
    operator: OperatorInput | None = None,
    clock=time.time,
    sleep=time.sleep,
    world_builder: Callable[..., World] | None = None,
    donor_loader: Callable[[str], Donor] = load_donor,
    sim_joints: Sequence[float] | None = None,
) -> int:
    cfg = load_config(args.config)
    require_v2_config(cfg, "static")
    config_id = check_config_id(args.config_id)
    comp = args.component
    from . import experiment_b_approach as A  # that module imports this one

    problems, geom = run_problems(cfg, comp)
    comp_cfg = cfg["components"][comp]
    if args.shell:
        problems += shell_problems(comp_cfg, comp)
    if problems:
        raise UnboundConfigError(["automatic motion refused (nothing was moved, no client was built): "] + problems)
    mode = "dry_run" if args.dry_run else ("sim" if args.sim else "live")
    if args.live and not args.dry_run and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    out_root = check_output_root(args.output_root, cfg["donor_root"])
    # A live run never accepts a sim-taught reference (checked before any client exists).
    ref = load_reference(args.reference, config_id, comp, "sim" if args.sim else ("live" if args.live else None))
    gripper = {f"components.{comp}.gripper_raw": comp_cfg.get("gripper_raw"), "approach.gripper_tolerance_counts": (cfg.get("approach") or {}).get("gripper_tolerance_counts")}
    if ref["schema_version"] == REFERENCE_SCHEMAS[1] and any(is_unbound(v) for v in gripper.values()):  # a v2 reference sets the gripper
        raise UnboundConfigError(["automatic motion refused (nothing was moved, no client was built): the gripper needs "] + [f"{k} (UNBOUND)" for k, v in gripper.items() if is_unbound(v)])
    seed = args.seed if args.seed is not None else int(hashlib.sha256(f"{config_id}:{comp}".encode()).hexdigest()[:8], 16)
    if args.shell:
        if args.num_positions < 1:
            raise UnboundConfigError(["--num-positions must be >= 1"])
        offsets = A.sample_shell_offsets_mm(geom, comp_cfg["shell_mm"], (comp_cfg["shell_min_height_mm"], comp_cfg["approach_clearance_mm"]), args.num_positions, seed)
    else:
        offsets = sample_offsets_mm(geom, args.num_positions, seed)
    inside_region = not args.shell
    endpoints = "endpoints in the outside shell (--shell)" if args.shell else "endpoints only inside the configured region"
    workspace = WorkspaceBounds.from_dict(cfg["workspace_bounds"])
    targets = [target_pose(ref["tcp_pose"], o, geom) for o in offsets]
    lift_m = donor_constant(cfg["donor_root"])
    # every endpoint AND its lifted waypoint must be admissible before any motion (each transfer is also admitted leg by leg)
    outside = [i for i, t in enumerate(targets) if not workspace.contains(t[:3]) or not workspace.contains([t[0], t[1], t[2] + lift_m])]
    if outside:
        raise UnboundConfigError([f"planned positions {outside} (or their {lift_m} m lifted waypoints) fall outside workspace_bounds; nothing moved (the configured region is not widened or clipped)"])
    bounds = geometry_bounds_mm(geom)
    plan = {"mode": mode, "config_id": config_id, "component": comp, "region_shape_intent": cfg["components"][comp].get("region_shape_intent"), "geometry": geom, "bounds_mm": {a: list(bounds[a]) for a in AXES}, "seed": seed, "offsets_mm": offsets, "inside_success_region": inside_region, "reference": ref["tcp_pose"], "lift_z_m": lift_m, "lift_source": f"{DONOR_LIFT_SOURCE[0]}:{DONOR_LIFT_SOURCE[1]}", "sequence": "LIFT base +Z by lift_z_m (orientation kept) -> LATERAL to the endpoint XY at max(z_cur, z_tgt)+lift_z_m (adopts G's orientation) -> DESCEND vertically onto the endpoint; moveL only; " + endpoints, "provenance": TRANSFER_PROVENANCE}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    op = operator or TerminalOperator()
    # Live without a TTY would let piped input pass the Enter confirmation with s/q disabled: refuse before any client.
    is_tty = getattr(op, "is_tty", None)
    if args.live and callable(is_tty) and not is_tty():
        raise UnboundConfigError(["live automatic motion needs an interactive TTY (Enter confirmation and s/q keys); refusing before any client is built"])
    donor = donor_loader(cfg["donor_root"])  # identity pinned (FrameRecorder/EpisodeBuffer/DatasetWriter present) before any client or run dir
    run_id = args.run_id or f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{comp}"
    cell, session_dir, run_dir, world = open_run(args, cfg, donor, out_root, config_id, run_id, world_builder, clock=clock, sim_joints=sim_joints)

    manifest: dict[str, Any] = {}
    stop_reason, fault, completed = "plan_exhausted", None, 0
    recorder = None
    recorder_started = False
    run_dir_made = False
    try:
        run_dir.mkdir(parents=True)
        run_dir_made = True
        journal, rt = run_runtime(run_dir, cell, world, op, args.live, clock=clock, sleep=sleep)
        manifest.update({
            "schema_version": RUN_SCHEMA, "run_id": run_id, "mode": "static", "world_mode": world.mode, "board_id": ref.get("board_id"), "config_id": config_id, "component": comp,
            "phase_label": SAMPLING_PHASE, "control_source": CONTROL_SOURCE, "static_sampling_motion_is_not_bc": True,
            "plan": plan, "reference_hash": ref["_hash"], "donor": donor.identity, "third_view": third_view_description(),
            "motion": cell.motion().to_dict(), "workspace_bounds": cfg["workspace_bounds"],
            "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), "package_version": PACKAGE_VERSION, "visits": [],
        })
        write_json(run_dir / "run_manifest.json", manifest)
        if ref["schema_version"] == REFERENCE_SCHEMAS[1]:  # a v1 reference was taught without a gripper command
            require_gripper(world, cfg, comp_cfg["gripper_raw"], cfg["approach"]["gripper_tolerance_counts"], manifest, clock=clock, sleep=sleep)

        Recorder = make_roi_recorder_class(donor)
        label = SegmentLabel()
        kf_cfg = cfg["keyframes"]
        policy = KeyframePolicy(kf_cfg["per_hold"], kf_cfg["approach_every_s"])
        keyframes: list[Any] = [policy, None]  # the writer is swapped in at each hold
        buffer = make_sampling_buffer_class(donor, label, keyframes)()
        recorder = Recorder(buffer=buffer, robot=world.obs_recorder, cam_wrist=world.cam_wrist, cam_base=world.cam_base, poll_hz=1000.0)
        ownership = MotionOwnership(journal)
        rec_cfg = cfg.get("recording") or {}
        hold_frames = int(rec_cfg.get("hold_frames", 3))
        hold_timeout = float(rec_cfg.get("hold_timeout_s", 3.0))
        hold_s = float(rec_cfg["hold_goal_s"])
        yaw = A.g_yaw_rad(ref["tcp_pose"])

        start_pose = [float(v) for v in np.asarray(world.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
        fp = {a: list(bounds[a]) for a in ("x", "y")}
        inside, d_xy = start_xy_inside(start_pose, ref["tcp_pose"], fp, geom["axis_frame"])
        if not inside:
            raise UnboundConfigError([f"the arm's XY is {d_xy[0]:.1f}, {d_xy[1]:.1f} mm from G ({geom['axis_frame']} frame), outside the configured region's XY footprint {fp}. Nothing was moved: the first 0.10 m lift is not a cross-board transit height. Move the arm into the region (e.g. position it at G or re-teach there) and run again."])
        planned = plan_transfers(start_pose, targets[: len(offsets)], lift_m)
        bad = [f"visit {i} {name}" for i, legs_ in enumerate(planned) for name, wp in legs_ if not workspace.contains(wp[:3])]
        if bad:
            raise UnboundConfigError([f"transfer waypoints outside workspace_bounds (nothing was moved): {bad[:6]}"])
        rot_deg = rotation_difference_deg(start_pose, ref["tcp_pose"])
        manifest["start_pose"] = start_pose
        manifest["start_vs_reference_rotation_deg"] = rot_deg
        note = f"start pose differs from the taught orientation by {rot_deg:.2f} deg; the first leg adopts G's orientation"
        journal.write("start_rotation_difference", deg=rot_deg)
        op.show(note)
        print(note)

        recorder.start()
        recorder_started = True
        recorder_preflight(recorder, buffer, {"config_id": config_id, "component": comp, "sample_id": f"{run_id}_preflight", "run_id": run_id, "preflight": True}, hold_timeout, manifest, clock=clock, sleep=sleep)

        go_ok = True
        if args.live:
            go_ok = rt.confirm_motion(f"automatic nearby collection: {len(offsets)} rise ({lift_m} m) / lateral / descend transfers to {endpoints} for {comp} on config {config_id}; {note}")
        if not go_ok:
            stop_reason = "operator_declined_start"
            offsets = []
        with op.keys():
            for idx, off in enumerate(offsets):
                key = op.poll()
                if key in ("s", "q"):
                    stop_reason = "operator_stop" if key == "s" else "hard_abort_operator"
                    if key == "q":
                        journal.write("hard_abort", **hard_abort(world.robot).to_dict())
                    break
                sample_id = f"{run_id}_s{idx:04d}"
                # per-sample sub-root: the donor names episode dirs to the second with exist_ok=True, so a shared root could overwrite
                sample_root = session_dir / sample_id
                if sample_root.exists():
                    raise UnboundConfigError([f"sample root exists, refusing overwrite: {sample_root}"])
                identity = {"config_id": config_id, "component": comp, "sample_id": sample_id, "run_id": run_id, "visit_index": idx, "target_offset_mm": off, "reference_hash": ref["_hash"], "inside_success_region": inside_region}
                pose = targets[idx]
                writer = KeyframeWriter(kf_cfg["format"], sample_root / "native_staging")
                writer.start()
                label.set(SAMPLING_PHASE, CONTROL_SOURCE, idx, moving=True)
                current = [float(v) for v in np.asarray(world.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
                legs = transfer_legs(current, pose, lift_m)
                drops0 = recorder.drop_count
                recorder.identity = identity
                buffer.start()
                recorder.set_phase(RECORDER_GATE_PHASE)
                res = execute_linear_legs(rt, ownership, legs, tag=f"b_sample:{sample_id}")
                got_hold = False
                if res["ok"] and recorder.drop_count == drops0:
                    # settled hold: per_hold keyframes over hold_goal_s, and at least hold_frames frames
                    label.set(SAMPLING_PHASE, CONTROL_SOURCE, idx, "hold")
                    policy.start_segment("hold", hold_s, clock())
                    keyframes[1] = writer
                    n0 = buffer.num_frames
                    sleep(hold_s)
                    got_hold = _wait_for_frames(buffer, n0 + hold_frames, hold_timeout, clock=clock, sleep=sleep, abort=lambda: recorder.drop_count > drops0)
                recorder.set_phase(None)
                sleep(0.05)  # let an in-flight donor frame land before export (same ordering as the donor's save path)
                frames = list(buffer.frames)  # one snapshot: everything below uses it
                kf = finish_keyframes(writer)
                keyframes[1] = None  # the next transfer never reaches a writer, whatever the hold policy has left
                n_frames = len(frames)
                drops = recorder.drop_count - drops0
                outcome = "settled_at_sample" if (res["ok"] and got_hold and not drops and kf["failed"] == 0) else ("operator_stop" if res["operator_stop"] else ("hard_abort" if res["hard_abort"] else "incomplete"))
                fps = measured_fps(frames)
                kf_doc = {"format": kf_cfg["format"], "written": kf["written"], "failed": kf["failed"], "records": "records.jsonl"}
                visit = {"index": idx, "sample_id": sample_id, "offset_mm": off, "target_pose": pose, "start_pose": current, "legs": [[n, p] for n, p in legs], "visit_outcome": outcome, "inside_success_region": inside_region,
                         "frames": n_frames, "dropped_frames": drops, "keyframes": kf_doc, "keyframe_failures": kf["failures"], "measured_fps": fps, "receipts": res["receipts"]}
                if n_frames:
                    ep = donor.module.DatasetWriter(data_dir=str(sample_root), components=[comp]).save_unified_episode_from_frames(
                        frames=frames,
                        phase_segments=[{"phase": SAMPLING_PHASE, "start": 0, "end": n_frames - 1}],
                        component=comp,
                        metadata={
                            "config_id": config_id, "board_id": ref.get("board_id"), "sample_id": sample_id, "inside_success_region": inside_region, "keyframes": kf_doc,
                            "language_instruction": donor.module.generate_instruction(comp, None),
                            "zone_selected": None, "had_correction": False,
                            "phase_label": SAMPLING_PHASE, "control_source": CONTROL_SOURCE, "static_sampling_motion_is_not_bc": True,
                            "visit_outcome": outcome, "dropped_frames": drops, "sample_identity": identity,
                            "target_offset_mm": off, "requested_target_pose": pose, "reference_pose": ref["tcp_pose"], "reference_hash": ref["_hash"],
                            "start_vs_reference_rotation_deg": rot_deg, "lift_z_m": lift_m,
                            "offsets_frame": "tool_yaw_at_G" if geom["axis_frame"] == "tool" else "robot_base",
                            "bounds_mm": {a: list(bounds[a]) for a in AXES},
                            "region_shape_intent": cfg["components"][comp].get("region_shape_intent"),
                            "fps": fps, "fps_note": "measured from wrist frame timestamps (the writer's default 30 is not used)",
                            "third_view": third_view_description(),
                            "views_per_frame": {"base": "base_rgb", "wrist": "wrist_rgb", "wrist_roi": "wrist_roi_rgb"},
                            "mode": "static", "world_mode": world.mode, "donor_entry_sha256": donor.identity["entry_sha256"],
                        },
                    )
                    store_keyframes(ep, writer, kf, {"sample_id": sample_id, "run_id": run_id, "config_id": config_id, "component": comp, "board_id": ref.get("board_id"), "reference_id": ref["_hash"],
                                                  "G": ref["tcp_pose"], "goal_pose": pose, "yaw": yaw, "mode": "static", "world_mode": world.mode, "excursion_index": idx, "demo_sources_available": []},
                                    {"inside_success_region": inside_region})
                    visit["episode_dir"] = str(ep)
                buffer.export()  # clear (frames were saved above from a copy)
                manifest["visits"].append(visit)
                journal.write("visit_end", index=idx, outcome=outcome, frames=n_frames, dropped=drops, keyframes_failed=kf["failed"])
                if drops:
                    fault, stop_reason = f"{drops} dropped frame(s) during the visit (donor recorder swallowed them): {recorder.drop_error}", "fault"
                    break
                if kf["failed"]:
                    fault, stop_reason = f"keyframe store failed ({kf['failed']}): {kf['failures'][:3]}", "fault"
                    break
                if not res["ok"]:
                    stop_reason = "hard_abort_operator" if res["hard_abort"] else ("operator_stop" if res["operator_stop"] else "fault")
                    fault = res["fault"] if stop_reason == "fault" else None
                    break
                if not got_hold:
                    fault, stop_reason = "no_frames_recorded_after_settle (cameras not publishing?)", "fault"
                    break
                completed += 1
    except UnboundConfigError as exc:
        stop_reason, fault = "refused_before_motion", str(exc)
        raise
    except Exception as exc:  # noqa: BLE001 - every fault is recorded, exit 3, never retried, never homed
        fault, stop_reason = f"{type(exc).__name__}: {exc}", "fault"
    finally:
        stop_run(world, recorder, recorder_started)
        summary = {"run_id": run_id, "run_dir": str(run_dir), "config_id": config_id, "component": comp, "completed": completed, "planned": len(targets), "stop_reason": stop_reason, "fault": fault, "dropped_frames_total": getattr(recorder, "drop_count", 0), "no_automatic_home": True}
        if run_dir_made:
            manifest.update({"ended_at": clock(), "summary": summary})
            write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(summary, indent=2))
    return 3 if (fault or stop_reason == "hard_abort_operator") else 0


DEMO_SOURCES = ["recorded_approach", "time_reversed_setup"]


def _tcp(robot: Any) -> list[float]:
    return [float(v) for v in np.asarray(robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]


def _tool_mm(pose6: Sequence[float], ref6: Sequence[float], yaw: float) -> dict[str, float]:
    """``pose - ref`` in mm, x/y expressed in the horizontal frame rotated by ``yaw`` about base Z."""
    dx, dy, dz = ((float(pose6[i]) - float(ref6[i])) * 1000.0 for i in range(3))
    c, s = math.cos(yaw), math.sin(yaw)
    return {"x": c * dx + s * dy, "y": -s * dx + c * dy, "z": dz}


def frame_segments(frames: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consecutive frame ranges sharing one ``segment_index``, with their labels."""
    segs: list[dict[str, Any]] = []
    for i, f in enumerate(frames):
        if i == 0 or f["segment_index"] != frames[i - 1]["segment_index"]:
            segs.append({"phase": f["phase"], "control_source": f["control_source"], "role": f["segment_role"], "start": i})
        segs[-1]["end"] = i
    return segs


def write_keyframe_records(episode_dir: Path, files: Sequence[dict[str, Any]], meta: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    """One ``judge_capture.v1`` row per keyframe (layout of ``capture.build_capture_record``, plus ``extra``) into ``records.jsonl``."""
    from .capture import CAPTURE_SCHEMA, ImageRef

    h, w = NATIVE_WRIST_SHAPE[:2]
    rows = []
    for f in files:
        st = f["state"]
        rows.append({
            "schema_version": CAPTURE_SCHEMA, "sample_id": f"{meta['sample_id']}_kf{f['index']:04d}", "parent_id": meta["sample_id"],
            "capture_session_id": meta["run_id"], "split": "unassigned", "component": meta["component"], "board_id": meta["board_id"],
            "target_instance_id": f"{meta['config_id']}:{meta['component']}", "reference_id": meta["reference_id"],
            "control_source": st["control_source"], "phase": st["phase"], "settled": st["segment_role"] is not None, "moving": st["moving"],
            "timestamp": st["timestamp"], "wrist_timestamp": st["wrist_timestamp"], "base_timestamp": st["base_timestamp"],
            "images": {f"{v}_native": ImageRef(f"native/{f[v + '_file']}", f[v + "_sha256"], w, h).to_dict() for v in ("wrist", "base")},
            "joint_positions": st["joint_positions"], "gripper_raw": st["gripper_pos"], "tcp_pose": st["tcp_pose"], "reference_tcp_pose": meta["G"],
            "geometry": {
                "error_mm_tool": _tool_mm(st["tcp_pose"], meta["G"], meta["yaw"]), "error_to_goal_mm_tool": _tool_mm(st["tcp_pose"], meta["goal_pose"], meta["yaw"]),
                # what judge_data.make_labels reads on its robot_base path: measured TCP minus G (base, m) and the rotation error to G
                "frame": "robot_base", "error_base_m": [float(st["tcp_pose"][i]) - float(meta["G"][i]) for i in range(3)],
                "rotation_error_rad": float(rotation_geodesic_rad(pose6_to_matrix(st["tcp_pose"])[:3, :3], pose6_to_matrix(meta["G"])[:3, :3])),
            },
            "target_consistency": None, "target_label_source": "unreviewed",
            "provenance": {"mode": meta["mode"], "world_mode": meta["world_mode"], "simulated": meta["world_mode"] == "sim", "run_id": meta["run_id"], "excursion_index": meta["excursion_index"], "demo_sources_available": meta["demo_sources_available"]},
            **(extra or {}),
        })
    path = Path(episode_dir) / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def finish_keyframes(writer: KeyframeWriter) -> dict[str, Any]:
    """Stop the writer; a staging dir that was never created (``staged`` False) counts as a failure: the native store failed."""
    kf = writer.finish()
    kf["staged"] = writer.staging_dir.is_dir()  # else move_into raises
    if not kf["staged"]:
        kf["failures"].append(f"keyframe staging dir {writer.staging_dir} was never created")
        kf["failed"] += 1
    return kf


def store_keyframes(episode_dir: Path, writer: KeyframeWriter, kf: dict[str, Any], meta: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Move the staged natives into the episode as ``native/`` and write its ``records.jsonl``."""
    if kf["staged"]:
        writer.move_into(episode_dir)
    write_keyframe_records(episode_dir, kf["files"], meta, extra)


def require_gripper(world: World, cfg: dict[str, Any], value: int, tolerance: int, manifest: dict[str, Any], *, clock, sleep) -> dict[str, Any]:
    """Set and verify the gripper before any motion (recorded in the manifest); refuse when it does not reach ``value``."""
    grip = set_and_verify_gripper(world.robot, world.obs_main, value, tolerance, settle_s=cfg["motion"].get("gripper_settle_s", 1.5), clock=clock, sleep=sleep)
    manifest["gripper"] = grip
    problem = gripper_problem(grip["measured"], grip["commanded"], tolerance)
    if problem:
        raise UnboundConfigError([f"nothing was moved: {problem}"])
    return grip


@dataclass
class RunOutcome:
    """What one approach run ended with (``approach_body``'s return): exit code, stop reason and excursion counts."""
    rc: int
    stop_reason: str
    completed: int
    incomplete: int


def prepare_approach(args: argparse.Namespace, cfg: dict[str, Any], op: OperatorInput | None, *, auto: bool = False) -> types.SimpleNamespace:
    """Every approach-run check and the whole plan (excursions, scripts, admission, plan document), before any client.
    ``auto``: the automatic version's hemisphere and budget."""
    from dataclasses import asdict

    from . import experiment_b_approach as A  # that module imports this one
    from .experiment_b_ledger import LEDGER_NAME, cell_key, load_ledger, remaining

    require_v2_config(cfg, "approach")
    config_id = check_config_id(args.config_id)
    comp = args.component
    above = bool(getattr(args, "above", False))
    if above and args.shell:
        raise UnboundConfigError(["approach run refused (nothing was moved, no client was built): --shell and --above are two kinds of start, give one"])
    params, problems = A.approach_params(cfg, comp, shell=args.shell, above=above, auto=auto)
    if problems:
        raise UnboundConfigError(["approach run refused (nothing was moved, no client was built): "] + problems)
    problems, geom = run_problems(cfg, comp)
    comp_cfg = cfg["components"][comp]
    if args.shell:
        problems += shell_problems(comp_cfg, comp)
    if problems:
        raise UnboundConfigError(["approach run refused (nothing was moved, no client was built): "] + problems)
    if args.num_excursions < 1:
        raise UnboundConfigError(["--num-excursions must be >= 1"])
    if args.live and not args.dry_run and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    refuse_live_without_tty(args, op)  # before anything else is read
    out_root = check_output_root(args.output_root, cfg["donor_root"])
    ref = load_reference(args.reference, config_id, comp, "sim" if args.sim else ("live" if args.live else None), require_v2=True)
    G, board_id = ref["tcp_pose"], ref["board_id"]
    workspace = WorkspaceBounds.from_dict(cfg["workspace_bounds"])
    run_id = args.run_id or f"approach_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{comp}"
    seed = args.seed if args.seed is not None else A.run_seed(config_id, comp, run_id)
    shell = (comp_cfg["shell_mm"], (comp_cfg["shell_min_height_mm"], comp_cfg["approach_clearance_mm"])) if args.shell else None
    plans = A.sample_excursions(G, geom, params, args.num_excursions, seed, shell=shell, above=params.above_mm if above else None)
    # a shell run and an above run are each their own ledger cell with their own budget
    ledger_comp, planned_per_cell = (f"{comp}|shell", params.shell_excursions_per_cell) if args.shell else ((f"{comp}|above", params.above_excursions_per_cell) if above else (comp, params.excursions_per_cell))
    starts_note = (f"starts straight above the goal, {params.above_mm[0]:g} to {params.above_mm[1]:g} mm above the region's top; each approach is one vertical descent" if above
                   else "starts in the shell ring (correction excursions)")
    yaw = A.g_yaw_rad(G)
    z_ref = A.z_ref(G, geom)

    def opening_plan(pose: list[float]) -> Any:
        """The opening as a plan: from ``pose`` onto G itself (offset 0, inside every success region), at plan 0's approach height."""
        off = _tool_mm(pose, G, yaw)
        off["z"] = (pose[2] - z_ref) * 1000.0
        return A.ExcursionPlan(-1, {"x": 0.0, "y": 0.0, "z": 0.0}, list(G), off, max(abs(off["x"]), abs(off["y"])) > params.start_box_xy_mm, None, plans[0].approach_height_mm, list(pose))

    # the opening ends on G; every excursion starts on the goal the arm is on and ends on its own sampled goal
    scripts = [A.excursion_script(g_a, p, G, geom, params) for g_a, p in zip([G] + [p.goal_pose for p in plans[:-1]], plans)]
    admit = dict(workspace=workspace, G_pose6=G, geom=geom, params=params)
    problems = [f"opening (from G): {m}" for m in A.admit_script(A.opening_script(G, opening_plan(G), G, geom, params), **admit)]
    shell_floor_m = G[2] + comp_cfg["shell_min_height_mm"] / 1000.0 if args.shell else (z_ref + params.above_mm[0] / 1000.0 if above else None)
    problems += [f"excursion {i}: {m}" for i, s in enumerate(scripts) for m in A.admit_script(s, **admit, shell_floor_m=shell_floor_m)]
    if problems:
        raise UnboundConfigError(["approach run refused before any client (admission): "] + problems)
    ledger_path = Path(args.ledger) if args.ledger else out_root / LEDGER_NAME
    bounds = geometry_bounds_mm(geom)
    zmax = bounds["z"][1]
    plan_doc = {
        "plans": [asdict(p) for p in plans],
        "scripts": [[asdict(s) for s in steps] for steps in scripts],
        "z_ref": z_ref,
        "g_yaw_deg": math.degrees(yaw),
        "region_corners_base": [A.offset_pose(G, {"x": x, "y": y, "z": zmax})[:3] for x in bounds["x"] for y in bounds["y"]],
        "params": asdict(params),
        "ledger_remaining": remaining(load_ledger(ledger_path), cell_key(board_id, config_id, ledger_comp), planned_per_cell),
        **({"starts": starts_note} if args.shell or above else {}),
    }
    return types.SimpleNamespace(config_id=config_id, comp=comp, params=params, geom=geom, out_root=out_root, ref=ref, G=G, board_id=board_id, run_id=run_id, seed=seed, plans=plans, above=above,
                                 ledger_comp=ledger_comp, planned_per_cell=planned_per_cell, starts_note=starts_note, yaw=yaw, z_ref=z_ref, opening_plan=opening_plan,
                                 scripts=scripts, admit=admit, ledger_path=ledger_path, plan_doc=plan_doc)


def run_approach(
    args: argparse.Namespace,
    *,
    operator: OperatorInput | None = None,
    clock=time.time,
    sleep=time.sleep,
    world_builder: Callable[..., World] | None = None,
    donor_loader: Callable[[str], Donor] = load_donor,
    sim_joints: Sequence[float] | None = None,
) -> int:
    """Approach mode: a recorded opening approach onto G, then excursions g_a -> start -> g_b; one episode each."""
    cfg = load_config(args.config)
    op = operator or (None if args.dry_run else TerminalOperator())
    prep = prepare_approach(args, cfg, op)
    if args.dry_run:
        print(json.dumps(prep.plan_doc, indent=2))
        return 0
    donor = donor_loader(cfg["donor_root"])
    _, _, _, world = open_run(args, cfg, donor, prep.out_root, prep.config_id, prep.run_id, world_builder, clock=clock, sim_joints=sim_joints)
    return approach_body(args, cfg, prep, donor, world, op, preconfirmed=False, owns_world=True, clock=clock, sleep=sleep).rc


def approach_body(args: argparse.Namespace, cfg: dict[str, Any], prep: types.SimpleNamespace, donor: Donor, world: World, op: OperatorInput, *,
                  preconfirmed: bool, owns_world: bool, clock=time.time, sleep=time.sleep) -> RunOutcome:
    """One approach run on ``world``, from the run dir to the printed summary. ``preconfirmed``: the caller's Enter already
    accepted the motion (no ``confirm_motion``); ``owns_world`` False: the world is shared and stays open (the recorder still stops)."""
    from . import experiment_b_approach as A  # that module imports this one
    from .experiment_b_ledger import record_run

    config_id, comp, params, geom, ref, G, board_id, run_id, seed, plans = prep.config_id, prep.comp, prep.params, prep.geom, prep.ref, prep.G, prep.board_id, prep.run_id, prep.seed, prep.plans
    ledger_comp, planned_per_cell, starts_note, yaw, z_ref, opening_plan = prep.ledger_comp, prep.planned_per_cell, prep.starts_note, prep.yaw, prep.z_ref, prep.opening_plan
    scripts, admit, ledger_path, plan_doc = prep.scripts, prep.admit, prep.ledger_path, prep.plan_doc
    cell = CellConfig(raw=cfg, path=str(args.config))
    session_dir = prep.out_root / config_id
    run_dir = session_dir / "_auto_runs" / run_id

    manifest: dict[str, Any] = {}
    stop_reason, fault, completed, incomplete = "plan_exhausted", None, 0, 0
    recorder = None
    recorder_started = False
    run_dir_made = False
    go = False  # the ledger records a run only once the operator confirmed the start

    def update_ledger() -> dict[str, Any]:
        return record_run(ledger_path, board_id=board_id, config_id=config_id, component=ledger_comp, run_id=run_id, mode=world.mode,
                          planned_per_cell=planned_per_cell, completed=completed, incomplete=incomplete, clock=clock)

    try:
        run_dir.mkdir(parents=True)
        run_dir_made = True
        journal, rt = run_runtime(run_dir, cell, world, op, args.live, clock=clock, sleep=sleep)
        manifest.update({
            "schema_version": RUN_SCHEMA, "run_id": run_id, "mode": "approach", "world_mode": world.mode, "board_id": board_id,
            "config_id": config_id, "component": comp, "params": plan_doc["params"], "z_ref": z_ref, "g_yaw_deg": plan_doc["g_yaw_deg"],
            "seed": seed, "shell_starts": bool(args.shell), "above_starts": prep.above, "plans": plan_doc["plans"], "region_corners_base": plan_doc["region_corners_base"],
            "reference_pose": G, "reference_hash": ref["_hash"], "donor": donor.identity, "third_view": third_view_description(),
            "motion": cell.motion().to_dict(), "workspace_bounds": cfg["workspace_bounds"], "ledger": str(ledger_path),
            "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), "package_version": PACKAGE_VERSION, "visits": [],
        })
        write_json(run_dir / "run_manifest.json", manifest)

        grip = require_gripper(world, cfg, params.gripper_raw, params.gripper_tolerance_counts, manifest, clock=clock, sleep=sleep)
        start_pose = _tcp(world.robot)
        manifest["start_pose"] = start_pose
        outer = params.outer_box_xy_mm
        inside, d_xy = start_xy_inside(start_pose, G, {"x": (-outer, outer), "y": (-outer, outer)}, "tool")
        if not inside:
            raise UnboundConfigError([f"the arm's XY is {d_xy[0]:.1f}, {d_xy[1]:.1f} mm from G (tool frame), outside the outer box footprint +-{outer} mm. Nothing was moved: position the arm above the component and run again."])
        rot_deg = rotation_difference_deg(start_pose, G)
        manifest["start_vs_reference_rotation_deg"] = rot_deg
        opening_p = opening_plan(start_pose)
        opening = A.opening_script(start_pose, opening_p, G, geom, params)
        problems = A.admit_script(opening, **admit)
        if problems:
            raise UnboundConfigError(["opening approach from the measured start refused (nothing was moved): "] + problems)
        manifest["opening_goal"] = G

        label = SegmentLabel()
        policy = KeyframePolicy(params.keyframes_per_hold, params.keyframe_every_s)
        keyframes: list[Any] = [policy, None]  # the writer is swapped in per excursion
        buffer = make_sampling_buffer_class(donor, label, keyframes)()
        recorder = make_roi_recorder_class(donor)(buffer=buffer, robot=world.obs_recorder, cam_wrist=world.cam_wrist, cam_base=world.cam_base, poll_hz=1000.0)
        ownership = MotionOwnership(journal)
        recorder.start()
        recorder_started = True
        recorder_preflight(recorder, buffer, {"config_id": config_id, "component": comp, "sample_id": f"{run_id}_preflight", "run_id": run_id, "preflight": True},
                           float((cfg.get("recording") or {}).get("hold_timeout_s", 3.0)), manifest, clock=clock, sleep=sleep)

        def poll_stop(tag: str) -> dict[str, Any] | None:
            """A typed s/q as a step result (legs poll inside execute_linear_legs; holds and episode starts poll here); q runs the stop stack."""
            key = op.poll()
            if key == "q":
                journal.write("hard_abort", tag=tag, **hard_abort(world.robot).to_dict())
            return {"ok": False, "fault": None, "operator_stop": key == "s", "hard_abort": key == "q"} if key in ("s", "q") else None

        def run_steps(steps: list[Any], tag: str) -> dict[str, Any]:
            """Execute the steps in order; the recorder gate opens with the first segment label; s/q end a hold.
            The last step (the post hold) is not polled: a key typed there is read by the next episode's top poll, so it never
            turns a completed episode into a stopped one."""
            out: dict[str, Any] = {"ok": True, "fault": None, "operator_stop": False, "hard_abort": False, "receipts": [], "hold_poses": {}}
            for i, step in enumerate(steps):
                if step.kind == "hold":
                    settle = wait_settled(world.obs_main, cell.motion().settle, clock=clock, sleep=sleep)
                    if not settle.settled:
                        return {**out, "ok": False, "fault": f"hold_not_settled:{step.phase}:{step.role}"}
                    out["hold_poses"][step.role] = _tcp(world.robot)
                    label.set(step.phase, step.control_source, i, step.role)
                    policy.start_segment("hold", step.seconds, clock())
                    recorder.set_phase(RECORDER_GATE_PHASE)
                    sleep(step.seconds)
                    stop = poll_stop(f"{tag}:{i}") if i < len(steps) - 1 else None
                    if stop:
                        return {**out, **stop}
                else:
                    label.set(step.phase, step.control_source, i, moving=True)
                    policy.start_segment("move", None, clock())
                    recorder.set_phase(RECORDER_GATE_PHASE)
                    res = execute_linear_legs(rt, ownership, step.legs, tag=f"{tag}:{i}")
                    out["receipts"] += res["receipts"]
                    if not res["ok"]:
                        return {**out, **{k: res[k] for k in ("ok", "fault", "operator_stop", "hard_abort")}}
            return out

        def stop_of(res: dict[str, Any]) -> tuple[str, str | None]:
            reason = "hard_abort_operator" if res["hard_abort"] else ("operator_stop" if res["operator_stop"] else "fault")
            return reason, ((res["fault"] or "stop_not_confirmed") if reason == "fault" else None)

        # the recorded opening (episode index -1) and then the excursions, all through one save path
        # an above excursion gives the recorded descent only: its setup played backwards would leave the start for another goal
        episodes = [(-1, opening_p, opening, ["recorded_approach"])] + [(i, p, steps, ["recorded_approach"] if p.start_above else DEMO_SOURCES) for i, (p, steps) in enumerate(zip(plans, scripts))]
        go = preconfirmed or rt.confirm_motion(
            f"approach collection for {comp} on config {config_id} (board {board_id}): {len(plans)} excursions, clearance {params.clearance_mm} mm, "
            f"start box +-{params.start_box_xy_mm} mm (outer +-{outer} mm), gripper {params.gripper_raw} raw; opening approach onto G from the current pose first "
            f"(start pose differs from the taught orientation by {rot_deg:.2f} deg; the opening's lateral leg adopts G's orientation)"
            + (f"; {starts_note}" if args.shell or prep.above else "")
        )
        if not go:
            stop_reason, episodes = "operator_declined_start", []
        with op.keys():
            for idx, plan, steps, demo_sources in episodes:
                sample_id = f"{run_id}_opening" if idx < 0 else f"{run_id}_e{idx:04d}"
                stop = poll_stop(f"b_episode:{sample_id}")
                if stop:
                    stop_reason, fault = stop_of(stop)
                    break
                sample_root = session_dir / sample_id
                identity = {"config_id": config_id, "board_id": board_id, "component": comp, "sample_id": sample_id, "run_id": run_id, "excursion_index": idx, "reference_hash": ref["_hash"]}
                writer = KeyframeWriter(params.keyframe_format, sample_root / "native_staging")
                writer.start()
                keyframes[1] = writer
                drops0 = recorder.drop_count
                recorder.identity = identity
                buffer.start()
                res = run_steps(steps, f"b_episode:{sample_id}")
                recorder.set_phase(None)
                sleep(0.05)  # let an in-flight donor frame land before export
                frames = list(buffer.frames)  # one snapshot: everything below uses it
                kf = finish_keyframes(writer)
                drops = recorder.drop_count - drops0
                segments = frame_segments(frames)
                got_post = any(sg["role"] == "post" for sg in segments)  # the goal state was recorded (v2's got_hold)
                ok = res["ok"] and got_post and not drops and kf["failed"] == 0
                outcome = "settled_at_goal" if ok else ("operator_stop" if res["operator_stop"] else ("hard_abort" if res["hard_abort"] else "incomplete"))
                fps = measured_fps(frames)
                extra = {
                    "board_id": board_id, "mode": "approach", "excursion_index": idx, "goal_pose": plan.goal_pose, "goal_offset_mm_tool": plan.goal_offset_mm,
                    "start_pose_requested": plan.start_pose, "start_pose_measured": res["hold_poses"].get("start") if idx >= 0 else plan.start_pose,
                    "start_offset_mm_tool": plan.start_offset_mm, "start_in_outer": plan.start_in_outer, "start_in_shell": plan.start_in_shell, "start_above": plan.start_above, "start_rotation_perturbation_deg": plan.rotation,
                    "approach_height_mm": plan.approach_height_mm, "z_ref": z_ref, "g_yaw_deg": plan_doc["g_yaw_deg"], "approach_clearance_mm": params.clearance_mm,
                    "preinsert_height_mm": params.preinsert_mm, "segments": segments, "visit_outcome": outcome,
                    "keyframes": {"format": params.keyframe_format, "written": kf["written"], "failed": kf["failed"], "records": "records.jsonl"},
                    "gripper_raw_commanded": grip["commanded"], "gripper_raw_measured": grip["measured"], "approach_prompt": params.approach_prompt,
                    "demo_sources_available": demo_sources, **({"start_vs_reference_rotation_deg": rot_deg} if idx < 0 else {}),
                }
                visit = {"index": idx, "sample_id": sample_id, **extra, "frames": len(frames), "dropped_frames": drops, "keyframe_failures": kf["failures"], "measured_fps": fps, "receipts": res["receipts"]}
                if frames:
                    ep = donor.module.DatasetWriter(data_dir=str(sample_root), components=[comp]).save_unified_episode_from_frames(
                        frames=frames,
                        phase_segments=segments,
                        component=comp,
                        metadata={
                            **extra, "config_id": config_id, "sample_id": sample_id, "world_mode": world.mode,
                            "language_instruction": donor.module.generate_instruction(comp, None), "zone_selected": None, "had_correction": False,
                            "sample_identity": identity, "reference_pose": G, "reference_hash": ref["_hash"], "dropped_frames": drops,
                            "fps": fps, "fps_note": "measured from wrist frame timestamps (the writer's default 30 is not used)",
                            "third_view": third_view_description(), "views_per_frame": {"base": "base_rgb", "wrist": "wrist_rgb", "wrist_roi": "wrist_roi_rgb"},
                            "donor_entry_sha256": donor.identity["entry_sha256"],
                        },
                    )
                    store_keyframes(ep, writer, kf, {"sample_id": sample_id, "run_id": run_id, "config_id": config_id, "component": comp, "board_id": board_id, "reference_id": ref["_hash"],
                                                  "G": G, "goal_pose": plan.goal_pose, "yaw": yaw, "mode": "approach", "world_mode": world.mode, "excursion_index": idx, "demo_sources_available": demo_sources})
                    visit["episode_dir"] = str(ep)
                buffer.export()  # clear (frames were saved above from a copy)
                if idx < 0:
                    manifest["opening"] = visit
                else:
                    manifest["visits"].append(visit)
                    if ok:
                        completed += 1
                    else:
                        incomplete += 1
                    update_ledger()
                journal.write("visit_end", index=idx, outcome=outcome, frames=len(frames), dropped=drops, keyframes_failed=kf["failed"])
                if drops:
                    fault, stop_reason = f"{drops} dropped frame(s) during the episode (donor recorder swallowed them): {recorder.drop_error}", "fault"
                    break
                if kf["failed"]:
                    fault, stop_reason = f"keyframe store failed ({kf['failed']}): {kf['failures'][:3]}", "fault"
                    break
                if not res["ok"]:
                    stop_reason, fault = stop_of(res)
                    break
                if not got_post:
                    fault, stop_reason = "no frame recorded in the goal hold (cameras not publishing?)", "fault"
                    break
    except UnboundConfigError as exc:
        stop_reason, fault = "refused_before_motion", str(exc)
        raise
    except Exception as exc:  # noqa: BLE001 - every fault is recorded, exit 3, never retried, never homed
        fault, stop_reason = f"{type(exc).__name__}: {exc}", "fault"
    finally:
        stop_run(world, recorder, recorder_started, close_world=owns_world)
        summary = {"run_id": run_id, "run_dir": str(run_dir), "config_id": config_id, "component": comp, "completed": completed, "planned": len(plans), "stop_reason": stop_reason, "fault": fault,
                   "dropped_frames_total": getattr(recorder, "drop_count", 0), "no_automatic_home": True, "completed_excursions": completed, "incomplete_excursions": incomplete}
        if run_dir_made:
            summary["ledger_cell"] = update_ledger() if go else None
            manifest.update({"ended_at": clock(), "summary": summary})
            write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(summary, indent=2))
    return RunOutcome(3 if (fault or stop_reason == "hard_abort_operator") else 0, stop_reason, completed, incomplete)


# ---------------------------------------------------------------------------
# One placement, one flow: teach-all and collect
# ---------------------------------------------------------------------------


def refuse_live_without_tty(args: argparse.Namespace, op: OperatorInput | None) -> None:
    """Live without a TTY would let piped input pass the Enter confirmations with s/q disabled: refuse before any client."""
    is_tty = getattr(op, "is_tty", None)
    if args.live and not getattr(args, "dry_run", False) and callable(is_tty) and not is_tty():
        raise UnboundConfigError(["live automatic motion needs an interactive TTY (Enter confirmation and s/q keys); refusing before any client is built"])


def cmd_teach_all(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, world_builder: Callable[..., World] | None = None,
                  sim_joints: Sequence[float] | None = None, joystick_factory: Callable[[], Any] | None = None) -> int:
    """Teach every component in ``COMPONENT_ORDER`` whose ``<out-dir>/<component>_G.json`` is missing (existing files are
    skipped, so a re-run resumes), with one world and one joystick, then bind ``workspace_bounds`` from the cpu G."""
    cfg = load_config(args.config)
    check_config_id(args.config_id)
    if not CONFIG_ID_RE.match(args.board_id):
        raise UnboundConfigError([f"board id {args.board_id!r} must match {CONFIG_ID_RE.pattern}"])
    unbound = [f"components.{c}.gripper_raw" for c in COMPONENT_ORDER if is_unbound(((cfg.get("components") or {}).get(c) or {}).get("gripper_raw"))]
    if is_unbound((cfg.get("approach") or {}).get("gripper_tolerance_counts")):
        unbound.append("approach.gripper_tolerance_counts")
    if unbound:
        raise UnboundConfigError(["teach-all commands each component's gripper_raw within approach.gripper_tolerance_counts: bind "] + unbound)
    if args.live and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    op = operator or (TerminalOperator() if args.live else None)
    refuse_live_without_tty(args, op)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for comp in COMPONENT_ORDER:
        out = out_dir / f"{comp}_G.json"
        if out.exists():
            print(f"{comp}: {out} exists, skipped")
        else:
            todo.append((comp, out))
    if todo:
        world = build_world(args, cfg, load_donor(cfg["donor_root"]) if args.live else None, world_builder, clock=clock, sim_joints=sim_joints)
        agent = None
        try:
            for comp, out in todo:
                if args.live and agent is None:  # constructed once for the whole command; its driver thread runs per component
                    agent = open_joystick(cfg["donor_root"], op, joystick_factory=joystick_factory, sleep=sleep)
                doc = teach_component(world, cfg, comp, args.board_id, args.config_id, out, op, live=args.live, joystick=agent, clock=clock, sleep=sleep)
                print(json.dumps({"reference": str(out), "tcp_pose": doc["tcp_pose"], "mode": doc["mode"]}, indent=2))
        finally:
            if agent is not None:
                agent.close()
            world.close()
    return cmd_bind_workspace(argparse.Namespace(config=args.config, reference=str(out_dir / "cpu_G.json")))


def cmd_collect(
    args: argparse.Namespace,
    *,
    operator: OperatorInput | None = None,
    clock=time.time,
    sleep=time.sleep,
    world_builder: Callable[..., World] | None = None,
    donor_loader: Callable[[str], Donor] = load_donor,
    sim_joints: Sequence[float] | None = None,
) -> int:
    """Collect the whole placement in ``COMPONENT_ORDER``: per component a transfer to G + clearance, the approach run, the
    shell run and (a config with ``approach.budget.above_excursions_per_cell``) the above run for what the ledger says remains,
    then the operator removes the part and presses Enter (the manual version)
    or, with ``--auto-remove``, the donor skill removes it (cpu is only collected). One world."""
    from . import experiment_b_approach as A  # that module imports this one
    from .experiment_b_ledger import LEDGER_NAME, cell_key, load_ledger, record_removal, remaining

    cfg = load_config(args.config)
    require_v2_config(cfg, "approach")
    config_id = check_config_id(args.config_id)
    if args.live and not args.dry_run and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live mode requires --confirm-hardware")
    op = operator or (None if args.dry_run else TerminalOperator())
    refuse_live_without_tty(args, op)
    out_root = check_output_root(args.output_root, cfg["donor_root"])
    ledger_path = Path(args.ledger) if args.ledger else out_root / LEDGER_NAME
    ledger = load_ledger(ledger_path)
    ref_mode = "sim" if args.sim else ("live" if args.live else None)
    refs = {c: Path(args.refs) / f"{c}_G.json" for c in COMPONENT_ORDER}
    ref_docs = {c: load_reference(path, config_id, c, ref_mode, require_v2=True) for c, path in refs.items()}
    for comp, path in refs.items():
        board = ref_docs[comp]["board_id"]
        if board != args.board_id:
            raise UnboundConfigError([f"{path} was taught on board {board!r}, not {args.board_id!r}"])
    auto = args.auto_remove
    budget = cfg["approach"]["budget"]
    approach_budget = cfg["approach"]["auto_remove"]["excursions_per_cell"] if auto else budget["excursions_per_cell"]
    above_budget = budget.get("above_excursions_per_cell", 0)  # absent or 0: no above run
    lift_m = donor_constant(cfg["donor_root"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def counts(comp: str) -> dict[str, int]:
        """Completed excursions of the component's ledger cells, with their budgets."""
        cells = load_ledger(ledger_path)["cells"]
        a, sh, ab = (cells.get(cell_key(args.board_id, config_id, k), {}).get("completed", 0) for k in (comp, f"{comp}|shell", f"{comp}|above"))
        return {"approach": a, "approach_budget": approach_budget, "shell": sh, "shell_budget": budget["shell_excursions_per_cell"], "above": ab, "above_budget": above_budget}

    def tally(c: dict[str, int]) -> str:
        return f"approach {c['approach']}/{c['approach_budget']}, shell {c['shell']}/{c['shell_budget']}" + (f", above {c['above']}/{c['above_budget']}" if above_budget else "")

    rows, todo = [], []
    for comp in COMPONENT_ORDER:
        rem_a = remaining(ledger, cell_key(args.board_id, config_id, comp), approach_budget)
        rem_s = remaining(ledger, cell_key(args.board_id, config_id, f"{comp}|shell"), budget["shell_excursions_per_cell"])
        rem_ab = remaining(ledger, cell_key(args.board_id, config_id, f"{comp}|above"), above_budget) if above_budget else 0
        why = shell_problems(cfg["components"][comp], comp) if rem_s else []
        runs = []
        for kind, n in (("", rem_a), ("shell", 0 if why else rem_s), ("above", rem_ab)):
            if n:
                sub = argparse.Namespace(config=args.config, config_id=config_id, component=comp, reference=str(refs[comp]), shell=kind == "shell", above=kind == "above", num_excursions=n,
                                         live=args.live, sim=args.sim, dry_run=args.dry_run, confirm_hardware=args.confirm_hardware, output_root=args.output_root, ledger=str(ledger_path),
                                         run_id=f"collect_{stamp}_{comp}" + (f"_{kind}" if kind else ""), seed=None)
                runs.append((sub, prepare_approach(sub, cfg, op, auto=auto)))
        # budgets met but the part not removed yet -> the component is resumed at its removal
        removal_ok = (ledger["cells"].get(cell_key(args.board_id, config_id, comp), {}).get("removal") or {}).get("ok")
        pending = auto and comp != "cpu" and not runs and not removal_ok
        rows.append({"component": comp, "remaining_approach": rem_a, "remaining_shell": rem_s, **({"remaining_above": rem_ab} if above_budget else {}), "shell_skipped": why or None,
                     "done": not runs and not pending, "removal_pending": pending})
        if runs or pending:
            todo.append((comp, runs))
    plan = {
        "mode": "dry_run" if args.dry_run else ("sim" if args.sim else "live"), "board_id": args.board_id, "config_id": config_id, "auto_remove": auto, "order": list(COMPONENT_ORDER),
        "components": rows, "refs": {c: str(p) for c, p in refs.items()}, "ledger": str(ledger_path), "lift_z_m": lift_m,
        "home_first": f"each component starts from the donor HOME: LIFT base +Z by {lift_m} m, then move_joints to configs/home_position.json "
                      "(speed 0.5, accel 0.3, as run_collection.py homes), skipped when the arm is already within 0.02 rad of HOME; journaled b_home",
        "transfer": f"per component: set and verify its gripper (arm still), then LIFT base +Z by {lift_m} m -> LATERAL at max(z_current, z_target)+{lift_m} m (adopts G's orientation) "
                    "-> DESCEND vertically over G to the height of lateral travel (the region's top + approach_clearance_mm); every waypoint inside workspace_bounds; journaled b_transfer, never recorded",
    }
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0
    for r in rows:
        if r["done"]:
            c = counts(r["component"])
            print(f"{r['component']} done: {tally(c)} (ledger)" + (f"; shell skipped: {r['shell_skipped']}" if r["shell_skipped"] else ""))
    for r in rows:
        if r["shell_skipped"] and not r["done"]:
            print(f"{r['component']}: shell run skipped: {r['shell_skipped']}")
    if not todo:
        print(f"campaign complete for board {args.board_id}, config {config_id}")
        return 0

    donor = donor_loader(cfg["donor_root"])
    world = build_world(args, cfg, donor, world_builder, clock=clock, sim_joints=sim_joints)
    try:
        executor = build_removal_executor(cfg, world.robot) if auto else None  # once per command
        after = "then its skill removes the part (cpu is only collected)" if auto else "with a stop to remove the part after each"
        go = op.confirm(("[LIVE] " if args.live else "") + f"collect board {args.board_id}, config {config_id}: {', '.join(c for c, _ in todo)} in this order, each a transfer, its approach run "
                        f"and its shell run{' and its above run' if above_budget else ''}, {after}. Press Enter to start", "GO")
        if not go:
            print("not started (declined)")
            return 0
        journal, rt = run_runtime(out_root / config_id / "_auto_runs" / f"collect_{stamp}", CellConfig(raw=cfg, path=str(args.config)), world, op, args.live, clock=clock, sleep=sleep)
        ownership = MotionOwnership(journal)
        workspace = WorkspaceBounds.from_dict(cfg["workspace_bounds"])
        home = [float(v) for v in json.loads((Path(cfg["donor_root"]) / "configs" / "home_position.json").read_text())["joints_rad"]]
        settle_cfg = CellConfig(raw=cfg).motion().settle
        for k, (comp, runs) in enumerate(todo):
            G = ref_docs[comp]["tcp_pose"]
            params = runs[0][1].params if runs else A.approach_params(cfg, comp, auto=auto)[0]
            # every component starts from HOME: the donor's own homing (lift, then moveJ), then the transfer
            q = [float(v) for v in np.asarray(world.obs_main.get_observations()["joint_positions"], dtype=float).reshape(-1)[:6]]
            at_home = max(abs(a - b) for a, b in zip(q, home)) <= 0.02
            if not at_home:
                cur = _tcp(world.robot)
                lift = [cur[0], cur[1], cur[2] + lift_m, *cur[3:]]
                if not workspace.contains(lift[:3]):
                    raise UnboundConfigError([f"home lift before {comp} refused before moving: {[round(v, 4) for v in lift[:3]]} outside workspace_bounds"])
                with op.keys():
                    res = execute_linear_legs(rt, ownership, [("home_lift", lift)], tag=f"b_home:{comp}")
                if res["operator_stop"]:
                    print(f"stopped before homing for {comp}; run collect again to resume (ledger {ledger_path})")
                    return 0
                if not res["ok"]:
                    print(f"home lift before {comp} ended: {'hard abort' if res['hard_abort'] else res['fault'] or 'stop not confirmed'}", file=sys.stderr)
                    return 3
                world.robot.move_joints(home, speed=0.5, accel=0.3)
                settle = wait_settled(world.obs_main, settle_cfg, clock=clock, sleep=sleep)
                if not settle.settled:
                    print(f"arm did not settle at HOME before {comp} ({settle.reason})", file=sys.stderr)
                    return 3
            journal.write("b_home", component=comp, skipped=at_home, home_joints=home)
            require_gripper(world, cfg, params.gripper_raw, params.gripper_tolerance_counts, {}, clock=clock, sleep=sleep)
            target = [G[0], G[1], A.z_ref(G, component_geometry(cfg, comp)[0]) + params.clearance_mm / 1000.0, *G[3:]]
            legs = transfer_legs(_tcp(world.robot), target, lift_m)
            outside = [f"{n} {[round(v, 4) for v in wp[:3]]}" for n, wp in legs if not workspace.contains(wp[:3])]
            if outside:
                raise UnboundConfigError([f"transfer to {comp} refused before moving: waypoints outside workspace_bounds: {outside}"])
            with op.keys():
                res = execute_linear_legs(rt, ownership, legs, tag=f"b_transfer:{comp}")
            journal.write("b_transfer", component=comp, target=target, legs=[[n, wp] for n, wp in legs], ok=res["ok"], operator_stop=res["operator_stop"], hard_abort=res["hard_abort"], fault=res["fault"])
            if res["operator_stop"]:
                print(f"stopped during the transfer to {comp}; run collect again to resume (ledger {ledger_path})")
                return 0
            if not res["ok"]:
                print(f"transfer to {comp} ended: {'hard abort' if res['hard_abort'] else res['fault'] or 'stop not confirmed'}", file=sys.stderr)
                return 3
            if not runs:  # resume at the removal: back onto G, a valid grasp pose
                with op.keys():
                    res = execute_linear_legs(rt, ownership, [("approach_descend", list(G))], tag=f"b_removal_descend:{comp}")
                if res["operator_stop"]:
                    print(f"stopped before the removal of {comp}; run collect --auto-remove again to resume (ledger {ledger_path})")
                    return 0
                if not res["ok"]:
                    print(f"descent onto {comp} G ended: {'hard abort' if res['hard_abort'] else res['fault'] or 'stop not confirmed'}", file=sys.stderr)
                    return 3
            for sub, prep in runs:
                outcome = approach_body(sub, cfg, prep, donor, world, op, preconfirmed=True, owns_world=False, clock=clock, sleep=sleep)
                if outcome.rc:
                    return outcome.rc
                if outcome.stop_reason == "operator_stop":
                    print(f"{sub.run_id} stopped; run collect again to resume (ledger {ledger_path})")
                    return 0
            c = counts(comp)
            done = f"{comp} DONE: {tally(c)} (ledger)"
            if auto and comp != "cpu":  # unattended: the skill removes the part at once, then the next component (no prompt)
                print(f"{comp} collected: removing it with its skill (zone {REMOVAL_ZONES[comp]})")
                ok, info = executor.execute(comp, trigger_tcp_raw=np.asarray(world.robot.get_tcp_pose_raw(), dtype=float))
                journal.write("b_removal", component=comp, skill=comp, ok=ok, info=info)
                record_removal(ledger_path, board_id=args.board_id, config_id=config_id, component=comp, ok=ok, skill=comp, info=info, clock=clock)
                if not ok:
                    print(f"removal of {comp} failed: {info}; the arm is where the skill left it. Remove the {comp} by hand, or re-run collect --auto-remove, "
                          f"which retries the removal first (ledger {ledger_path})", file=sys.stderr)
                    return 3
                done = f"{comp} DONE: {tally(c)}, removed (skill ok)"
            if k + 1 == len(todo):
                print(done)
                print(f"campaign complete for board {args.board_id}, config {config_id}")
            elif auto:
                print(done)
            elif not op.confirm(f"{done}. Remove the {comp} from the board, then press Enter to start {todo[k + 1][0]}", "GO"):
                print(f"ended after {comp}; run collect again to resume (ledger {ledger_path})")
                return 0
    finally:
        world.close()
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m frontier_disassembly.experiment_b", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True, help="configs/experiment_b.example.json (copy and bind)")
        p.add_argument("--config-id", required=True, help="source-board placement/config id, e.g. config_001")
        p.add_argument("--component", required=True, choices=COMPONENTS)

    def mode(p: argparse.ArgumentParser, required: bool) -> None:
        g = p.add_mutually_exclusive_group(required=required)
        g.add_argument("--sim", action="store_true", help="inert fake arm/cameras; no sockets")
        g.add_argument("--live", action="store_true", help="real T1/T2 via the original pipeline's clients")
        p.add_argument("--confirm-hardware", action="store_true")

    t = sub.add_parser("teach", help="set and verify the component's gripper, then (live: the donor's joystick drives the arm, the operator brings the tool to G and presses Enter) record the settled TCP pose as this config/component's reference G (no arm motion)")
    common(t)
    t.add_argument("--board-id", required=True, help="physical source board, e.g. boardA")
    t.add_argument("--out", required=True)
    mode(t, True)
    r = sub.add_parser("run", help="automatic nearby collection around G (static visits or approach excursions)")
    common(r)
    r.add_argument("--reference", required=True)
    r.add_argument("--mode", choices=("static", "approach"), default="static", help="static: settled visits inside the region; approach: scripted excursions onto G")
    r.add_argument("--num-positions", type=int, help="static only: visits for this invocation (not a campaign budget)")
    r.add_argument("--num-excursions", type=int, help="approach only: excursions for this invocation")
    r.add_argument("--shell", action="store_true", help="static: visit the shell; approach: sample every start in the shell ring (correction excursions, needs shell_mm, shell_min_height_mm)")
    r.add_argument("--above", action="store_true", help="approach only: every start straight above its goal, approach.above_mm above the region's top; the approach is one vertical descent (own ledger cell)")
    r.add_argument("--ledger", default=None, help="campaign ledger JSON (default <output-root>/CAMPAIGN_LEDGER.json)")
    r.add_argument("--output-root", required=True)
    r.add_argument("--run-id", default=None)
    r.add_argument("--seed", type=int, default=None, help="default: derived from config id + component (+ run id in approach mode) (recorded)")
    r.add_argument("--dry-run", action="store_true", help="validate and print the sampled positions; no client, no motion")
    mode(r, False)
    ta_help = "teach every component in the order cpu_fan, ram, connector, graphic_card, cpu (existing <out-dir>/<component>_G.json are skipped), then bind workspace_bounds from cpu G"
    ta = sub.add_parser("teach-all", help=ta_help, description=ta_help)
    ta.add_argument("--config", required=True, help="configs/experiment_b.example.json (copy and bind); workspace_bounds is written into it at the end")
    ta.add_argument("--config-id", required=True, help="source-board placement/config id, e.g. config_001")
    ta.add_argument("--board-id", required=True, help="physical source board, e.g. boardA")
    ta.add_argument("--out-dir", required=True, help="directory for the five references <component>_G.json")
    mode(ta, True)
    co_help = ("collect the placement component by component in the order cpu_fan, ram, connector, graphic_card, cpu: transfer to G + clearance, the approach run and the "
               "shell run for what the ledger says remains, then remove the part and press Enter for the next")
    co = sub.add_parser("collect", help=co_help, description=co_help)
    co.add_argument("--config", required=True, help="the bound config (workspace_bounds set by teach-all)")
    co.add_argument("--config-id", required=True, help="source-board placement/config id, e.g. config_001")
    co.add_argument("--board-id", required=True, help="physical source board, e.g. boardA")
    co.add_argument("--refs", required=True, help="the teach-all --out-dir holding <component>_G.json")
    co.add_argument("--output-root", required=True)
    co.add_argument("--ledger", default=None, help="campaign ledger JSON (default <output-root>/CAMPAIGN_LEDGER.json)")
    co.add_argument("--dry-run", action="store_true", help="print the plan (order, remaining per component, transfer rule); no client, no motion")
    co.add_argument("--auto-remove", action="store_true", help="the automatic version (spec 6.10): 60 mm start hemisphere, 300 approach excursions per cell; unattended after the start Enter: "
                    "after each component but cpu SEA-VLA's skill removes the part to its zone at once; a failed removal exits 3 and a re-run retries it first")
    mode(co, False)
    w_help = "write workspace_bounds into the config from the taught cpu G: floor = cpu G.z - 5 mm, XY +-0.5 m, top +0.5 m (a backstop the arm never reaches)"
    w = sub.add_parser("bind-workspace", help=w_help, description=w_help)
    w.add_argument("--config", required=True, help="the config to bind in place, e.g. configs/experiment_b.json")
    w.add_argument("--reference", required=True, help="the cpu reference G taught for this placement (teach --component cpu)")
    return ap


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.cmd == "teach":
            return cmd_teach(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "world_builder", "sim_joints", "joystick_factory")})
        if args.cmd == "bind-workspace":
            return cmd_bind_workspace(args)
        if args.cmd == "teach-all":
            return cmd_teach_all(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "world_builder", "sim_joints", "joystick_factory")})
        if args.cmd == "collect":
            if not (args.dry_run or args.sim or args.live):
                ap.error("collect needs one of --dry-run, --sim, --live")
            return cmd_collect(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "world_builder", "donor_loader", "sim_joints")})
        if not (args.dry_run or args.sim or args.live):
            ap.error("run needs one of --dry-run, --sim, --live")
        if args.mode == "approach":
            if args.num_excursions is None:
                ap.error("--mode approach needs --num-excursions")
            return run_approach(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "world_builder", "donor_loader", "sim_joints")})
        if args.above:
            ap.error("--above needs --mode approach")
        if args.num_positions is None:
            ap.error("--mode static needs --num-positions")
        return cmd_run(args, **{k: v for k, v in injected.items() if k in ("operator", "clock", "sleep", "world_builder", "donor_loader", "sim_joints")})
    except (HardwareConfirmationRequired, UnboundConfigError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except CellFault as exc:
        print(f"FAULT: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
