"""Pure geometry for judge collection and the terminal-heavy probe.

Frames, UR5e flange FK with a fixed repaired flange-to-TCP transform, pose
errors against a taught reference, per-component region normalisation,
static-pose binding from a dimensionless plan, and lift/lateral/descend
waypoint generation. Importing this module touches no hardware.

Conventions
-----------
* A ``pose6`` is ``[x, y, z, rx, ry, rz]`` in the robot base frame with an
  axis-angle rotation vector (radians), the same layout as the controller TCP
  pose (``get_tcp_pose_raw``) used by the SEA-VLA donor stack.
* ``ee_pos_quat`` from the donor observation dict is ``[x, y, z, qx, qy, qz, qw]``
  (scipy ``as_quat`` scalar-last order, produced in ``src/robots/ur.py``).
* The *goal frame* is the tool frame at the taught reference pose G. Component
  axes (``long``, ``short``, ``approach_away``) are bound per component as unit
  axes of that goal frame; they are never assumed to be tool +z.
* ``approach_away`` points away from the contact surface. Positive offsets
  along it move away from the component; negative offsets are never generated.

Two frame contracts live here and must not be mixed
---------------------------------------------------
* **v1 (legacy, goal frame).** ``ComponentAxisMap`` / ``RegionSpec`` /
  ``pose_error`` / ``ComponentBinding`` / ``bind_static_target``: offsets and
  errors are along bound component axes of the goal frame (rotated with G).
  Preserved unchanged for ``capture plan`` / ``run --session`` and old records.
  ``pose_error_goal_frame_v1`` and ``bind_static_target_goal_frame_v1`` are
  explicit aliases of those functions.
* **v2 (robot base frame).** The x/y/z of the sampling are the robot-BASE EEF
  translation axes (accepted TCP convention): never tool- or G-local, never
  rotated with G. ``BaseSampling`` / ``bind_base_target`` apply requested
  offsets directly in base coordinates at G; ``BaseRegionSpec`` /
  ``base_frame_error`` measure and score the error per base axis. Only
  quantities that were supplied are bound; everything else is ``None`` /
  ``UNBOUND`` and is masked, never defaulted. The rotation-perturbation
  convention is a separate contract and is UNBOUND: rows with a nonzero planned
  rotation are refused rather than improvised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from . import label_rules

COMPONENTS: tuple[str, ...] = ("cpu_fan", "ram", "connector", "graphic_card", "cpu")

AXIS_TOKENS: dict[str, np.ndarray] = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}

COMPONENT_AXIS_NAMES: tuple[str, str, str] = ("long", "short", "approach_away")

# UR5e published DH parameters (metres / radians). Same values as in the donor's
# own check of the forward kinematics.
UR5E_D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
UR5E_A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
UR5E_ALPHA = np.array([math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0])


class GeometryError(ValueError):
    """Raised for malformed frames, axis maps, or unbindable plans."""


# ---------------------------------------------------------------------------
# Rotation / pose helpers
# ---------------------------------------------------------------------------


def _vec(x: Any, n: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size != n:
        raise GeometryError(f"{name} must have {n} elements, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise GeometryError(f"{name} contains non-finite values")
    return arr


def rotvec_to_matrix(rv: Sequence[float]) -> np.ndarray:
    return Rotation.from_rotvec(_vec(rv, 3, "rotvec")).as_matrix()


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_rotvec()


def pose6_to_matrix(pose: Sequence[float]) -> np.ndarray:
    p = _vec(pose, 6, "pose6")
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(p[3:6])
    T[:3, 3] = p[:3]
    return T


def matrix_to_pose6(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise GeometryError("transform must be 4x4")
    return np.concatenate([T[:3, 3], matrix_to_rotvec(T[:3, :3])])


def quat_xyzw_to_rotvec(q: Sequence[float]) -> np.ndarray:
    """Scalar-last quaternion (scipy order) to rotation vector."""
    return Rotation.from_quat(_vec(q, 4, "quat")).as_rotvec()


def ee_pos_quat_to_pose6(ee_pos_quat: Sequence[float]) -> np.ndarray:
    """Donor ``ee_pos_quat`` (7) to ``pose6`` (rotvec)."""
    v = _vec(ee_pos_quat, 7, "ee_pos_quat")
    return np.concatenate([v[:3], quat_xyzw_to_rotvec(v[3:7])])


def pose6_to_ee_pos_quat(pose: Sequence[float]) -> np.ndarray:
    p = _vec(pose, 6, "pose6")
    return np.concatenate([p[:3], Rotation.from_rotvec(p[3:6]).as_quat()])


def rotation_geodesic_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    cos = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, cos))))


def rotation_about_axis(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = _vec(axis, 3, "axis")
    n = np.linalg.norm(a)
    if n < 1e-12:
        raise GeometryError("rotation axis must be non-zero")
    return Rotation.from_rotvec(a / n * float(angle_rad)).as_matrix()


# ---------------------------------------------------------------------------
# UR5e FK and fixed TCP transform
# ---------------------------------------------------------------------------


def _dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fk_flange(joints_rad: Sequence[float]) -> np.ndarray:
    q = _vec(joints_rad, 6, "joints")
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh(float(q[i]), UR5E_D[i], UR5E_A[i], UR5E_ALPHA[i])
    return T


def pose_after_joint_change(tcp_pose6: Sequence[float], joints_from: Sequence[float], joints_to: Sequence[float]) -> list[float]:
    """The TCP pose after the joints go from ``joints_from`` to ``joints_to``, given the TCP pose measured at ``joints_from``: the base-frame
    rigid motion of the nominal flange between the two joint vectors, applied to the measured pose. The tool offset is not needed, and what
    the nominal model differs from the controller's calibrated one cancels over a small move (on recorded frames, moves up
    to 58 mm: position within 0.21 mm of the measured pose, median 0.02 mm; rotation within 0.02 degrees)."""
    motion = fk_flange(joints_to) @ np.linalg.inv(fk_flange(joints_from))
    return [float(v) for v in matrix_to_pose6(motion @ pose6_to_matrix(tcp_pose6))]


@dataclass(frozen=True)
class FixedTcpTransform:
    """The fixed repaired flange-to-TCP transform used for a run.

    Values are *inputs* bound in the cell configuration. This module never
    fits or repairs them; it only records which transform produced a label.
    """

    transform_id: str
    translation_m: tuple[float, float, float]
    rotvec_rad: tuple[float, float, float]
    source: str = ""

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rotvec_to_matrix(self.rotvec_rad)
        T[:3, 3] = np.asarray(self.translation_m, dtype=np.float64)
        return T

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform_id": self.transform_id,
            "translation_m": [float(v) for v in self.translation_m],
            "rotvec_rad": [float(v) for v in self.rotvec_rad],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FixedTcpTransform":
        for key in ("transform_id", "translation_m", "rotvec_rad"):
            if d.get(key) in (None, "", "UNBOUND"):
                raise GeometryError(f"tcp_transform.{key} is unbound")
        t = _vec(d["translation_m"], 3, "tcp_transform.translation_m")
        r = _vec(d["rotvec_rad"], 3, "tcp_transform.rotvec_rad")
        return cls(
            transform_id=str(d["transform_id"]),
            translation_m=(float(t[0]), float(t[1]), float(t[2])),
            rotvec_rad=(float(r[0]), float(r[1]), float(r[2])),
            source=str(d.get("source", "")),
        )


def fk_tcp_pose6(joints_rad: Sequence[float], transform: FixedTcpTransform) -> np.ndarray:
    """TCP pose from joints using the fixed transform: T_tcp = T_flange(q) @ X."""
    return matrix_to_pose6(fk_flange(joints_rad) @ transform.matrix())


def pose_discrepancy(pose_a: Sequence[float], pose_b: Sequence[float]) -> tuple[float, float]:
    """(translation metres, rotation radians) between two pose6 values."""
    Ta, Tb = pose6_to_matrix(pose_a), pose6_to_matrix(pose_b)
    return (
        float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])),
        rotation_geodesic_rad(Ta[:3, :3], Tb[:3, :3]),
    )


# ---------------------------------------------------------------------------
# Component axis map and region
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentAxisMap:
    """Unit axes of the goal frame assigned to component axes."""

    long: str
    short: str
    approach_away: str

    def __post_init__(self) -> None:
        toks = (self.long, self.short, self.approach_away)
        for t in toks:
            if t not in AXIS_TOKENS:
                raise GeometryError(f"axis token {t!r} not in {sorted(AXIS_TOKENS)}")
        letters = [t[1] for t in toks]
        if len(set(letters)) != 3:
            raise GeometryError(f"axis map must use three distinct axes, got {toks}")

    def matrix(self) -> np.ndarray:
        """Columns are [long, short, approach_away] unit vectors in the goal frame."""
        return np.column_stack(
            [AXIS_TOKENS[self.long], AXIS_TOKENS[self.short], AXIS_TOKENS[self.approach_away]]
        )

    def axis(self, name: str) -> np.ndarray:
        if name not in COMPONENT_AXIS_NAMES:
            raise GeometryError(f"unknown component axis {name!r}")
        return AXIS_TOKENS[getattr(self, name)].copy()

    def to_dict(self) -> dict[str, str]:
        return {"long": self.long, "short": self.short, "approach_away": self.approach_away}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ComponentAxisMap":
        missing = [k for k in COMPONENT_AXIS_NAMES if d.get(k) in (None, "", "UNBOUND")]
        if missing:
            raise GeometryError(f"axis_map unbound for {missing}")
        return cls(long=str(d["long"]), short=str(d["short"]), approach_away=str(d["approach_away"]))


DEFAULT_TRANSLATION_BIN_EDGES: tuple[float, ...] = (0.5, 0.8, 1.0, 1.3, 2.0)
DEFAULT_ROTATION_BIN_EDGES: tuple[float, ...] = (0.5, 1.0, 1.5)
REGION_SHAPES: tuple[str, ...] = ("sphere", "strip", "ellipsoid")


@dataclass(frozen=True)
class RegionSpec:
    """Per-component success region. Values are provisional and configurable.

    ``sphere``: d = |e| / tau_long (isotropic; tau_long is the radius).
    ``strip``: d = max_i |e_i| / tau_i over (long, short, approach_away).
    ``ellipsoid``: d = sqrt(sum_i (e_i / tau_i)^2).
    """

    shape: str
    tau_long_mm: float
    tau_short_mm: float
    tau_approach_mm: float
    tau_rot_rad: float
    floor_margin_m: float = 0.005
    translation_bin_edges: tuple[float, ...] = DEFAULT_TRANSLATION_BIN_EDGES
    rotation_bin_edges: tuple[float, ...] = DEFAULT_ROTATION_BIN_EDGES
    values_status: str = "provisional"

    def __post_init__(self) -> None:
        if self.shape not in REGION_SHAPES:
            raise GeometryError(f"region shape {self.shape!r} not in {REGION_SHAPES}")
        for name in ("tau_long_mm", "tau_short_mm", "tau_approach_mm", "tau_rot_rad"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise GeometryError(f"region.{name} must be a positive number, got {v!r}")
        if list(self.translation_bin_edges) != sorted(self.translation_bin_edges):
            raise GeometryError("translation_bin_edges must be ascending")
        if list(self.rotation_bin_edges) != sorted(self.rotation_bin_edges):
            raise GeometryError("rotation_bin_edges must be ascending")

    def normalized_error(self, e_component_mm: Sequence[float]) -> float:
        e = _vec(e_component_mm, 3, "component error")
        taus = np.array([self.tau_long_mm, self.tau_short_mm, self.tau_approach_mm])
        if self.shape == "sphere":
            return float(np.linalg.norm(e) / self.tau_long_mm)
        if self.shape == "strip":
            return float(np.max(np.abs(e) / taus))
        return float(np.sqrt(np.sum((e / taus) ** 2)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "tau_long_mm": self.tau_long_mm,
            "tau_short_mm": self.tau_short_mm,
            "tau_approach_mm": self.tau_approach_mm,
            "tau_rot_rad": self.tau_rot_rad,
            "floor_margin_m": self.floor_margin_m,
            "translation_bin_edges": list(self.translation_bin_edges),
            "rotation_bin_edges": list(self.rotation_bin_edges),
            "values_status": self.values_status,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RegionSpec":
        required = ("shape", "tau_long_mm", "tau_short_mm", "tau_approach_mm", "tau_rot_rad")
        missing = [k for k in required if d.get(k) in (None, "", "UNBOUND")]
        if missing:
            raise GeometryError(f"region unbound for {missing}")
        return cls(
            shape=str(d["shape"]),
            tau_long_mm=float(d["tau_long_mm"]),
            tau_short_mm=float(d["tau_short_mm"]),
            tau_approach_mm=float(d["tau_approach_mm"]),
            tau_rot_rad=float(d["tau_rot_rad"]),
            floor_margin_m=float(d.get("floor_margin_m", 0.005)),
            translation_bin_edges=tuple(d.get("translation_bin_edges", DEFAULT_TRANSLATION_BIN_EDGES)),
            rotation_bin_edges=tuple(d.get("rotation_bin_edges", DEFAULT_ROTATION_BIN_EDGES)),
            values_status=str(d.get("values_status", "provisional")),
        )


def bin_index(value: float, edges: Sequence[float]) -> int:
    """Right-closed bins from the shared scorer: a value equal to an edge
    belongs to the bin below it, so normalized error 1.0 is still inside."""
    return label_rules.bin_index(value, edges)


# ---------------------------------------------------------------------------
# Pose error against the reference
# ---------------------------------------------------------------------------


@dataclass
class PoseError:
    translation_error_m: float
    rotation_error_rad: float
    error_base_m: list[float]
    error_goal_m: list[float]
    error_component_mm: list[float]
    correction_tool_m: list[float]
    floor_ok: bool
    floor_margin_m: float
    normalized_error: float  # shape-only, before the floor term
    position_eligibility: float  # max(shape error, downward floor ratio), shared scorer
    translation_bin: int
    rotation_bin: int
    inside_region: bool
    region: dict[str, Any]
    axis_map: dict[str, str]
    scorer_schema: str = label_rules.SCHEMA_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "translation_error_m": self.translation_error_m,
            "rotation_error_rad": self.rotation_error_rad,
            "error_base_m": self.error_base_m,
            "error_goal_m": self.error_goal_m,
            "error_component_mm": self.error_component_mm,
            "correction_tool_m": self.correction_tool_m,
            "floor_ok": self.floor_ok,
            "floor_margin_m": self.floor_margin_m,
            "normalized_error": self.normalized_error,
            "position_eligibility": self.position_eligibility,
            "translation_bin": self.translation_bin,
            "rotation_bin": self.rotation_bin,
            "inside_region": self.inside_region,
            "scorer_schema": self.scorer_schema,
            "region": self.region,
            "axis_map": self.axis_map,
            "label_source": "measured_pose_vs_reference",
        }


def pose_error(
    measured_pose6: Sequence[float],
    reference_pose6: Sequence[float],
    axis_map: ComponentAxisMap,
    region: RegionSpec,
) -> PoseError:
    """Geometric error of a measured TCP pose against the reference G.

    * ``error_base_m``: p_meas - p_ref in the base frame.
    * ``error_goal_m``: the same vector expressed in the goal frame (tool frame at G).
    * ``error_component_mm``: goal-frame error projected on (long, short, approach_away).
    * ``correction_tool_m``: displacement, in the *current* tool frame, that would
      move the TCP onto G. Reference information for an evaluator or a
      reanchoring agent; never a motion command.
    * ``floor_ok``: base-frame z test, z_meas >= z_ref - floor_margin (inclusive).
    * ``position_eligibility`` / ``translation_bin`` / ``inside_region`` come from the
      shared scorer ``label_rules`` (right-closed bins, floor folded into the
      position term, equality counts as inside). ``normalized_error`` stays the
      raw shape-only value.
    """
    Tm = pose6_to_matrix(measured_pose6)
    Tr = pose6_to_matrix(reference_pose6)
    e_base = Tm[:3, 3] - Tr[:3, 3]
    e_goal = Tr[:3, :3].T @ e_base
    e_comp_mm = (axis_map.matrix().T @ e_goal) * 1000.0
    correction_tool = Tm[:3, :3].T @ (Tr[:3, 3] - Tm[:3, 3])
    rot_err = rotation_geodesic_rad(Tm[:3, :3], Tr[:3, :3])
    d_shape = region.normalized_error(e_comp_mm)
    e_z = float(e_base[2])
    position = label_rules.position_eligibility(d_shape, e_z, region.floor_margin_m)
    floor_ok = bool(e_z >= -region.floor_margin_m)
    t_bin = label_rules.bin_index(position, region.translation_bin_edges)
    r_bin = label_rules.bin_index(rot_err / region.tau_rot_rad, region.rotation_bin_edges)
    inside = bool(label_rules.inside(d_shape, rot_err, region.tau_rot_rad, e_z, region.floor_margin_m))
    return PoseError(
        translation_error_m=float(np.linalg.norm(e_base)),
        rotation_error_rad=float(rot_err),
        error_base_m=[float(v) for v in e_base],
        error_goal_m=[float(v) for v in e_goal],
        error_component_mm=[float(v) for v in e_comp_mm],
        correction_tool_m=[float(v) for v in correction_tool],
        floor_ok=floor_ok,
        floor_margin_m=float(region.floor_margin_m),
        normalized_error=float(d_shape),
        position_eligibility=float(position),
        translation_bin=int(t_bin),
        rotation_bin=int(r_bin),
        inside_region=inside,
        region=region.to_dict(),
        axis_map=axis_map.to_dict(),
    )


# ---------------------------------------------------------------------------
# Workspace bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceBounds:
    low: tuple[float, float, float]
    high: tuple[float, float, float]

    def __post_init__(self) -> None:
        lo, hi = np.asarray(self.low), np.asarray(self.high)
        if lo.shape != (3,) or hi.shape != (3,):
            raise GeometryError("workspace bounds need 3 low and 3 high values")
        if np.any(lo >= hi):
            raise GeometryError("workspace low must be strictly below high on every axis")

    def contains(self, p: Sequence[float]) -> bool:
        v = _vec(p, 3, "position")
        return bool(np.all(v >= np.asarray(self.low)) and np.all(v <= np.asarray(self.high)))

    def to_dict(self) -> dict[str, Any]:
        return {"low": list(self.low), "high": list(self.high)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorkspaceBounds":
        if d.get("low") in (None, "UNBOUND") or d.get("high") in (None, "UNBOUND"):
            raise GeometryError("workspace_bounds unbound")
        lo = _vec(d["low"], 3, "workspace_bounds.low")
        hi = _vec(d["high"], 3, "workspace_bounds.high")
        return cls(low=tuple(float(v) for v in lo), high=tuple(float(v) for v in hi))


# ---------------------------------------------------------------------------
# Static pose binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedOffset:
    """One dimensionless row of the static plan. Not robot coordinates."""

    plan_pose_id: str
    component: str
    planned_session: str
    axis_1_scaled: float
    axis_2_scaled: float
    approach_away_scaled: float
    rotation_deg: float

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "PlannedOffset":
        try:
            return cls(
                plan_pose_id=row["plan_pose_id"],
                component=row["component"],
                planned_session=row.get("planned_session", ""),
                axis_1_scaled=float(row["offset_axis_1_scaled"]),
                axis_2_scaled=float(row["offset_axis_2_scaled"]),
                approach_away_scaled=float(row["offset_approach_away_scaled"]),
                rotation_deg=float(row["rotation_about_named_profile_axis_deg"]),
            )
        except KeyError as exc:
            raise GeometryError(f"plan row missing column {exc}") from exc


@dataclass(frozen=True)
class ComponentBinding:
    """Everything needed to turn a dimensionless plan row into a bounded target.

    All fields are bound per component in the collection configuration.
    """

    component: str
    axis_map: ComponentAxisMap
    axis_1_component_axis: str  # "long" | "short" | "approach_away"
    axis_2_component_axis: str
    scale_mm: dict[str, float]  # per component axis: mm for one scaled unit
    allowed_mm: dict[str, tuple[float, float]]  # per component axis: [min, max]
    rotation_axis: str  # component axis name the plan rotation is about
    rotation_deg_range: tuple[float, float]
    clearance_m: float
    approach_away_min_mm: float = 0.0

    def __post_init__(self) -> None:
        if self.component not in COMPONENTS:
            raise GeometryError(f"unknown component {self.component!r}")
        for name in (self.axis_1_component_axis, self.axis_2_component_axis, self.rotation_axis):
            if name not in COMPONENT_AXIS_NAMES:
                raise GeometryError(f"component axis {name!r} not in {COMPONENT_AXIS_NAMES}")
        if self.axis_1_component_axis == self.axis_2_component_axis:
            raise GeometryError("axis_1 and axis_2 must map to different component axes")
        if "approach_away" in (self.axis_1_component_axis, self.axis_2_component_axis):
            raise GeometryError("plan lateral axes may not be bound to approach_away")
        for ax in COMPONENT_AXIS_NAMES:
            if ax not in self.scale_mm or not math.isfinite(self.scale_mm[ax]) or self.scale_mm[ax] <= 0:
                raise GeometryError(f"scale_mm[{ax}] must be a positive number")
            if ax not in self.allowed_mm:
                raise GeometryError(f"allowed_mm[{ax}] missing")
            lo, hi = self.allowed_mm[ax]
            if not (lo <= hi):
                raise GeometryError(f"allowed_mm[{ax}] has min > max")
        if self.approach_away_min_mm < 0:
            raise GeometryError("approach_away_min_mm must be >= 0: never generate poses toward contact")
        if self.allowed_mm["approach_away"][0] < self.approach_away_min_mm:
            raise GeometryError("allowed_mm[approach_away] min is below approach_away_min_mm")
        if not (math.isfinite(self.clearance_m) and self.clearance_m > 0):
            raise GeometryError("clearance_m must be positive")
        if self.rotation_deg_range[0] > self.rotation_deg_range[1]:
            raise GeometryError("rotation_deg_range min > max")


@dataclass
class BoundTarget:
    plan_pose_id: str
    component: str
    planned_session: str
    offsets_mm: dict[str, float]
    rotation_deg: float
    rotation_axis: str
    target_pose6: list[float] | None
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations and self.target_pose6 is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_pose_id": self.plan_pose_id,
            "component": self.component,
            "planned_session": self.planned_session,
            "offsets_mm": self.offsets_mm,
            "rotation_deg": self.rotation_deg,
            "rotation_axis": self.rotation_axis,
            "target_pose6": self.target_pose6,
            "violations": list(self.violations),
            "ok": self.ok,
        }


def bind_static_target(
    planned: PlannedOffset,
    binding: ComponentBinding,
    reference_pose6: Sequence[float],
    workspace: WorkspaceBounds | None = None,
) -> BoundTarget:
    """Bind one plan row to a base-frame target pose with corridor checks.

    The plan's scaled offsets are multiplied by the bound per-axis scale and
    expressed along the bound component axes of the goal frame. Rotation is an
    intrinsic rotation about the bound component axis at G. Any violation is
    reported and leaves the row unexecutable; nothing is clamped silently.
    """
    violations: list[str] = []
    if planned.component != binding.component:
        violations.append(f"component_mismatch:{planned.component}!={binding.component}")
    offsets_mm = {ax: 0.0 for ax in COMPONENT_AXIS_NAMES}
    offsets_mm[binding.axis_1_component_axis] = planned.axis_1_scaled * binding.scale_mm[binding.axis_1_component_axis]
    offsets_mm[binding.axis_2_component_axis] = planned.axis_2_scaled * binding.scale_mm[binding.axis_2_component_axis]
    offsets_mm["approach_away"] = planned.approach_away_scaled * binding.scale_mm["approach_away"]

    for ax in COMPONENT_AXIS_NAMES:
        lo, hi = binding.allowed_mm[ax]
        if not (lo <= offsets_mm[ax] <= hi):
            violations.append(f"offset_out_of_range:{ax}={offsets_mm[ax]:.2f}mm not in [{lo},{hi}]")
    if offsets_mm["approach_away"] < binding.approach_away_min_mm:
        violations.append(
            f"approach_toward_contact:{offsets_mm['approach_away']:.2f}mm < {binding.approach_away_min_mm}mm"
        )
    lo_r, hi_r = binding.rotation_deg_range
    if not (lo_r <= planned.rotation_deg <= hi_r):
        violations.append(f"rotation_out_of_range:{planned.rotation_deg}deg not in [{lo_r},{hi_r}]")

    target: list[float] | None = None
    try:
        Tr = pose6_to_matrix(reference_pose6)
        M = binding.axis_map.matrix()
        off_goal_m = M @ (np.array([offsets_mm[a] for a in COMPONENT_AXIS_NAMES]) / 1000.0)
        p_target = Tr[:3, 3] + Tr[:3, :3] @ off_goal_m
        axis_goal = binding.axis_map.axis(binding.rotation_axis)
        R_target = Tr[:3, :3] @ rotation_about_axis(axis_goal, math.radians(planned.rotation_deg))
        T_target = np.eye(4)
        T_target[:3, :3] = R_target
        T_target[:3, 3] = p_target
        target = [float(v) for v in matrix_to_pose6(T_target)]
        if workspace is not None and not workspace.contains(p_target):
            violations.append("target_outside_workspace_bounds")
    except GeometryError as exc:
        violations.append(f"reference_invalid:{exc}")

    return BoundTarget(
        plan_pose_id=planned.plan_pose_id,
        component=planned.component,
        planned_session=planned.planned_session,
        offsets_mm={k: float(v) for k, v in offsets_mm.items()},
        rotation_deg=float(planned.rotation_deg),
        rotation_axis=binding.rotation_axis,
        target_pose6=target,
        violations=violations,
    )


def approach_away_vector_base(reference_pose6: Sequence[float], axis_map: ComponentAxisMap) -> np.ndarray:
    """Unit approach-away direction of the component expressed in the base frame."""
    Tr = pose6_to_matrix(reference_pose6)
    return Tr[:3, :3] @ axis_map.axis("approach_away")


def waypoints_lift_lateral_descend(
    current_pose6: Sequence[float],
    target_pose6: Sequence[float],
    approach_away_base: Sequence[float],
    clearance_m: float,
) -> list[tuple[str, list[float]]]:
    """Three-leg primitive sequence: lift, lateral+rotation at clearance, descend.

    1. ``lift``: move from the current pose along +approach_away by ``clearance_m``
       with the current orientation.
    2. ``lateral``: move to the target position raised by ``clearance_m`` while
       adopting the target orientation.
    3. ``descend``: move along -approach_away to the target.
    """
    if not (math.isfinite(clearance_m) and clearance_m > 0):
        raise GeometryError("clearance_m must be positive")
    a = _vec(approach_away_base, 3, "approach_away_base")
    a = a / np.linalg.norm(a)
    cur = _vec(current_pose6, 6, "current_pose6")
    tgt = _vec(target_pose6, 6, "target_pose6")
    lift = cur.copy()
    lift[:3] = cur[:3] + a * clearance_m
    lateral = tgt.copy()
    lateral[:3] = tgt[:3] + a * clearance_m
    return [
        ("lift", [float(v) for v in lift]),
        ("lateral", [float(v) for v in lateral]),
        ("descend", [float(v) for v in tgt]),
    ]


# ---------------------------------------------------------------------------
# Separately bound directions, endpoint envelope, custom-anchor return route
# ---------------------------------------------------------------------------

DIRECTION_FRAMES: tuple[str, ...] = ("base", "goal")
_UNBOUND_TOKENS = (None, "", "UNBOUND", "REQUIRED_PER_COMPONENT")


def resolve_direction(spec: Any, reference_pose6: Sequence[float] | None = None) -> tuple[np.ndarray | None, str | None]:
    """Unit base-frame vector for a ``{"frame": "base"|"goal", "token": "+x".."-z"}`` binding.

    Returns ``(None, reason)`` when unbound or invalid; nothing is defaulted. A
    ``goal`` direction is the token expressed in the tool frame at the reference
    G, so it needs the reference pose.
    """
    if not isinstance(spec, dict):
        return None, "unbound"
    frame, token = spec.get("frame"), spec.get("token")
    if frame in _UNBOUND_TOKENS or token in _UNBOUND_TOKENS:
        return None, "unbound"
    if frame not in DIRECTION_FRAMES:
        return None, f"frame {frame!r} not in {DIRECTION_FRAMES}"
    if token not in AXIS_TOKENS:
        return None, f"token {token!r} not in {sorted(AXIS_TOKENS)}"
    v = AXIS_TOKENS[token].copy()
    if frame == "goal":
        if reference_pose6 is None:
            return None, "goal-frame direction needs the reference pose"
        v = pose6_to_matrix(reference_pose6)[:3, :3] @ v
    return v / np.linalg.norm(v), None


def _positive(v: Any) -> float | None:
    if v in _UNBOUND_TOKENS or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        return None
    return float(v)


def assess_static_endpoint(target_pose6: Sequence[float], reference_pose6: Sequence[float], path_constraints: dict[str, Any]) -> dict[str, Any]:
    """Classify a static sampling endpoint against the bound low-zone envelope.

    The envelope is a motion-free corridor proxy, separate from the readiness
    region: below ``low_zone.height_mm`` (measured along its own bound
    ``height_axis``, not along ``approach_away``) every bound lateral offset must
    stay within its ``free_halfwidth_mm``. Statuses:

    * ``endpoint_envelope_unassessed`` - any binding missing (not a safety verdict);
    * ``low_lateral_endpoint_interference_risk`` - low and laterally outside;
    * ``within_bound_envelope`` - neither.

    Lifting first does not change this: the final descend leg ends AT the endpoint.
    """
    lz = (path_constraints or {}).get("low_zone") or {}
    missing: list[str] = []
    h_axis, why = resolve_direction(lz.get("height_axis"), reference_pose6)
    if h_axis is None:
        missing.append(f"low_zone.height_axis ({why})")
    height_mm = _positive(lz.get("height_mm"))
    if height_mm is None:
        missing.append("low_zone.height_mm")
    laterals = lz.get("lateral_limits")
    lat_axes: list[tuple[str, np.ndarray, float]] = []
    if not isinstance(laterals, list) or not laterals:
        missing.append("low_zone.lateral_limits")
    else:
        for i, lim in enumerate(laterals):
            ax, why = resolve_direction(lim, reference_pose6)
            hw = _positive((lim or {}).get("free_halfwidth_mm")) if isinstance(lim, dict) else None
            if ax is None:
                missing.append(f"low_zone.lateral_limits[{i}] direction ({why})")
            if hw is None:
                missing.append(f"low_zone.lateral_limits[{i}].free_halfwidth_mm")
            if ax is not None and hw is not None:
                if h_axis is not None and abs(float(ax @ h_axis)) > 1e-6:
                    missing.append(f"low_zone.lateral_limits[{i}] not perpendicular to height_axis")
                lat_axes.append((f"{lim.get('frame')}:{lim.get('token')}", ax, hw))
    if missing:
        return {"status": "endpoint_envelope_unassessed", "missing": missing}
    d = (pose6_to_matrix(target_pose6)[:3, 3] - pose6_to_matrix(reference_pose6)[:3, 3]) * 1000.0
    height = float(d @ h_axis)
    lateral = {name: float(d @ ax) for name, ax, _ in lat_axes}
    outside = [name for name, _ax, hw in lat_axes if abs(lateral[name]) > hw]
    low = height < height_mm
    status = "low_lateral_endpoint_interference_risk" if (low and outside) else "within_bound_envelope"
    return {"status": status, "height_mm": height, "low_zone_height_mm": height_mm, "lateral_mm": lateral, "lateral_outside_free_halfwidth": outside, "below_low_zone": low}


def anchor_return_waypoints(
    terminal_pose6: Sequence[float],
    anchor_pose6: Sequence[float],
    escape_terminal_base: Sequence[float],
    escape_anchor_base: Sequence[float],
    clearance_m: float,
    safe_transit_z_m: float,
) -> list[tuple[str, list[float]]]:
    """Operator-bound return route to a custom anchor (NOT a collision certificate).

    escape (terminal + c * e_terminal, terminal orientation) -> rise to the bound
    safe transit height (base z) -> transit to the anchor pre-entry xy at that
    height with the anchor orientation -> lower to the pre-entry point
    (anchor + c * e_anchor) -> enter to the anchor. The rise/transit legs are
    omitted only when already at/above the transit height.
    """
    if not (math.isfinite(clearance_m) and clearance_m > 0):
        raise GeometryError("clearance_m must be positive")
    if not math.isfinite(safe_transit_z_m):
        raise GeometryError("safe_transit_z_m must be finite")
    et = _vec(escape_terminal_base, 3, "escape_terminal")
    ea = _vec(escape_anchor_base, 3, "escape_anchor")
    et, ea = et / np.linalg.norm(et), ea / np.linalg.norm(ea)
    term = _vec(terminal_pose6, 6, "terminal_pose6")
    anc = _vec(anchor_pose6, 6, "anchor_pose6")
    escape = term.copy()
    escape[:3] = term[:3] + et * clearance_m
    pre_entry = anc.copy()
    pre_entry[:3] = anc[:3] + ea * clearance_m
    legs: list[tuple[str, list[float]]] = [("escape", [float(v) for v in escape])]
    if escape[2] < safe_transit_z_m:
        rise = escape.copy()
        rise[2] = safe_transit_z_m
        legs.append(("rise_to_transit", [float(v) for v in rise]))
    transit = pre_entry.copy()
    transit[2] = max(safe_transit_z_m, pre_entry[2])
    legs.append(("transit", [float(v) for v in transit]))
    if transit[2] != pre_entry[2]:
        legs.append(("lower_to_pre_entry", [float(v) for v in pre_entry]))
    legs.append(("enter_anchor", [float(v) for v in anc]))
    return legs


# Explicit legacy names (the goal-frame v1 contract; the functions are unchanged).
pose_error_goal_frame_v1 = pose_error
bind_static_target_goal_frame_v1 = bind_static_target


# ---------------------------------------------------------------------------
# v2: ROBOT-BASE frame sampling and scoring
# ---------------------------------------------------------------------------

BASE_FRAME = "robot_base"
BASE_AXES: tuple[str, str, str] = ("x", "y", "z")
BASE_SCORER_SCHEMA = "base_frame_error.v2"
BASE_SHAPES: tuple[str, ...] = ("box", "ellipsoid")
CSV_COLUMNS: tuple[str, str, str] = ("offset_axis_1_scaled", "offset_axis_2_scaled", "offset_approach_away_scaled")
# Violation prefixes that mean "binding missing" rather than "geometry wrong".
UNBOUND_VIOLATION_PREFIXES: tuple[str, ...] = ("unbound_scale:", "rotation_policy_unbound", "rotation_policy_unsupported")


def _opt_positive(value: Any, name: str) -> float | None:
    """UNBOUND/None -> None; a malformed bound value is an error, not 'unbound'."""
    if value in _UNBOUND_TOKENS:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise GeometryError(f"{name} must be UNBOUND or a positive finite number, got {value!r}")
    return float(value)


def _base_axis_token(token: Any, name: str) -> tuple[str, int]:
    """'x' / '+x' / '-x' -> (letter, sign)."""
    if not isinstance(token, str) or not token:
        raise GeometryError(f"{name}: base axis token {token!r} not in x/y/z with optional sign")
    body = token[1:] if token[0] in "+-" else token
    if body not in BASE_AXES:
        raise GeometryError(f"{name}: base axis token {token!r} not in x/y/z with optional sign")
    return body, (-1 if token[0] == "-" else 1)


@dataclass(frozen=True)
class BaseSampling:
    """Per-component v2 sampling contract in the ROBOT BASE frame.

    ``csv_axes`` maps the dimensionless plan columns to base axes; the plan's
    ``approach_away`` column is base +Z (the rise direction). ``scale_mm``
    is millimetres per scaled unit for each base axis (``None`` = UNBOUND);
    ``allowed_mm`` is an optional per-axis corridor on the requested offset
    (``None`` = UNBOUND, not checked). ``rotation_policy`` is the separately
    owned rotation-perturbation contract; only ``UNBOUND`` exists today.
    """

    component: str
    csv_axes: dict[str, tuple[str, int]]
    scale_mm: dict[str, float | None]
    allowed_mm: dict[str, tuple[float, float] | None]
    rotation_policy: str = "UNBOUND"
    min_z_offset_mm: float = 0.0

    @classmethod
    def from_dict(cls, component: str, d: Any) -> "BaseSampling":
        if component not in COMPONENTS:
            raise GeometryError(f"unknown component {component!r}")
        if not isinstance(d, dict):
            raise GeometryError(f"base_sampling missing for {component}")
        if d.get("frame") != BASE_FRAME:
            raise GeometryError(f"base_sampling.frame must be {BASE_FRAME!r}, got {d.get('frame')!r}")
        cmap = d.get("csv_axis_map") or {}
        csv_axes: dict[str, tuple[str, int]] = {}
        for col in CSV_COLUMNS:
            if col not in cmap or cmap[col] in _UNBOUND_TOKENS:
                raise GeometryError(f"base_sampling.csv_axis_map.{col} unbound")
            csv_axes[col] = _base_axis_token(cmap[col], f"base_sampling.csv_axis_map.{col}")
        if csv_axes["offset_approach_away_scaled"] != ("z", 1):
            raise GeometryError("base_sampling.csv_axis_map.offset_approach_away_scaled must be +z (the rise direction)")
        if len({v[0] for v in csv_axes.values()}) != 3:
            raise GeometryError("base_sampling.csv_axis_map must use three distinct base axes")
        scale = d.get("scale_mm") or {}
        allowed_raw = d.get("allowed_mm") or {}
        allowed: dict[str, tuple[float, float] | None] = {}
        for ax in BASE_AXES:
            a = allowed_raw.get(ax)
            if a in _UNBOUND_TOKENS:
                allowed[ax] = None
                continue
            if not (isinstance(a, (list, tuple)) and len(a) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in a) and a[0] <= a[1]):
                raise GeometryError(f"base_sampling.allowed_mm.{ax} must be UNBOUND or [min, max]")
            allowed[ax] = (float(a[0]), float(a[1]))
        policy = (d.get("rotation") or {}).get("policy", "UNBOUND")
        return cls(
            component=component,
            csv_axes=csv_axes,
            scale_mm={ax: _opt_positive(scale.get(ax), f"base_sampling.scale_mm.{ax}") for ax in BASE_AXES},
            allowed_mm=allowed,
            rotation_policy="UNBOUND" if policy in _UNBOUND_TOKENS else str(policy),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": BASE_FRAME,
            "component": self.component,
            "csv_axes": {k: ("-" if v[1] < 0 else "+") + v[0] for k, v in self.csv_axes.items()},
            "scale_mm": dict(self.scale_mm),
            "allowed_mm": {k: (None if v is None else list(v)) for k, v in self.allowed_mm.items()},
            "rotation_policy": self.rotation_policy,
            "min_z_offset_mm": self.min_z_offset_mm,
        }


@dataclass
class BoundBaseTarget:
    """One plan row bound to a BASE-frame target. Offsets are base X/Y/Z millimetres."""

    plan_pose_id: str
    component: str
    planned_session: str  # historical CSV label only; not a split
    offsets_base_mm: dict[str, float | None]
    rotation_deg: float
    target_pose6: list[float] | None
    violations: list[str] = field(default_factory=list)
    frame: str = BASE_FRAME

    @property
    def ok(self) -> bool:
        return not self.violations and self.target_pose6 is not None

    @property
    def only_unbound(self) -> bool:
        """True when every violation is a missing binding (nothing is wrong, something is unknown)."""
        return bool(self.violations) and all(v.startswith(UNBOUND_VIOLATION_PREFIXES) for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_pose_id": self.plan_pose_id,
            "component": self.component,
            "historical_planned_session": self.planned_session,
            "frame": self.frame,
            "offsets_base_mm": self.offsets_base_mm,
            "rotation_deg": self.rotation_deg,
            "target_pose6": self.target_pose6,
            "violations": list(self.violations),
            "ok": self.ok,
        }


def bind_base_target(
    planned: PlannedOffset,
    sampling: BaseSampling,
    reference_pose6: Sequence[float],
    workspace: WorkspaceBounds | None = None,
) -> BoundBaseTarget:
    """Bind one plan row to a target whose offsets are BASE-frame translations at G.

    ``target position = p_G + offset`` with the offset in base X/Y/Z; the offset
    is NOT rotated by ``R_G`` (that is the v1 goal-frame behaviour in
    :func:`bind_static_target`). The target keeps G's orientation exactly. Rules,
    none of which clamp silently:

    * an unbound scale on an axis that carries a nonzero offset is a violation;
    * base z must be >= ``min_z_offset_mm`` (never below G);
    * ``allowed_mm`` is checked only where bound;
    * a nonzero planned rotation is refused: the rotation-perturbation
      convention is UNBOUND, so no rotation is improvised.
    """
    violations: list[str] = []
    if planned.component != sampling.component:
        violations.append(f"component_mismatch:{planned.component}!={sampling.component}")
    scaled = {
        "offset_axis_1_scaled": planned.axis_1_scaled,
        "offset_axis_2_scaled": planned.axis_2_scaled,
        "offset_approach_away_scaled": planned.approach_away_scaled,
    }
    offsets: dict[str, float | None] = {ax: 0.0 for ax in BASE_AXES}
    for col, value in scaled.items():
        letter, sign = sampling.csv_axes[col]
        if value == 0:
            continue
        scale = sampling.scale_mm.get(letter)
        if scale is None:
            offsets[letter] = None
            violations.append(f"unbound_scale:{letter} (plan {col}={value:g} needs a base-{letter.upper()} scale)")
        else:
            offsets[letter] = float(sign * value * scale)
    z = offsets["z"]
    if z is not None and z < sampling.min_z_offset_mm:
        violations.append(f"approach_toward_contact:z={z:.2f}mm < {sampling.min_z_offset_mm}mm")
    for ax in BASE_AXES:
        a, v = sampling.allowed_mm.get(ax), offsets[ax]
        if a is not None and v is not None and not (a[0] <= v <= a[1]):
            violations.append(f"offset_out_of_range:{ax}={v:.2f}mm not in [{a[0]},{a[1]}]")
    if abs(planned.rotation_deg) > 1e-9:
        if sampling.rotation_policy == "UNBOUND":
            violations.append(f"rotation_policy_unbound:planned_rotation={planned.rotation_deg:g}deg refused (rotation-perturbation convention not supplied)")
        else:
            violations.append(f"rotation_policy_unsupported:{sampling.rotation_policy}")
    target: list[float] | None = None
    try:
        ref = _vec(reference_pose6, 6, "reference_pose6")
        if all(v is not None for v in offsets.values()):
            p = ref[:3] + np.array([offsets[a] for a in BASE_AXES], dtype=np.float64) / 1000.0
            target = [float(v) for v in np.concatenate([p, ref[3:6]])]
            if workspace is not None and not workspace.contains(p):
                violations.append("target_outside_workspace_bounds")
    except GeometryError as exc:
        violations.append(f"reference_invalid:{exc}")
    return BoundBaseTarget(
        plan_pose_id=planned.plan_pose_id,
        component=planned.component,
        planned_session=planned.planned_session,
        offsets_base_mm=offsets,
        rotation_deg=float(planned.rotation_deg),
        target_pose6=target,
        violations=violations,
    )


@dataclass(frozen=True)
class BaseRegionSpec:
    """v2 readiness scoring on BASE-axis translation error.

    ``tau_mm`` per base axis and ``tau_rot_rad`` are each bound or ``None``
    (UNBOUND). An unbound axis is masked: it contributes no per-axis normalised
    error, and the overall readiness is ``None`` while any translation axis is
    unbound. ``floor_margin_m`` is the independent base-z floor (kept separate
    from the axis tolerances). ``shape`` combines the bound axes: ``box`` = max,
    ``ellipsoid`` = root-sum-square.
    """

    shape: str = "box"
    tau_mm: dict[str, float | None] = field(default_factory=lambda: {ax: None for ax in BASE_AXES})
    tau_rot_rad: float | None = None
    floor_margin_m: float | None = None
    translation_bin_edges: tuple[float, ...] = DEFAULT_TRANSLATION_BIN_EDGES
    rotation_bin_edges: tuple[float, ...] = DEFAULT_ROTATION_BIN_EDGES
    values_status: str = "operator_given_values_only"

    def __post_init__(self) -> None:
        if self.shape not in BASE_SHAPES:
            raise GeometryError(f"base region shape {self.shape!r} not in {BASE_SHAPES}")
        if set(self.tau_mm) != set(BASE_AXES):
            raise GeometryError("base region tau_mm needs exactly x, y, z")

    @classmethod
    def from_dict(cls, d: Any) -> "BaseRegionSpec":
        if not isinstance(d, dict):
            raise GeometryError("base_region missing")
        if d.get("frame") != BASE_FRAME:
            raise GeometryError(f"base_region.frame must be {BASE_FRAME!r}, got {d.get('frame')!r}")
        tau = d.get("tau_mm") or {}
        return cls(
            shape=str(d.get("shape", "box")),
            tau_mm={ax: _opt_positive(tau.get(ax), f"base_region.tau_mm.{ax}") for ax in BASE_AXES},
            tau_rot_rad=_opt_positive(d.get("tau_rot_rad"), "base_region.tau_rot_rad"),
            floor_margin_m=_opt_positive(d.get("floor_margin_m"), "base_region.floor_margin_m"),
            translation_bin_edges=tuple(d.get("translation_bin_edges", DEFAULT_TRANSLATION_BIN_EDGES)),
            rotation_bin_edges=tuple(d.get("rotation_bin_edges", DEFAULT_ROTATION_BIN_EDGES)),
            values_status=str(d.get("values_status", "operator_given_values_only")),
        )

    @property
    def unbound_axes(self) -> list[str]:
        return [ax for ax in BASE_AXES if self.tau_mm[ax] is None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": BASE_FRAME,
            "shape": self.shape,
            "tau_mm": dict(self.tau_mm),
            "tau_rot_rad": self.tau_rot_rad,
            "floor_margin_m": self.floor_margin_m,
            "translation_bin_edges": list(self.translation_bin_edges),
            "rotation_bin_edges": list(self.rotation_bin_edges),
            "values_status": self.values_status,
            "unbound_axes": self.unbound_axes,
        }


def base_frame_error(measured_pose6: Sequence[float], reference_pose6: Sequence[float], region: BaseRegionSpec) -> dict[str, Any]:
    """Base-frame measured error of a TCP pose against reference G.

    * ``error_base_m`` is ``p_meas - p_ref`` in the robot base frame; it never
      depends on the orientation of G or of the tool. ``axes[x|y|z]`` carries the
      per-axis error in mm and, ONLY where that axis' tolerance is bound, the
      normalised error ``|e|/tau``.
    * ``readiness`` (``d_shape``, ``position_eligibility``, bins, ``inside_region``)
      is ``None`` whenever a needed quantity is unbound: any translation tau for
      the position terms, the floor margin for eligibility, the rotation
      tolerance for the rotation terms. Nothing is defaulted.
    * ``floor_ok`` is the independent base-z test ``z_meas >= z_ref - floor``
      (``None`` while the floor margin is unbound) and is kept apart from the
      axis tolerances.
    * ``legacy_goal_frame`` carries the same vector in the goal frame, clearly
      named; ``correction_tool_m`` is the displacement in the *current* tool
      frame (reference information, never a motion command).
    """
    Tm, Tr = pose6_to_matrix(measured_pose6), pose6_to_matrix(reference_pose6)
    e = Tm[:3, 3] - Tr[:3, 3]
    rot_err = rotation_geodesic_rad(Tm[:3, :3], Tr[:3, :3])
    axes: dict[str, dict[str, Any]] = {}
    for i, ax in enumerate(BASE_AXES):
        tau = region.tau_mm[ax]
        e_mm = float(e[i] * 1000.0)
        axes[ax] = {"error_mm": e_mm, "tau_mm": tau, "normalized": None if tau is None else abs(e_mm) / tau}
    unbound = region.unbound_axes
    masked: list[str] = []
    d_shape: float | None = None
    if unbound:
        masked.append(f"d_shape:unbound_translation_axes={unbound}")
    else:
        norms = np.array([axes[ax]["normalized"] for ax in BASE_AXES])
        d_shape = float(np.max(norms)) if region.shape == "box" else float(np.sqrt(np.sum(norms ** 2)))
    e_z = float(e[2])
    floor = region.floor_margin_m
    floor_ok = None if floor is None else bool(e_z >= -floor)
    if floor is None:
        masked.append("floor:floor_margin_m_unbound")
    position = None
    if d_shape is not None and floor is not None:
        position = float(label_rules.position_eligibility(d_shape, e_z, floor))
    t_bin = None if position is None else int(label_rules.bin_index(position, region.translation_bin_edges))
    rot_norm = None if region.tau_rot_rad is None else float(rot_err / region.tau_rot_rad)
    r_bin = None if rot_norm is None else int(label_rules.bin_index(rot_norm, region.rotation_bin_edges))
    if rot_norm is None:
        masked.append("rotation:tau_rot_rad_unbound")
    inside = None
    if position is not None and region.tau_rot_rad is not None:
        inside = bool(label_rules.inside(d_shape, rot_err, region.tau_rot_rad, e_z, floor))
    correction_tool = Tm[:3, :3].T @ (Tr[:3, 3] - Tm[:3, 3])
    e_goal = Tr[:3, :3].T @ e
    return {
        "frame": BASE_FRAME,
        "scorer": BASE_SCORER_SCHEMA,
        "scorer_schema": label_rules.SCHEMA_ID,
        "label_source": "measured_pose_vs_reference",
        "translation_error_m": float(np.linalg.norm(e)),
        "rotation_error_rad": float(rot_err),
        "error_base_m": [float(v) for v in e],
        "axes": axes,
        "unbound_axes": unbound,
        "floor_ok": floor_ok,
        "floor_margin_m": floor,
        "readiness": {
            "d_shape": d_shape,
            "position_eligibility": position,
            "translation_bin": t_bin,
            "rotation_normalized": rot_norm,
            "rotation_bin": r_bin,
            "inside_region": inside,
        },
        "masked": masked,
        "correction_tool_m": [float(v) for v in correction_tool],
        "legacy_goal_frame": {"error_goal_m": [float(v) for v in e_goal], "note": "same base vector expressed in the goal (tool-at-G) frame; informational only, not used for base-frame scoring"},
        "region": region.to_dict(),
    }


# ---------------------------------------------------------------------------
# Settling
# ---------------------------------------------------------------------------


def joint_step_norms(joint_samples: Iterable[Sequence[float]]) -> list[float]:
    """||q_k - q_{k-1}|| for consecutive joint samples."""
    prev: np.ndarray | None = None
    out: list[float] = []
    for s in joint_samples:
        q = np.asarray(s, dtype=np.float64).reshape(-1)[:6]
        if prev is not None:
            out.append(float(np.linalg.norm(q - prev)))
        prev = q
    return out


def is_settled(joint_samples: Sequence[Sequence[float]], dq_threshold_rad: float, window_samples: int) -> bool:
    """True when the last ``window_samples`` consecutive steps are all below threshold."""
    if window_samples < 1:
        raise GeometryError("window_samples must be >= 1")
    norms = joint_step_norms(joint_samples)
    if len(norms) < window_samples:
        return False
    return all(n < dq_threshold_rad for n in norms[-window_samples:])
