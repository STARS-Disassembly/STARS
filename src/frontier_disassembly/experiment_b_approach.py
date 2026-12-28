"""Experiment B approach mode: pure parameter model (no hardware, no I/O)."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from . import experiment_b as B
from .cell import is_unbound
from .geometry import WorkspaceBounds, matrix_to_pose6, pose6_to_matrix, rotation_about_axis

KEYFRAME_FORMATS = ("png", "jpeg95")


@dataclass(frozen=True)
class ApproachParams:
    start_box_xy_mm: float
    start_z_mm: tuple[float, float]
    outer_box_xy_mm: float
    outer_fraction: float
    yaw_deg: float
    tilt_deg: float
    rotation_min_lateral_mm: float
    clearance_mm: float
    preinsert_mm: float | None
    gripper_raw: int
    gripper_tolerance_counts: int
    hold_goal_s: float
    hold_start_s: float
    hold_preinsert_s: float
    keyframes_per_hold: int
    keyframe_every_s: float
    keyframe_format: str
    wrist_native_10hz: bool
    excursions_per_cell: int
    shell_excursions_per_cell: int | None  # read only for --shell runs
    approach_prompt: str
    above_mm: tuple[float, float] | None = None  # read only for --above runs: the start's height above the region's top
    above_excursions_per_cell: int | None = None  # read only for --above runs


def approach_params(cfg: dict[str, Any], component: str, *, shell: bool = False, above: bool = False, auto: bool = False) -> tuple[ApproachParams | None, list[str]]:
    """The approach parameters for one component, or the JSON path of every unbound/invalid field (the shell budget only with ``shell``;
    ``approach.above_mm`` and its budget only with ``above``, which also needs the component to have no pre-insert height).
    ``auto`` (the automatic version): the hemisphere radius and its height ceiling are ``approach.auto_remove.start_radius_mm``
    and the approach budget is ``approach.auto_remove.excursions_per_cell``."""
    problems: list[str] = []
    ap = cfg.get("approach") or {}
    rec = cfg.get("recording") or {}
    kf = cfg.get("keyframes") or {}
    comp = (cfg.get("components") or {}).get(component) or {}
    rot = ap.get("start_rotation_deg") or {}
    start_box = ap.get("start_box_mm") or {}
    cpath = f"components.{component}"

    def get(node: dict, key: str, path: str, ok: bool = True, rule: str = "") -> Any:
        v = node.get(key)
        if v is None or is_unbound(v):
            problems.append(f"{path} UNBOUND")
        elif not ok:
            problems.append(f"{path} {rule}")
        else:
            return v
        return None

    clearance = get(comp, "approach_clearance_mm", f"{cpath}.approach_clearance_mm")
    pre = comp.get("preinsert_height_mm")  # null = none
    if pre is not None and is_unbound(pre):
        problems.append(f"{cpath}.preinsert_height_mm UNBOUND")
    elif pre is not None and clearance is not None and pre > clearance:
        problems.append(f"{cpath}.preinsert_height_mm={pre} must be <= approach_clearance_mm={clearance}")
    gripper = comp.get("gripper_raw")
    gripper = get(comp, "gripper_raw", f"{cpath}.gripper_raw", ok=not is_unbound(gripper) and 0 <= gripper <= 255, rule="must be 0..255")
    prompt = get(comp, "approach_prompt", f"{cpath}.approach_prompt")
    yaw = comp.get("yaw_deg", rot.get("yaw_default"))
    yaw = get({"v": yaw}, "v", f"{cpath}.yaw_deg")
    tilt = get(rot, "tilt", "approach.start_rotation_deg.tilt")

    start_xy = get(start_box, "xy", "approach.start_box_mm.xy")
    z = start_box.get("z")
    if is_unbound(z):
        problems.append("approach.start_box_mm.z UNBOUND")
    else:
        z_hi = get({"v": z[1]}, "v", "approach.start_box_mm.z[1]")
    outer_xy = get(ap.get("outer_box_mm") or {}, "xy", "approach.outer_box_mm.xy")
    if outer_xy is not None and start_xy is not None and outer_xy < start_xy:
        problems.append(f"approach.outer_box_mm.xy={outer_xy} must be >= approach.start_box_mm.xy={start_xy}")
    frac = ap.get("outer_fraction")
    frac = get(ap, "outer_fraction", "approach.outer_fraction", ok=frac is not None and not is_unbound(frac) and 0 <= frac <= 1, rule="must be 0..1")
    min_lat = get(ap, "rotation_min_lateral_mm", "approach.rotation_min_lateral_mm")
    tol = get(ap, "gripper_tolerance_counts", "approach.gripper_tolerance_counts")
    excursions = get(ap.get("budget") or {}, "excursions_per_cell", "approach.budget.excursions_per_cell")
    shell_excursions = get(ap.get("budget") or {}, "shell_excursions_per_cell", "approach.budget.shell_excursions_per_cell") if shell else None
    above_mm = above_excursions = None
    if above:
        above_excursions = get(ap.get("budget") or {}, "above_excursions_per_cell", "approach.budget.above_excursions_per_cell")
        pair = B._pair(ap.get("above_mm"))  # noqa: SLF001 - the config's [min, max] reader
        above_mm = get({"v": pair}, "v", "approach.above_mm", ok=pair is not None and 0 < pair[0] <= pair[1], rule="must be [min_mm, max_mm] above the region's top, 0 < min <= max")
        if pre is not None:
            problems.append(f"{cpath}.preinsert_height_mm must be null for --above (the approach is one vertical descent)")
    if auto:
        auto_cfg = ap.get("auto_remove") or {}
        radius = get(auto_cfg, "start_radius_mm", "approach.auto_remove.start_radius_mm")
        auto_excursions = get(auto_cfg, "excursions_per_cell", "approach.auto_remove.excursions_per_cell")

    hold_goal = get(rec, "hold_goal_s", "recording.hold_goal_s")
    hold_start = get(rec, "hold_start_s", "recording.hold_start_s")
    hold_pre = get(rec, "hold_preinsert_s", "recording.hold_preinsert_s")
    wrist10 = get(rec, "wrist_native_10hz", "recording.wrist_native_10hz", ok=rec.get("wrist_native_10hz") is not True, rule="true is unsupported (natives are stored only as keyframes)")
    per_hold = kf.get("per_hold")
    per_hold = get(kf, "per_hold", "keyframes.per_hold", ok=per_hold is not None and not is_unbound(per_hold) and per_hold >= 1, rule="must be >= 1")
    every = kf.get("approach_every_s")
    every = get(kf, "approach_every_s", "keyframes.approach_every_s", ok=every is not None and not is_unbound(every) and every > 0, rule="must be > 0")
    fmt = kf.get("format")
    fmt = get(kf, "format", "keyframes.format", ok=fmt in KEYFRAME_FORMATS, rule=f"must be one of {list(KEYFRAME_FORMATS)}")

    if problems:
        return None, problems
    z_lo = clearance if is_unbound(z[0]) else z[0]  # start_box_mm.z[0] UNBOUND = the component clearance
    if auto:
        start_xy, z_lo, z_hi, excursions = radius, clearance, radius, auto_excursions
    return ApproachParams(
        start_box_xy_mm=start_xy, start_z_mm=(z_lo, z_hi), outer_box_xy_mm=outer_xy, outer_fraction=frac,
        yaw_deg=yaw, tilt_deg=tilt, rotation_min_lateral_mm=min_lat, clearance_mm=clearance, preinsert_mm=pre,
        gripper_raw=gripper, gripper_tolerance_counts=tol, hold_goal_s=hold_goal, hold_start_s=hold_start,
        hold_preinsert_s=hold_pre, keyframes_per_hold=per_hold, keyframe_every_s=every, keyframe_format=fmt,
        wrist_native_10hz=wrist10, excursions_per_cell=excursions, shell_excursions_per_cell=shell_excursions, approach_prompt=prompt,
        above_mm=above_mm, above_excursions_per_cell=above_excursions,
    ), []


def goal_z_ref_offset_mm(geom: dict[str, Any]) -> float:
    """Top of the goal z range relative to G (mm)."""
    z = geom["intervals_mm"]["z"] if geom["kind"] == "box" else geom["z_mm"]
    return float(z[1])


def g_yaw_rad(G_pose6: Sequence[float]) -> float:
    """Yaw of G's tool X axis projected on the base XY plane."""
    R = pose6_to_matrix(G_pose6)[:3, :3]
    return math.atan2(R[1, 0], R[0, 0])


def offset_pose(G_pose6: Sequence[float], offset_mm: dict[str, float], *, axis_frame: str = "tool") -> list[float]:
    """G plus the offset (mm): x/y rotated by G's yaw about base Z ("tool") or unrotated ("base"); z along base Z; G's orientation."""
    g = [float(v) for v in G_pose6]
    x, y = offset_mm["x"] / 1000.0, offset_mm["y"] / 1000.0
    if axis_frame == "tool":
        yaw = g_yaw_rad(g)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = c * x - s * y, s * x + c * y
    return [g[0] + x, g[1] + y, g[2] + offset_mm["z"] / 1000.0, *g[3:]]


def perturb_orientation(ref_pose6: Sequence[float], yaw_deg: float, tilt_deg: float, tilt_axis_deg: float) -> list[float]:
    """Rotate about tool Z by ``yaw_deg``, then about the tool-XY axis at ``tilt_axis_deg`` from tool X by ``tilt_deg``."""
    T = pose6_to_matrix(ref_pose6)
    a = math.radians(tilt_axis_deg)
    T[:3, :3] = T[:3, :3] @ rotation_about_axis([0, 0, 1], math.radians(yaw_deg)) @ rotation_about_axis([math.cos(a), math.sin(a), 0], math.radians(tilt_deg))
    return [float(v) for v in ref_pose6[:3]] + [float(v) for v in matrix_to_pose6(T)[3:]]


@dataclass(frozen=True)
class ExcursionPlan:
    index: int
    goal_offset_mm: dict[str, float]  # tool frame
    goal_pose: list[float]
    start_offset_mm: dict[str, float]  # tool-frame x/y from the goal (a shell start: from G); z above z_ref
    start_in_outer: bool
    rotation: dict[str, float] | None  # yaw_deg, tilt_deg, tilt_axis_deg
    approach_height_mm: float  # above z_ref (a start above the goal: the height at which the setup travels)
    start_pose: list[float]
    start_in_shell: bool = False
    start_above: bool = False  # straight above its own goal, outside the region only in height; the approach is one vertical descent


def start_offset_from_G_mm(start: dict[str, float], goal: dict[str, float], in_shell: bool, zoff_mm: float) -> dict[str, float]:
    """The start's tool-frame offset from G: goal + start offset; a shell start is already relative to the region."""
    base = {"x": 0.0, "y": 0.0} if in_shell else goal
    return {"x": base["x"] + start["x"], "y": base["y"] + start["y"], "z": start["z"] + zoff_mm}


def sample_excursions(
    G_pose6: Sequence[float], geom: dict[str, Any], params: ApproachParams, n: int, seed: int, *, shell: tuple[float, tuple[float, float]] | None = None,
    above: tuple[float, float] | None = None,
) -> list[ExcursionPlan]:
    """``n`` excursions (goal inside the success region, start in the start/outer box, or with ``shell=(shell_mm, (z_lo, z_hi))``
    in the shell ring below the clearance, or with ``above=(lo, hi)`` straight above the goal, ``lo`` to ``hi`` mm above the region's
    top), deterministic for a seed."""
    rng = random.Random(seed)
    z_ref = goal_z_ref_offset_mm(geom)
    plans = []
    for i in range(n):
        if above:  # where the three-decision stops miss (right over the part, too high); the fingers are already in the descent column
            start, outer = {"x": 0.0, "y": 0.0, "z": rng.uniform(*above)}, False
            height = max(params.clearance_mm, start["z"])
        elif shell:
            start = sample_shell_offsets_mm(geom, shell[0], shell[1], 1, rng.randrange(2**31))[0]
            outer, height = False, params.clearance_mm  # setup and approach pass at the clearance height (6.8)
        else:
            outer = rng.random() < params.outer_fraction
            if outer:  # ring starts (outer_fraction, 0 in the shipped config) keep the box semantics outside the core radius
                box = params.outer_box_xy_mm
                x, y = rng.uniform(-box, box), rng.uniform(-box, box)
                while max(abs(x), abs(y)) <= params.start_box_xy_mm < box:
                    x, y = rng.uniform(-box, box), rng.uniform(-box, box)
                z = rng.uniform(*params.start_z_mm)
            else:  # paths live inside the hemisphere of radius start_box_mm.xy above the goal, uniformly
                r = params.start_box_xy_mm
                while True:
                    x, y, z = rng.uniform(-r, r), rng.uniform(-r, r), rng.uniform(params.start_z_mm[0], min(params.start_z_mm[1], r))
                    if x * x + y * y + z * z <= r * r:
                        break
            start = {"x": x, "y": y, "z": z}
            height = params.clearance_mm  # the approach travels at the clearance height, never higher (the start may be high)
        goal = B.sample_offsets_mm(geom, 1, rng.randrange(2**31))[0]
        from_G = start_offset_from_G_mm(start, goal, shell is not None, z_ref)
        rotation = None  # the rotation gate is the start's lateral distance from its goal (tool frame), for every start
        if not above and (params.yaw_deg or params.tilt_deg) and math.hypot(from_G["x"] - goal["x"], from_G["y"] - goal["y"]) >= params.rotation_min_lateral_mm:
            rotation = {"yaw_deg": rng.uniform(-params.yaw_deg, params.yaw_deg), "tilt_deg": rng.uniform(-params.tilt_deg, params.tilt_deg), "tilt_axis_deg": rng.uniform(0.0, 360.0)}
        start_pose = offset_pose(G_pose6, from_G, axis_frame=geom["axis_frame"])
        if rotation:
            start_pose = perturb_orientation(start_pose, **rotation)
        plans.append(ExcursionPlan(i, goal, offset_pose(G_pose6, goal, axis_frame=geom["axis_frame"]), start, outer, rotation, height, start_pose, shell is not None, above is not None))
    return plans


def sample_shell_offsets_mm(geom: dict[str, Any], shell_mm: float, z_mm: tuple[float, float], n: int, seed: int) -> list[dict[str, float]]:
    """``n`` offsets uniform in the region's XY enlarged by ``shell_mm`` on every side but outside the region; z uniform in ``z_mm``."""
    b = B.geometry_bounds_mm(geom)
    rng = random.Random(seed)
    out: list[dict[str, float]] = []
    while len(out) < n:
        x, y = rng.uniform(b["x"][0] - shell_mm, b["x"][1] + shell_mm), rng.uniform(b["y"][0] - shell_mm, b["y"][1] + shell_mm)
        if not (b["x"][0] <= x <= b["x"][1] and b["y"][0] <= y <= b["y"][1]):
            out.append({"x": x, "y": y, "z": rng.uniform(*z_mm)})
    return out


def run_seed(config_id: str, component: str, run_id: str) -> int:
    """Seed for one run; includes the run id so repeated runs never re-sample identical excursions."""
    return int(hashlib.sha256(f"{config_id}:{component}:{run_id}".encode()).hexdigest()[:8], 16)


PHASE_HOLD_GOAL = "b_hold_at_goal"
PHASE_SETUP = "b_setup_excursion"
PHASE_HOLD_START = "b_hold_at_start"
PHASE_APPROACH = "b_scripted_approach"
PHASE_HOLD_PREINSERT = "b_hold_at_preinsert"
SOURCE_SETUP = "scripted_b_setup"
SOURCE_APPROACH = "scripted_b_approach"
SOURCE_HOLD = "scripted_b_hold"

DESCENT_LEGS = ("approach_descend", "descend_to_preinsert", "insert")
LATERAL_LEGS = ("setup_lateral", "approach_lateral")


@dataclass(frozen=True)
class Step:
    kind: str  # "hold" | "move"
    phase: str
    control_source: str
    role: str | None  # pre, start, preinsert, post (holds only)
    seconds: float | None  # hold duration; None for moves
    legs: tuple[tuple[str, tuple[float, ...]], ...]


def _hold(phase: str, role: str, seconds: float) -> Step:
    return Step("hold", phase, SOURCE_HOLD, role, seconds, ())


def _move(phase: str, source: str, legs: list) -> Step:
    return Step("move", phase, source, None, None, tuple((n, tuple(float(v) for v in wp)) for n, wp in legs))


def z_ref(G_pose6: Sequence[float], geom: dict[str, Any]) -> float:
    """Height of the highest goal the run can sample (m); transit heights are measured from it."""
    return G_pose6[2] + goal_z_ref_offset_mm(geom) / 1000.0


def _approach_steps(first_legs: list, goal: Sequence[float], h: float, params: ApproachParams) -> list[Step]:
    """Approach move (first legs, lateral at ``h`` to above the goal, descent), optional pre-insert hold and insert, post hold."""
    legs = [*first_legs, ("approach_lateral", [goal[0], goal[1], h, *goal[3:]])]
    post = _hold(PHASE_HOLD_GOAL, "post", params.hold_goal_s)
    if params.preinsert_mm is None:
        return [_move(PHASE_APPROACH, SOURCE_APPROACH, legs + [("approach_descend", goal)]), post]
    pre = [goal[0], goal[1], goal[2] + params.preinsert_mm / 1000.0, *goal[3:]]
    return [
        _move(PHASE_APPROACH, SOURCE_APPROACH, legs + [("descend_to_preinsert", pre)]),
        _hold(PHASE_HOLD_PREINSERT, "preinsert", params.hold_preinsert_s),
        _move(PHASE_APPROACH, SOURCE_APPROACH, [("insert", goal)]),
        post,
    ]


def excursion_script(g_a_pose6: Sequence[float], plan: ExcursionPlan, G_pose6: Sequence[float], geom: dict[str, Any], params: ApproachParams) -> list[Step]:
    """Steps of one excursion from g_a: pre-hold, setup (rise, lateral; a shell start: rise to h, lateral, descend), start hold,
    scripted approach onto the plan's goal, post hold. A start above the goal: the setup travels at h and comes down to the start
    over the goal; the approach is the vertical descent alone."""
    zoff = goal_z_ref_offset_mm(geom)
    start = [*offset_pose(G_pose6, start_offset_from_G_mm(plan.start_offset_mm, plan.goal_offset_mm, plan.start_in_shell, zoff), axis_frame=geom["axis_frame"])[:3], *plan.start_pose[3:]]
    h = z_ref(G_pose6, geom) + plan.approach_height_mm / 1000.0
    goal = offset_pose(G_pose6, plan.goal_offset_mm, axis_frame=geom["axis_frame"])
    if plan.start_above:
        low = plan.start_offset_mm["z"] < plan.approach_height_mm
        setup = [("setup_rise", [g_a_pose6[0], g_a_pose6[1], h, *g_a_pose6[3:]]), ("setup_lateral", [*start[:2], h, *start[3:]] if low else start), *([("setup_descend", start)] if low else [])]
        return [
            _hold(PHASE_HOLD_GOAL, "pre", params.hold_start_s),
            _move(PHASE_SETUP, SOURCE_SETUP, setup),
            _hold(PHASE_HOLD_START, "start", params.hold_start_s),
            _move(PHASE_APPROACH, SOURCE_APPROACH, [("approach_descend", goal)]),
            _hold(PHASE_HOLD_GOAL, "post", params.hold_goal_s),
        ]
    first = [("approach_vertical", [*start[:2], h, *start[3:]])] if plan.approach_height_mm != plan.start_offset_mm["z"] else []
    if plan.start_in_shell:
        setup = [("setup_rise", [g_a_pose6[0], g_a_pose6[1], h, *g_a_pose6[3:]]), ("setup_lateral", [*start[:2], h, *start[3:]]), ("setup_descend", start)]
    else:
        setup = [("setup_rise", [g_a_pose6[0], g_a_pose6[1], start[2], *g_a_pose6[3:]]), ("setup_lateral", start)]
    return [
        _hold(PHASE_HOLD_GOAL, "pre", params.hold_start_s),
        _move(PHASE_SETUP, SOURCE_SETUP, setup),
        _hold(PHASE_HOLD_START, "start", params.hold_start_s),
        *_approach_steps(first, goal, h, params),
    ]


def opening_script(current_pose6: Sequence[float], first_plan: ExcursionPlan, G_pose6: Sequence[float], geom: dict[str, Any], params: ApproachParams) -> list[Step]:
    """The run's opening approach onto the first goal: vertical rise from the current pose, lateral, descent, post hold."""
    h = max(current_pose6[2], z_ref(G_pose6, geom) + first_plan.approach_height_mm / 1000.0)
    rise = ("opening_rise", [current_pose6[0], current_pose6[1], h, *current_pose6[3:]])
    return _approach_steps([rise], offset_pose(G_pose6, first_plan.goal_offset_mm, axis_frame=geom["axis_frame"]), h, params)


def admit_script(
    steps: list[Step], *, workspace: WorkspaceBounds, G_pose6: Sequence[float], geom: dict[str, Any], params: ApproachParams, shell_floor_m: float | None = None
) -> list[str]:
    """Problems with a script's waypoints (workspace, floor at the region's bottom, clearance, pre-insert height, level lateral legs,
    vertical descents); empty = admitted. ``setup_descend`` may go below the clearance only down to ``shell_floor_m`` (a shell start or a
    start above the goal). The bottom is G for a region that starts at G; a taught region may reach below G."""
    eps = 1e-9
    floor = z_ref(G_pose6, geom) + params.clearance_mm / 1000.0
    bottom = G_pose6[2] + min(0.0, B.geometry_bounds_mm(geom)["z"][0]) / 1000.0
    legs = [leg for s in steps for leg in s.legs]
    problems = []
    for i, (name, wp) in enumerate(legs):
        if not workspace.contains(wp[:3]):
            problems.append(f"{name} {list(wp[:3])} outside the workspace")
        if wp[2] < bottom - eps:
            problems.append(f"{name} z={wp[2]:.4f} below the region's bottom z={bottom:.4f}")
        if (name in DESCENT_LEGS or name == "setup_descend") and i and math.hypot(wp[0] - legs[i - 1][1][0], wp[1] - legs[i - 1][1][1]) > eps:
            problems.append(f"descent leg {name} is not vertical: it ends {list(wp[:2])} but starts {list(legs[i - 1][1][:2])}")
        shell_ok = name == "setup_descend" and shell_floor_m is not None and wp[2] >= shell_floor_m - eps
        if name not in DESCENT_LEGS and name != "opening_rise" and not shell_ok and wp[2] < floor - eps:
            problems.append(f"{name} z={wp[2]:.4f} below clearance z={floor:.4f}")
        if name == "descend_to_preinsert" and abs(wp[2] - legs[i + 1][1][2] - params.preinsert_mm / 1000.0) > eps:
            problems.append(f"{name} z={wp[2]:.4f} not at goal z + preinsert {params.preinsert_mm} mm")
        if name in LATERAL_LEGS and abs(wp[2] - legs[i - 1][1][2]) > eps:
            problems.append(f"lateral leg {name} ends at z={wp[2]:.4f} but starts at z={legs[i - 1][1][2]:.4f}")
    return problems
