"""Golden pose G for near-field approach runs: config lookup, the G-relative error, the success-region test and the joystick
teach step. Shared by experiment_a_near and other approach runners; it reuses Experiment B's own helpers and conventions.

Stable API (names and return keys):

* ``component_cfg(component) -> dict``: the component's entry in configs/experiment_b.example.json (the table the
  three-view training set used: ``approach_prompt``, ``gripper_raw``, ``intervals_mm`` / ram ``strip``, ...).
* ``error_vs_golden(G_pose6, pose6) -> dict``: ``dx_mm, dy_mm, dz_mm, dist_mm, yaw_deg`` (plus ``rot_deg``, ``tilt_deg``, and
  ``dx_own_mm, dy_own_mm``: the same horizontal offset along / across the final pose's own jaw axis, which the position verdict
  reads for the ``OWN_JAW_FRAME`` components, see ``position_error``). Experiment B's judge_capture.v1 ``error_mm_tool``: pose minus G in mm with x/y in G's horizontal tool frame
  (``experiment_b._tool_mm`` with ``experiment_b_approach.g_yaw_rad(G)``; x = finger axis), z along base Z; ``dist_mm`` = 3-D norm;
  ``yaw_deg`` = ``g_yaw_rad(pose) - g_yaw_rad(G)`` (base-frame yaw of the tool X axis, counter-clockwise seen from above positive,
  wrapped to +-180; with the tool pointing down, +t about tool Z reads as -t); ``rot_deg`` = ``experiment_b.rotation_difference_deg``;
  ``tilt_deg`` = the angle between the tool Z axis at the pose and at G. No yaw is folded: no component may be turned 180 degrees.
* ``active_region(component)``: the success region the verdict uses, in mm of pose minus G (the frame above): the taught one
  (``data/success_regions/<component>/rNNN.json``, the highest number is current; built from the taught boundary poses only, G is
  not added) when it exists, else the config one (``experiment_b.component_geometry`` / ``geometry_bounds_mm``; ram has no
  ``intervals_mm``: its ``strip`` x +-5, y +-30, z 0). ``{source: taught | config, id, run_id, shape: box | prism, bounds_mm,
  outline_mm (prism)}``. ``REGION_SHAPES``: a ``box`` is per-axis ranges; a ``prism`` (cpu) is the convex outline of the taught x / y,
  extruded over the taught z range. ``region_bounds_mm(component)``: its per-axis ``(lo, hi)`` (for a prism, of the outline), for display.
* ``in_region(component, err) -> bool``: the one position verdict, on the active region's real shape, widened by ``REGION_TOL_MM``
  (0.5 mm; a prism: within 0.5 mm of the outline counts as inside). ``judge_label`` is ``READY`` exactly when ``in_region``, else
  Experiment B's ``NOT_READY`` wording (``b_to_vlm_dataset.label``).
* ``verdict(component, err) -> dict``: ``in_region``, ``rotation_ok`` (``ROTATION_LIMITS_DEG``: the plain yaw and
  the tilt) and ``words`` ("position INSIDE, rotation OK" or what is outside); the verdict both test entries print.
* ``teach_region(session, G) -> dict``: boundary poses that still succeed, each by the joystick mechanism of ``teach_golden``, stored
  as the component's next ``rNNN.json`` when there are enough; ``{"region": the stored region or None, "poses": count}`` (0 poses:
  the joystick was refused before any motion and the arm is untouched).
* ``teach_golden(session) -> dict | None``: for ``session.component`` on an ``experiment_a.ExperimentASession`` (or a subclass):
  A's ``_ensure_agent()`` first (GUID resolve and the "HANDS OFF" stick calibration, once per launch) so the teach instruction is
  printed only after calibration; then experiment A's own joystick ``reposition()`` up to its settled measurement after R34 (``_save_start`` is shadowed on the
  instance for that call, so no session start is recorded and ``session.start`` is unchanged), then ``gripper_to_taught``
  (gripper to the component's ``gripper_raw``, settle, measure), persisted as ``<run>/experiment_a/golden/<id>.json`` and
  journalled. Returns the G record (``id, component, tcp_pose, joints, gripper_raw`` and more), or ``None`` when the joystick
  is refused before any motion. ``q`` / Ctrl+C / joystick faults propagate exactly as from ``reposition()``.

Also: ``gripper_to_taught(session)`` (used by ``teach_golden`` and for every joystick start in experiment_a_near) and
``judge_label(component, err)`` (the B label text behind ``in_region``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import b_to_vlm_dataset as V
from . import experiment_a as A
from . import experiment_b as B
from .experiment_b_approach import g_yaw_rad
from .geometry import pose6_to_matrix

B_CONFIG = A.REPO_ROOT / "configs" / "experiment_b.example.json"
G_SCHEMA = "golden_pose.v1"
REGION_TOL_MM = V.REGION_TOL_MM
REGIONS_DIR = A.REPO_ROOT / "data" / "success_regions"  # <component>/rNNN.json, never overwritten; move a folder away to go back to the config region
SIM_REGIONS = False  # set once by each session (set_session_mode): a simulated session uses REGIONS_DIR's sibling "<name>_sim"
REGION_SCHEMA = "success_region.v1"
# The rotation part of the verdict, in degrees. yaw = the limit on |yaw|, the plain yaw (+-180): no component may be
# turned 180 degrees (the wrist camera would be on the wrong side), so nothing is folded; cpu_fan 90 is an interim number (the screw is
# round, but no component may be flipped). tilt = the angle between the tool Z axis at the final pose and at G.
ROTATION_LIMITS_DEG = {"cpu_fan": {"yaw": 90.0, "tilt": 5.0}, "ram": {"yaw": 5.0, "tilt": 5.0}, "connector": {"yaw": 5.0, "tilt": 5.0},
                       "graphic_card": {"yaw": 5.0, "tilt": 5.0}, "cpu": {"yaw": 5.0, "tilt": 5.0}}
# The shape of a taught region. box = per-axis [min, max] (at least 2 poses); prism (the cpu region is five-sided with a
# pointed corner, seen from above) = the convex outline of the taught x / y, from the lowest to the highest taught z (at least 3 poses
# not on one line in x / y).
REGION_SHAPES = {"cpu_fan": "box", "ram": "box", "connector": "box", "graphic_card": "box", "cpu": "prism"}
# Where the jaw direction is free (a round
# target), the position verdict reads x / y along and across the FINAL gripper's own jaw axis, not G's: what matters is the clearance
# between the fingers and the target. The other components keep G's frame (their yaw is limited to 5 degrees).
OWN_JAW_FRAME = ("cpu_fan",)
MIN_POSES = {"box": 2, "prism": 3}
NEXT_POSE_PROMPT = "[TEACH REGION] Next:\n  Enter  another boundary pose\n  0      finish\nchoice: "  # one choice per line
_AXIS_KEYS = (("x", "dx_mm"), ("y", "dy_mm"), ("z", "dz_mm"))


def component_cfg(component: str) -> dict[str, Any]:
    return B.load_config(B_CONFIG)["components"][component]


def error_vs_golden(G_pose6: Sequence[float], pose6: Sequence[float]) -> dict[str, float]:
    e = B._tool_mm(pose6, G_pose6, g_yaw_rad(G_pose6))  # noqa: SLF001 - the helper behind judge_capture.v1 error_mm_tool
    own = B._tool_mm(pose6, G_pose6, g_yaw_rad(pose6))  # noqa: SLF001 - the same offset along / across the final pose's own jaw axis
    yaw = (math.degrees(g_yaw_rad(pose6) - g_yaw_rad(G_pose6)) + 180.0) % 360.0 - 180.0
    z_dot = float(np.dot(pose6_to_matrix(pose6)[:3, 2], pose6_to_matrix(G_pose6)[:3, 2]))
    return {"dx_mm": e["x"], "dy_mm": e["y"], "dz_mm": e["z"], "dist_mm": math.sqrt(e["x"] ** 2 + e["y"] ** 2 + e["z"] ** 2),
            "dx_own_mm": own["x"], "dy_own_mm": own["y"], "yaw_deg": yaw, "rot_deg": B.rotation_difference_deg(pose6, G_pose6),
            "tilt_deg": math.degrees(math.acos(max(-1.0, min(1.0, z_dot))))}


def set_session_mode(live: bool) -> None:
    """Called once by each session at its start. A simulated session reads and writes its regions in ``success_regions_sim``, which a
    live session never reads: a region taught under --sim never becomes the verdict of a live trial."""
    global SIM_REGIONS
    SIM_REGIONS = not live


def regions_dir() -> Path:
    return REGIONS_DIR.with_name(REGIONS_DIR.name + "_sim") if SIM_REGIONS else REGIONS_DIR


def current_region(component: str) -> dict[str, Any] | None:
    """The taught region with the highest number for ``component`` (with its ``path``), or None."""
    files = sorted((regions_dir() / component).glob("r[0-9][0-9][0-9].json"))
    return {**json.loads(files[-1].read_text()), "path": str(files[-1])} if files else None


def active_region(component: str) -> dict[str, Any]:
    """Which region the verdict uses: ``{source: taught | config, id, path, run_id, shape, bounds_mm, outline_mm (prism)}``."""
    reg = current_region(component)
    if reg:
        return {"source": "taught", "id": reg["id"], "path": reg["path"], "run_id": reg["run_id"], "shape": reg["shape"],
                "bounds_mm": {a: tuple(v) for a, v in reg["bounds_mm"].items()}, **({"outline_mm": reg["outline_mm"]} if reg["shape"] == "prism" else {})}
    return {"source": "config", "id": None, "path": str(B_CONFIG), "run_id": None, "shape": "box",
            "bounds_mm": V.region_bounds(B.load_config(B_CONFIG), component)}


def region_bounds_mm(component: str) -> dict[str, tuple[float, float]]:
    return active_region(component)["bounds_mm"]


def outline_hull(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """The convex hull of x / y points, counter-clockwise, without points on its edges (Andrew's monotone chain)."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) < 3:
        return [list(p) for p in pts]
    hull = []
    for seq in (pts, pts[::-1]):
        part: list[tuple[float, float]] = []
        for p in seq:
            while len(part) >= 2 and _cross(part[-2], part[-1], p) <= 0:
                part.pop()
            part.append(p)
        hull += part[:-1]
    return [list(p) for p in hull]


def _cross(o: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def outline_distance(p: Sequence[float], outline: Sequence[Sequence[float]]) -> float:
    """0 when (x, y) lies inside the counter-clockwise convex outline, else its distance to the outline in mm."""
    edges = list(zip(outline, [*outline[1:], outline[0]]))
    if all(_cross(a, b, p) >= 0 for a, b in edges):
        return 0.0
    dist = []
    for a, b in edges:
        ab, ap = np.subtract(b, a), np.subtract(p, a)
        t = min(1.0, max(0.0, float(np.dot(ap, ab) / np.dot(ab, ab))))
        dist.append(float(np.linalg.norm(ap - t * ab)))
    return min(dist)


def _position_out(reg: dict[str, Any], err: dict[str, float], tol: float) -> list[str]:
    """What lies outside the region widened by ``tol``: the axes with their values, or a prism's outline distance."""
    b = reg["bounds_mm"]
    if reg["shape"] != "prism":
        return [f"d{a} {err[k]:+.1f} mm" for a, k in _AXIS_KEYS if not b[a][0] - tol <= err[k] <= b[a][1] + tol]
    out = [] if b["z"][0] - tol <= err["dz_mm"] <= b["z"][1] + tol else [f"dz {err['dz_mm']:+.1f} mm"]
    d = outline_distance((err["dx_mm"], err["dy_mm"]), reg["outline_mm"])
    return out + ([f"dx {err['dx_mm']:+.1f} dy {err['dy_mm']:+.1f} mm, {d:.1f} mm outside the outline"] if d > tol else [])


def position_error(component: str, err: dict[str, float]) -> dict[str, float]:
    """``err`` as the position verdict reads it: for an OWN_JAW_FRAME component dx / dy are the values along and across the final
    gripper's own jaw axis (``dx_own_mm``, ``dy_own_mm``); for the others they stay in G's frame."""
    return {**err, "dx_mm": err["dx_own_mm"], "dy_mm": err["dy_own_mm"]} if component in OWN_JAW_FRAME else err


def in_region(component: str, err: dict[str, float]) -> bool:
    """The one position verdict: inside the active region's real shape, widened by REGION_TOL_MM (``position_error``'s x / y)."""
    return not _position_out(active_region(component), position_error(component, err), REGION_TOL_MM)


def judge_label(component: str, err: dict[str, float]) -> str:
    """``READY`` exactly when ``in_region``; else B's wording for this error, e.g. ``NOT_READY <10mm +x``."""
    if in_region(component, err):
        return "READY"
    never = {a: (math.inf, -math.inf) for a in B.AXES}  # B's NOT_READY text depends only on the error, not on the bounds
    err = position_error(component, err)
    return V.label({"x": err["dx_mm"], "y": err["dy_mm"], "z": err["dz_mm"]}, never, 0.0)


def verdict(component: str, err: dict[str, float]) -> dict[str, Any]:
    """Position (``in_region``) and rotation (``ROTATION_LIMITS_DEG``) of a pose against G, and the words both entries print, e.g.
    ``position INSIDE, rotation OK`` or ``position OUTSIDE (dz +3.2 mm), rotation OUTSIDE (tilt 6.1 deg)``. For an OWN_JAW_FRAME
    component the words end with the x / y the position was judged with."""
    lim, yaw = ROTATION_LIMITS_DEG[component], err["yaw_deg"]
    pos = _position_out(active_region(component), position_error(component, err), REGION_TOL_MM)
    rot = (([f"yaw {yaw:+.1f} deg"] if abs(yaw) > lim["yaw"] else [])
           + ([f"tilt {err['tilt_deg']:.1f} deg"] if err["tilt_deg"] > lim["tilt"] else []))
    words = (f"position {'OUTSIDE (' + ', '.join(pos) + ')' if pos else 'INSIDE'}, "
             f"rotation {'OUTSIDE (' + ', '.join(rot) + ')' if rot else 'OK'}")
    if component in OWN_JAW_FRAME:
        words += f" [position judged along / across the final jaw axis: dx {err['dx_own_mm']:+.1f} dy {err['dy_own_mm']:+.1f} mm]"
    return {"in_region": not pos, "rotation_ok": not rot, "words": words}


def gripper_to_taught(session: Any) -> dict[str, Any]:
    """Gripper to ``session.component``'s ``gripper_raw`` with Experiment B's own set-and-read-back (donor teleop speed,
    motion.gripper_settle_s or 1.5 s, approach.gripper_tolerance_counts), then A's measured settle and a fresh A measurement.
    A gripper outside the tolerance is reported and recorded, not refused."""
    cfg = B.load_config(B_CONFIG)
    raw = int(cfg["components"][session.component]["gripper_raw"])
    grip = B.set_and_verify_gripper(session.robot, session.obs_client, raw, int(cfg["approach"]["gripper_tolerance_counts"]),
                                    settle_s=cfg["motion"].get("gripper_settle_s", 1.5), clock=session.clock, sleep=session.sleep)
    session.term.show(f"[GRIPPER] {session.component}: set to the taught opening {raw}/255, measured {grip['measured']}" + ("" if grip["ok"] else "  (OUTSIDE the tolerance: check the fingers)"))
    settle = A.wait_settled(session.obs_client, session.settle_cfg, clock=session.clock, sleep=session.sleep)
    if not settle["ok"]:
        raise A.Halt("arm did not settle after setting the gripper; nothing recorded")
    return {**session._measure(), "settle": settle, "gripper_set": grip}  # noqa: SLF001


class _ReachedG(Exception):
    """Raised by the shadowed ``_save_start``: ``reposition()`` ends right after its settled measurement (joystick released)."""


def joystick_to_pose(session: Any) -> dict[str, Any] | None:
    """Experiment A's joystick ``reposition()`` up to its settled measurement after R34, with no session start recorded
    (``_save_start`` shadowed on the instance for that call). Returns that measurement, or None when the joystick is refused before
    any motion. ``q`` / Ctrl+C / joystick faults propagate exactly as from ``reposition()``."""
    got: dict[str, Any] = {}

    def reached(start: Any) -> None:
        got["measured"] = start.measured
        raise _ReachedG

    session._save_start = reached  # instance attribute, removed below: the class's _save_start is untouched
    try:
        if not session.reposition():
            return None  # joystick refused before any motion: the arm is untouched
    except _ReachedG:
        pass
    finally:
        del session._save_start
    session.phase = "idle"  # the arm is stationary where R34 left it
    return got["measured"]


def teach_golden(session: Any) -> dict[str, Any] | None:
    comp = session.component
    if session._ensure_agent() is None:  # noqa: SLF001 - A's joystick: GUID resolve + "HANDS OFF" calibration first (once per launch)
        return None  # joystick refused before any motion: nothing taught, the arm is untouched
    session.journal.write("teach_g_begin", component=comp, at_start=session.start.start_id)
    session.term.show(f"[TEACH G] {comp}: joystick the arm to the IDEAL grasp-start pose. R34 records it as G (not as a session start); "
                      f"the gripper is then set to the taught opening {component_cfg(comp)['gripper_raw']}/255 before G is measured.")
    if joystick_to_pose(session) is None:
        return None  # joystick refused before any motion: nothing taught, the arm is untouched
    m = gripper_to_taught(session)
    gdir = session.adir / "golden"
    n = len(list(gdir.glob("*.json"))) + 1 if gdir.is_dir() else 1
    G = {"schema": G_SCHEMA, "id": f"g{n:03d}_{comp}", "component": comp, "tcp_pose": m["tcp_pose"], "joints": m["joints"], "gripper_raw": m["gripper_raw"],
         "yaw_deg": math.degrees(g_yaw_rad(m["tcp_pose"])), "gripper_set": m["gripper_set"], "settle": m["settle"], "measured_at": m["measured_at"],
         "session_start_at_teach": session.start.start_id,
         "source": "experiment A reposition() (donor JoystickAgent, correction map, R34, measured settle), then the gripper to gripper_raw, settle, A _measure"}
    A.write_json(gdir / f"{G['id']}.json", G, exclusive=True)
    session.journal.write("golden_pose_taught", **G)
    session.term.show(f"[TEACH G] {G['id']} recorded: TCP xyz {[round(v, 4) for v in m['tcp_pose'][:3]]} m, yaw {G['yaw_deg']:.1f} deg, gripper {m['gripper_raw']}/255.")
    return G


def region_from(poses: Sequence[dict[str, Any]], shape: str) -> dict[str, Any] | None:
    """The region of the taught poses only (``vs_G``; G is not added): a ``box`` = per-axis [min, max]; a ``prism`` = the convex outline
    of x / y (``outline_mm``, counter-clockwise) with the z range, ``bounds_mm`` = its per-axis ranges. None with too few poses
    (``MIN_POSES``; a prism also needs them not on one line in x / y)."""
    pts = [[p["vs_G"][k] for _, k in _AXIS_KEYS] for p in poses]
    if len(pts) < MIN_POSES[shape]:
        return None
    ranges = {a: [min(q[i] for q in pts), max(q[i] for q in pts)] for i, (a, _) in enumerate(_AXIS_KEYS)}
    if shape == "box":
        return {"shape": "box", "bounds_mm": ranges}
    outline = outline_hull([q[:2] for q in pts])
    return {"shape": "prism", "outline_mm": outline, "bounds_mm": ranges} if len(outline) >= 3 else None


def box_words(bounds: dict[str, Sequence[float]]) -> str:
    return " ".join(f"{a}[{bounds[a][0]:+.1f},{bounds[a][1]:+.1f}]" for a, _ in _AXIS_KEYS) + " mm"


def golden_words(reg: dict[str, Any]) -> str:
    """Where G (0, 0, 0) lies relative to the region itself (not widened): inside, or outside by how many mm on which axis."""
    b, out = reg["bounds_mm"], []
    for a, _ in (_AXIS_KEYS[2:] if reg["shape"] == "prism" else _AXIS_KEYS):
        out += [f"{a} by {b[a][0]:.1f} mm"] if b[a][0] > 0 else [f"{a} by {-b[a][1]:.1f} mm"] if b[a][1] < 0 else []
    d = outline_distance((0.0, 0.0), reg["outline_mm"]) if reg["shape"] == "prism" else 0.0
    out += [f"x / y by {d:.1f} mm (outside the outline)"] if d > 0 else []
    return "inside the region" if not out else "outside the region: " + ", ".join(out)


def teach_region(session: Any, G: dict[str, Any]) -> dict[str, Any]:
    """For ``session.component`` against its G: boundary poses that are still a success, each by ``joystick_to_pose`` (R34, measured
    after the settle, no session start), until the operator finishes. With enough poses (``MIN_POSES``) the region of
    ``REGION_SHAPES`` is stored as the next ``regions_dir()/<component>/rNNN.json`` (never overwritten) with every raw pose, and where
    G lies relative to it is printed (no block). ``{"region": the stored region or None, "poses": number of poses recorded}``."""
    comp, shape = session.component, REGION_SHAPES[session.component]
    need = f"at least {MIN_POSES[shape]} poses" + (" not on one line seen from above" if shape == "prism" else "")
    session.journal.write("teach_region_begin", component=comp, golden_id=G["id"], shape=shape)
    session.term.show(f"[TEACH REGION] {comp}: joystick the arm to a pose that is still a success, at the edge of what works, and keep the "
                      f"rotation as at G. R34 records it (not as a session start). The region ({shape}, {need}) is built from these poses only; "
                      f"{G['id']} is the frame it is measured in.")
    poses: list[dict[str, Any]] = []
    while True:
        m = joystick_to_pose(session)
        if m is None:
            break  # no pose: the joystick was refused before any motion (or a caller's reposition() handled L34): finish as with 0
        err = error_vs_golden(G["tcp_pose"], m["tcp_pose"])
        poses.append({"tcp_pose": m["tcp_pose"], "joints": m["joints"], "measured_at": m["measured_at"], "vs_G": err})
        ranges = {a: [min(p["vs_G"][k] for p in poses), max(p["vs_G"][k] for p in poses)] for a, k in _AXIS_KEYS}
        session.term.show(f"[TEACH REGION] pose {len(poses)} vs {G['id']}: dx {err['dx_mm']:+.1f} dy {err['dy_mm']:+.1f} dz {err['dz_mm']:+.1f} mm, "
                          f"yaw {err['yaw_deg']:+.1f} deg, tilt {err['tilt_deg']:.1f} deg.  Range so far: {box_words(ranges)}")
        if not A.enter_or_cancel(session.term, NEXT_POSE_PROMPT):
            break
    region = region_from(poses, shape)
    if region is None:
        session.term.show(f"[TEACH REGION] a {shape} region needs {need}; {len(poses)} recorded: nothing stored.")
        return {"region": None, "poses": len(poses)}
    folder = regions_dir() / comp
    files = sorted(folder.glob("r[0-9][0-9][0-9].json"))
    reg = {"schema": REGION_SCHEMA, "id": f"r{int(files[-1].stem[1:]) + 1 if files else 1:03d}", "component": comp, "run_id": session.writer.run_id,
           "golden": {"id": G["id"], "tcp_pose": G["tcp_pose"]}, "poses": poses, **region, "golden_position": golden_words(region), "time": session.clock(),
           "frame": "pose minus G in mm: x / y in G's horizontal tool frame (x = finger axis), z = base Z; the verdict widens the region by REGION_TOL_MM"}
    path = folder / f"{reg['id']}.json"
    A.write_json(path, reg, exclusive=True)
    session.journal.write("success_region_taught", component=comp, id=reg["id"], path=str(path), golden_id=G["id"], shape=shape,
                          bounds_mm=reg["bounds_mm"], outline_mm=reg.get("outline_mm"), golden_position=reg["golden_position"], poses=len(poses))
    corners = f", outline {[[round(v, 1) for v in c] for c in reg['outline_mm']]} mm (x, y)" if shape == "prism" else ""
    session.term.show(f"[TEACH REGION] {reg['id']} stored for {comp} ({shape}, {len(poses)} poses): {box_words(reg['bounds_mm'])}{corners}, widened by "
                      f"{REGION_TOL_MM:g} mm in the verdict. It is the active region from now on.")
    session.term.show(f"[TEACH REGION] {G['id']} lies {reg['golden_position']}." + ("" if reg["golden_position"] == "inside the region" else
                                                                                     " Teach G again or teach the region again."))
    return {"region": {**reg, "path": str(path)}, "poses": len(poses)}
