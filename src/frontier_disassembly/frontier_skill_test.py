"""A candidate skill of one kind, run once from each of seven starts around G, in ONE program (new entry; frontier_approach,
frontier_then_skill and experiment_a_skill are unchanged). It tests skill files that a model wrote from recorded
demonstrations. No model is called here.

    python -m frontier_disassembly.frontier_skill_test --live --confirm-hardware \\
        --kind <kind> --candidate <the candidate's folder <kind>/>

* at launch, before anything connects: the candidate folder is read once. It is refused unless its name is ``--kind``, its
  ``manifest.json`` names that kind and the sha256 of ``<kind>.csv`` and ``relative_count.json`` and both match, every data row of the CSV
  has at least 14 columns with numbers in columns 1 to 13 (the donor loader silently skips a shorter row) and the relative count is 1 to
  the number of rows. Every frontier_approach option is refused (REFUSED_OPTIONS: --model, --effort, --no-fast, --reference-dir,
  --task-numbers, --level, --knowledge-dir, --freeze-knowledge, --library-version, --guided-explore, --explore-budget, --budget, --scored,
  --placement-id, --pin-texts, --core, --decisions, --decision-moves, --no-g, --auto-verdict, --auto-clearance, --auto-clearance-offsets,
  --auto-starts, --auto-start-points): each writes and exits or means nothing here; experiment A's options pass (--run-id X or
  --run-id=X; default skilltest_<time>). The pinned native skill files are authenticated as in frontier_then_skill. The three files
  are copied into the run (``candidate/``) and the candidate's executor is built from that copy: the donor's CSVSkillExecutor class with the builder's
  arguments and the pinned execution config (cwd = donor root), refused unless its acceleration, its execution settings, the default ones
  and its grasp threshold equal the native executor's; native grasp/drop verification is disabled as in frontier_then_skill;
* the session is frontier_approach's (HOME at launch, the robot guard, G, joystick starts, A's return), with this menu: Enter = the next
  start not yet run in this launch, 1-7 = that start (again), g = teach G or reuse a G saved by an earlier run, j = joystick new start
  (frontier_approach's 2; here 2 is start 2), 0 = exit. graphic_card: its G is turned 90 degrees from HOME and leg A turns at most 90
  degrees, so start from the joystick start that teach G asks for right after G, which is turned like G;
* the seven starts, ONE run each, in G's frame (golden_pose: x along G's jaw axis seen from above, y across it,
  z up), in G's orientation: the centre of the active success region's bounds, then the centres of its faces x-, x+, y-, y+, z-, z+.
  A start outside the region (a corner of the cpu's prism) is not offered. The floor is NOT lowered: leg B
  keeps a trial's floor, G z - LIMITS["floor_below_G_m"] (5 mm), so the z- start is at most LOW_START_MM = 4.9 mm below G, 0.1 mm
  above the floor because check_move reads a target rebuilt from a displacement rounded to 10 micrometres (a target at exactly -5.0 mm
  is refused about every second time). For ram (region z from -11 mm) and graphic_card (from -6 mm) the low start is therefore 4.9 mm
  below G, not the region's bottom; the record keeps the region's own z lo beside the offset tested;
* one start: nothing moves unless there are G, a taught volume, a usable clearance height (confirmed once per launch) and the arm at the
  session start at or above the clearance height, both legs pass check_move as a trial's move does (the floor G - 5 mm, the volume along
  the line with the keep-out off as in trials, 0.30 m, 90 degrees, the turn and tilt from HOME), and the candidate passes
  ``skill_problems`` against the PINNED skill of the kind run from the same start (the corridor around its path, the volume's outline and
  0.80 m, the guard height and 100 degrees, the gripper's releases); a refusal by them is recorded in the attempt's folder. Then: your
  approval (the offset and the depth); leg A, one straight moveL from the session start to above the start at the clearance height,
  turned to G's orientation; the gripper to the kind's taught opening; your approval; leg B, straight down to the start; the
  ``before_`` views; your approval of the skill (shown: the execution settings that still act, and the candidate's and the pinned
  skill's lowest target, transport height and last release from this start); the candidate ONCE from the measured pose, exactly as
  frontier_then_skill runs the pinned skill (s stops it, q / Ctrl+C abort); the return question and A's reset to the session start (an
  arm that did not settle after the attempt: no question, the session halts); the ``after_`` views; your key (frontier_then_skill's
  three: 1 = off the board and in its place, 2 = off the board but not in its place, 3 = still on the board) and an optional note;
* a skill that was stopped, faulted, returned incomplete or left the arm unsettled: the ``after_`` views and your key where the arm
  stands (nothing moves), then the session halts as in frontier_then_skill;
* records per attempt in ``<run>/skill_test/<config>/<kind>/trial_NNN/``: ``skill_test.json`` (the candidate's sha256, G, the region,
  the offset, the targets, the legs, the measured trigger and the executor's SOFTWARE outcome; written once when the attempt ends,
  before the return) and ``skill_test_outcome.json`` (your key and where the arm is, written once). At exit ``skill_test_summary.json``
  in the run: every attempt of this candidate (the sha256 of its CSV and of its relative_count.json) in the runs of the same mode
  (live / sim) under the output root; a record that cannot be read is listed as unreadable, and a failing summary never stops the exit.

It never: calls a model, lowers the floor, runs the pinned skill, writes anything in SEA-VLA, judges whether the part came out (your key
does), or moves after a refusal.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import experiment_a as A
from . import experiment_a_skill as S
from . import frontier_approach as FA
from . import frontier_then_skill as TS
from . import golden_pose as GP
from .experiment_b_approach import offset_pose

MODEL_ID = "skill_test"  # attempts go to <run>/skill_test/<config>/<kind>/trial_NNN/
RECORD_NAME, SCHEMA = "skill_test.json", "frontier_skill_test.v1"
OUTCOME_NAME, OUTCOME_SCHEMA = "skill_test_outcome.json", "frontier_skill_test_outcome.v1"
SUMMARY_NAME, SUMMARY_SCHEMA = "skill_test_summary.json", "frontier_skill_test_summary.v1"
CANDIDATE_DIR = "candidate"  # the candidate's three files, copied into the run at launch; the executor loads this copy
STARTS = ("centre", "x-", "x+", "y-", "y+", "z-", "z+")  # menu keys 1-7
LOW_START_MM = -(FA.LIMITS["floor_below_G_m"] * 1000.0 - 0.1)  # -4.9: the trials' floor (G - 5 mm) plus 0.1 mm for check_move's rounding
SAMPLE_M = 0.005  # (a) both paths are sampled every 5 mm or finer: a leg's whole straight line is compared, not only its ends
CORRIDOR_M = 0.020  # (a) a candidate point needs a point of the pinned path within 20 mm horizontally: it visits no new place
BELOW_PINNED_M = 0.003  # (a) and lies at most 3 mm below the lowest of those pinned points: it goes no lower over the same ground
CLOSED_ABOVE = 100  # (e) a command above 100 is a grasp (the executor's CLOSE_THRESHOLD); a command at most 100 right after one is a release
OPEN_AT_END = 10  # (e) the last command at most 10: the part is let go before A's reset carries the gripper back over the board
RELEASE_NEAR_M = 0.020  # (e) a release within 20 mm (3D) of a release of the pinned skill: the part is put down where the demonstration put it
TRANSPORT_SIDEWAYS_M = 0.150  # shown at the skill's approval: the transport height is the lowest point more than 150 mm sideways from the start
REFUSED_OPTIONS = (  # frontier_approach's options: each writes and exits or means nothing here (no model, library, scoring, core, level, decisions,
    "--model", "--effort", "--no-fast", "--reference-dir", "--task-numbers", "--level",  # automatic run or no-G trials); refused by main
    "--knowledge-dir", "--freeze-knowledge", "--library-version", "--guided-explore", "--explore-budget", "--budget",
    "--scored", "--placement-id", "--pin-texts", "--core", "--decisions", "--decision-moves", "--no-g",
    "--auto-verdict", "--auto-clearance", "--auto-clearance-offsets", "--auto-starts", "--auto-start-points")
ARM_WORDS = {"completed": "back at the session start (A's reset)", "not started": "where the attempt stopped (no return)",
             "started": "A's reset to the session start was started and did not complete: the arm is where the reset stopped"}
OUTCOME_PROMPT = FA.choices("[OUTCOME] start {n} ({name}), the {kind}: what do you see?", [
    ("1", "the part is off the board and in its place"), ("2", "the part is off the board but not in its place"), ("3", "the part is still on the board")])


# ---------------------------------------------------------------------------
# the candidate, the starts, the skill's targets (no robot, no session)
# ---------------------------------------------------------------------------


def _numbers(row: Sequence[str]) -> bool:
    """At least 14 columns and finite numbers in columns 1 to 13 (what the donor loader reads)."""
    if len(row) < 14:
        return False
    try:
        return all(math.isfinite(float(row[i])) for i in range(1, 14))
    except ValueError:
        return False


def load_candidate(folder: Path, kind: str) -> dict[str, Any]:
    """The candidate folder ``<kind>/``, read once (the bytes returned are the bytes checked). A.Refused unless the folder's name is
    ``kind``, manifest.json names ``kind`` and the sha256 of <kind>.csv and relative_count.json and both match, every CSV data row passes
    ``_numbers`` and relative_count.json = {kind: n} with 1 <= n <= the rows."""
    folder = Path(folder).resolve()
    names = ("manifest.json", f"{kind}.csv", "relative_count.json")
    if folder.name != kind:
        raise A.Refused(f"--candidate {folder}: the folder's name is not the kind {kind!r}")
    try:
        files = {n: (folder / n).read_bytes() for n in names}
        manifest = json.loads(files["manifest.json"])
        rc = json.loads(files["relative_count.json"])[kind]
        rows = list(csv.reader(io.StringIO(files[f"{kind}.csv"].decode())))[1:]  # the loader skips the header line
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise A.Refused(f"--candidate {folder}: unreadable ({exc!r})") from exc
    sha = {n: hashlib.sha256(files[n]).hexdigest() for n in names}
    m = manifest if isinstance(manifest, dict) else {}
    listed = m.get("files") if isinstance(m.get("files"), dict) else {}
    problems = [] if m.get("kind") == kind else [f"manifest.json names the kind {m.get('kind')!r}, not {kind!r}"]
    problems += [f"{n}: sha256 {sha[n]} is not the manifest's {listed.get(n)}" for n in names[1:] if listed.get(n) != sha[n]]
    bad = [i for i, row in enumerate(rows, 2) if not _numbers(row)]
    if bad:
        problems.append(f"{kind}.csv line(s) {', '.join(map(str, bad))}: fewer than 14 columns or not a number in columns 1 to 13 (the donor loader would skip it)")
    if not (isinstance(rc, int) and not isinstance(rc, bool) and 1 <= rc <= len(rows)):
        problems.append(f"relative_count.json: {rc!r} is not a count from 1 to the {len(rows)} rows")
    if problems:
        raise A.Refused(f"--candidate {folder}: " + "; ".join(problems))
    return {"kind": kind, "folder": str(folder), "files": files, "sha256": sha, "manifest": manifest, "waypoints": len(rows), "relative_count": rc}


def start_offsets(kind: str) -> dict[str, dict[str, float]]:
    """The starts of ``kind`` in G's frame (mm), in STARTS order: the centre of the active region's bounds, then its six face centres, the
    z- face no lower than LOW_START_MM. A start outside the region (``in_region``: a prism's outline) is left out."""
    b = GP.active_region(kind)["bounds_mm"]
    c = {a: (lo + hi) / 2.0 for a, (lo, hi) in b.items()}
    out = {"centre": dict(c)}
    for a in ("x", "y", "z"):
        out[f"{a}-"] = {**c, a: max(b[a][0], LOW_START_MM) if a == "z" else b[a][0]}
        out[f"{a}+"] = {**c, a: b[a][1]}
    return {n: e for n, e in out.items() if GP.in_region(kind, {"dx_mm": e["x"], "dy_mm": e["y"], "dz_mm": e["z"], "dx_own_mm": e["x"], "dy_own_mm": e["y"]})}


def leg(frm: Sequence[float], to: Sequence[float], bounds: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    """One straight move from ``frm`` to ``to`` checked as a trial's move is (check_move on the displacement): (target, None) or (None, why)."""
    target, why = FA.check_move(FA.displacement(frm, to), frm, **bounds)
    return (None, why) if why else ([float(x) for x in target], None)


def skill_targets(executor: Any, kind: str, trigger: Sequence[float]) -> list[list[float]]:
    """The base-frame targets ``executor.execute(kind, trigger)`` computes, with the executor module's own functions (csv_skill_executor.py
    execute, 594-619): the relative waypoints re-anchored at the trigger, the absolute ones as they are, rotation vectors aligned."""
    mod = sys.modules[type(executor).__module__]
    wps, rc = executor._skills[kind], executor._relative_counts[kind]  # noqa: SLF001 read-only
    T_offset = mod.pose6d_to_homogeneous(np.asarray(trigger, dtype=float)) @ np.linalg.inv(mod.pose6d_to_homogeneous(wps[0].tcp_pose))
    poses = [mod.homogeneous_to_pose6d(T_offset @ mod.pose6d_to_homogeneous(w.tcp_pose)) if i < rc else w.tcp_pose.copy() for i, w in enumerate(wps)]
    return [[float(x) for x in p] for p in mod.align_pose6d_rotvecs(poses, np.asarray(poses[0][3:6], dtype=np.float64))]


def _line(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The straight line from a to b (positions), every SAMPLE_M or finer, both ends included."""
    n = max(1, math.ceil(float(np.linalg.norm(b - a)) / SAMPLE_M))
    return a + (b - a) * (np.arange(n + 1)[:, None] / n)


def path_points(targets: Sequence[Sequence[float]]) -> np.ndarray:
    """The positions along the straight lines between consecutive targets (``_line``), the targets included."""
    p = np.asarray(targets, dtype=float)[:, :3]
    return np.vstack([p[:1], *(_line(a, b) for a, b in zip(p, p[1:]))])


def releases(grips: Sequence[int]) -> list[int]:
    """The waypoints where the gripper lets go: waypoint i's command is at most CLOSED_ABOVE after one above it at waypoint i - 1. The
    executor sends a segment's command before its moves (csv_skill_executor.py execute: _segment_by_gripper splits at every change, then
    _set_gripper at segment entry), while the arm stands at waypoint i - 1: the release happens there, so i - 1 is returned."""
    return [i - 1 for i in range(1, len(grips)) if grips[i] <= CLOSED_ABOVE < grips[i - 1]]


def _xyz(p: Sequence[float]) -> str:
    return f"x {p[0]:.4f} y {p[1]:.4f} z {p[2]:.4f} m"


def skill_problems(cand: Sequence[Sequence[float]], pinned: Sequence[Sequence[float]], cand_grips: Sequence[int], pin_grips: Sequence[int],
                   outline_xy: Sequence[Sequence[float]], guard_z: float, home_tcp: Sequence[float]) -> list[str]:
    """Why the candidate's targets may not run, compared with the PINNED skill's targets and gripper commands from the same trigger (fixed
    rules borrowed from Astra's moves would refuse the hand-made skills themselves). (a) the corridor: every point of the candidate's path
    (``path_points``) needs pinned path points within CORRIDOR_M horizontally and may lie at most BELOW_PINNED_M below the lowest of them;
    one line per candidate leg, its worst point. (c) a target outside the taught volume's outline or more than 0.80 m from the base axis
    (the executor reports a moveL timeout as arrived); (d) a target above the robot guard height or turned more than 100 degrees about the
    vertical from HOME (the executor's blended paths do not pass the robot guard); (e) the gripper (``releases``): the last command at
    most OPEN_AT_END, a last release within RELEASE_NEAR_M of the pinned skill's last release and every other release within
    RELEASE_NEAR_M of one of the pinned skill's. No tilt rule: the pinned cpu skill tilts 16 degrees."""
    out = []
    pin, c = path_points(pinned), np.asarray(cand, dtype=float)[:, :3]
    for i, (a, b) in enumerate(zip(c, c[1:])):
        s = _line(a, b)
        d = np.hypot(s[:, None, 0] - pin[None, :, 0], s[:, None, 1] - pin[None, :, 1])  # horizontal, candidate point x pinned point
        near = d <= CORRIDOR_M
        low = np.where(near, pin[None, :, 2], np.inf).min(axis=1)
        excess = np.where(near.any(axis=1), low - BELOW_PINNED_M - s[:, 2], d.min(axis=1) - CORRIDOR_M)
        k = int(np.argmax(excess))
        if excess[k] <= 0:
            continue
        p = s[k]
        if near[k].any():
            out.append(f"(a) waypoints {i} to {i + 1}: at x {p[0]:.4f} y {p[1]:.4f} m the candidate is at z {p[2]:.4f} m, {(low[k] - p[2]) * 1000:.1f} mm "
                       f"below the pinned skill's lowest point within {CORRIDOR_M * 1000:.0f} mm, z {low[k]:.4f} m (at most {BELOW_PINNED_M * 1000:.0f})")
        else:
            j = int(np.argmin(d[k]))
            out.append(f"(a) waypoints {i} to {i + 1}: at {_xyz(p)} the candidate is {d[k, j] * 1000:.0f} mm sideways from the pinned skill's path "
                       f"(at most {CORRIDOR_M * 1000:.0f}); the nearest pinned point is at z {pin[j, 2]:.4f} m")
    for i, p in enumerate(cand):
        if GP.outline_distance(p[:2], outline_xy) > 0:
            out.append(f"(c) waypoint {i} at x {p[0]:.4f} y {p[1]:.4f} m lies outside the taught volume's outline")
        if math.hypot(p[0], p[1]) > FA.LIMITS["max_from_base_m"]:
            out.append(f"(c) waypoint {i} is {math.hypot(p[0], p[1]):.3f} m from the base axis (at most {FA.LIMITS['max_from_base_m']:.2f} m)")
        if p[2] > guard_z:
            out.append(f"(d) waypoint {i} at z {p[2]:.4f} m is above the robot guard height z {guard_z:.4f} m")
        turn = FA.yaw_turn_deg(p, home_tcp)
        if abs(turn) > FA.LIMITS["max_yaw_from_home_deg"]:
            out.append(f"(d) waypoint {i} is turned {turn:+.0f} degrees about the vertical from HOME (at most {FA.LIMITS['max_yaw_from_home_deg']:.0f})")
    cr, pr = releases(cand_grips), releases(pin_grips)
    if cand_grips[-1] > OPEN_AT_END:
        out.append(f"(e) the last waypoint's gripper command is {cand_grips[-1]}, not open (at most {OPEN_AT_END}): the return would carry the part "
                   "and A's reset would let it go at the session start")
    if not cr:
        out.append(f"(e) the candidate never lets go: no command at most {CLOSED_ABOVE} after one above it")
    else:
        apart = math.dist(cand[cr[-1]][:3], pinned[pr[-1]][:3]) if pr else math.inf
        if apart > RELEASE_NEAR_M:
            out.append(f"(e) its last release, at waypoint {cr[-1]} ({_xyz(cand[cr[-1]])}), is {apart * 1000:.0f} mm from the pinned skill's last release"
                       + (f" at waypoint {pr[-1]} ({_xyz(pinned[pr[-1]])})" if pr else " (it has none)") + f" (at most {RELEASE_NEAR_M * 1000:.0f})")
        for j in cr[:-1]:
            apart = min((math.dist(cand[j][:3], pinned[k][:3]) for k in pr), default=math.inf)
            if apart > RELEASE_NEAR_M:
                out.append(f"(e) its release at waypoint {j} ({_xyz(cand[j])}) is {apart * 1000:.0f} mm from every release of the pinned skill "
                           f"(at most {RELEASE_NEAR_M * 1000:.0f})")
    return out


def compare(cand: Sequence[Sequence[float]], pinned: Sequence[Sequence[float]], cand_grips: Sequence[int], pin_grips: Sequence[int],
            start: Sequence[float]) -> dict[str, Any]:
    """What the operator cannot see at the start, for both skills from it: the lowest target relative to the start (mm), the transport
    height (the lowest path point more than TRANSPORT_SIDEWAYS_M sideways from the start) and the last release's position."""
    def one(t: Sequence[Sequence[float]], g: Sequence[int]) -> dict[str, Any]:
        pts, r = path_points(t), releases(g)
        far = pts[np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1]) > TRANSPORT_SIDEWAYS_M, 2]
        return {"lowest_from_start_mm": (min(p[2] for p in t) - start[2]) * 1000.0, "transport_z": float(far.min()) if far.size else None,
                "last_release": [float(x) for x in t[r[-1]][:3]] if r else None}
    c, p = one(cand, cand_grips), one(pinned, pin_grips)
    apart = math.dist(c["last_release"], p["last_release"]) * 1000.0 if c["last_release"] and p["last_release"] else None
    return {"candidate": c, "pinned": p, "last_release_apart_mm": apart}


def compare_words(cmp: dict[str, Any]) -> str:
    """``compare`` as the one line shown at the skill's approval."""
    c, p, apart = cmp["candidate"], cmp["pinned"], cmp["last_release_apart_mm"]
    z = lambda v: "none" if v is None else f"z {v:.4f} m"  # noqa: E731
    at = lambda v: "none" if v is None else _xyz(v)  # noqa: E731
    return (f"[SKILL] against the pinned skill from this start: lowest target {c['lowest_from_start_mm']:+.1f} mm from the start (pinned "
            f"{p['lowest_from_start_mm']:+.1f}); transport height (lowest point more than {TRANSPORT_SIDEWAYS_M * 1000:.0f} mm sideways from the start) "
            f"{z(c['transport_z'])} (pinned {z(p['transport_z'])}); last release at {at(c['last_release'])} (pinned {at(p['last_release'])}"
            + ("" if apart is None else f", {apart:.0f} mm apart") + ")")


# ---------------------------------------------------------------------------
# the session
# ---------------------------------------------------------------------------


class SkillTestSession(FA.FrontierSession):
    assets: dict[str, str] = {}  # per launch, set by main(): the authenticated native skill files
    candidate: dict[str, Any] = {}  # per launch, set by main(): load_candidate's result

    def __init__(self, **kw: Any):
        self.tried: set[str] = set()  # the starts whose skill was dispatched in this launch (Enter goes to the next one not in it)
        super().__init__(**kw)
        self.spec = dataclasses.replace(self.spec, model_id=MODEL_ID, notes="frontier_skill_test: a candidate skill from offset starts; no model")
        cand, kind = self.candidate, self.candidate["kind"]
        self.native = S.build_native_executor(self.donor, self.robot, self.obs_client)  # the pinned skills: compared with, never run
        self.mappings = S.authenticate_mappings(self.native, self.donor)
        folder = self.run_dir / CANDIDATE_DIR
        folder.mkdir(parents=True)
        for name, data in cand["files"].items():
            with (folder / name).open("xb") as f:
                f.write(data)
        with S.donor_cwd(self.donor.root):  # the builder's arguments and the pinned execution config (authenticated by main)
            cfg = json.loads(Path("configs/skills/execution_config.json").read_text())
            ex = type(self.native)(skill_csvs={kind: str(folder / f"{kind}.csv")}, robot_client=self.robot, obs_client=self.obs_client,
                                   relative_counts={kind: cand["relative_count"]}, execution_configs=cfg, move_speed=self.native._move_speed)  # noqa: SLF001
        nat = self.native
        differ = [what for what, a, b in (("move_accel", ex._move_accel, nat._move_accel), ("execution config", ex._exec_configs.get(kind), nat._exec_configs.get(kind)),  # noqa: SLF001
                                         ("default execution config", ex._default_exec_config, nat._default_exec_config),  # noqa: SLF001
                                         ("grasp threshold", ex._grasp_thresholds.get(kind), nat._grasp_thresholds.get(kind))) if a != b]  # noqa: SLF001
        if differ:
            raise A.Refused(f"the candidate's executor differs from the native one in: {', '.join(differ)}")
        S.disable_native_verification(ex)
        self.executor = ex
        self.cand_record = {"folder": cand["folder"], "copy": str(folder), "csv_sha256": cand["sha256"][f"{kind}.csv"],
                            "relative_count_sha256": cand["sha256"]["relative_count.json"], "manifest_sha256": cand["sha256"]["manifest.json"],
                            "manifest": cand["manifest"], "waypoints": cand["waypoints"], "relative_count": cand["relative_count"],
                            "move_speed_mps": ex._move_speed, "move_accel_mps2": ex._move_accel, "execution_config": dict(ex._exec_configs.get(kind, {})),  # noqa: SLF001
                            "grasp_threshold": ex._grasp_thresholds.get(kind), "native_grasp_drop_verification": S.NATIVE_VERIFICATION}  # noqa: SLF001
        self.journal.write("skill_test_session", kind=kind, candidate=self.cand_record, assets_sha256=self.assets, pinned=self.mappings[kind],
                           low_start_mm=LOW_START_MM, builder="donor CSVSkillExecutor with the builder's arguments and configs/skills/execution_config.json (cwd = donor root)")
        self.term.show(f"[CANDIDATE] {kind}: {cand['waypoints']} waypoints, {cand['relative_count']} relative to the measured TCP; {kind}.csv sha256 "
                       f"{self.cand_record['csv_sha256']}, relative_count.json sha256 {self.cand_record['relative_count_sha256']}, manifest.json sha256 "
                       f"{self.cand_record['manifest_sha256']} (copied to {folder}). The pinned {kind} skill: {self.mappings[kind]['waypoints']} waypoints, "
                       f"{self.mappings[kind]['relative_count']} relative (compared with, never run).")

    def establish_identity(self) -> None:
        """No model, no library, no reference folders (FrontierSession's opens Astra): only the identity basis experiment A records."""
        self.identity_basis = "none_no_policy_server"
        self.journal.write("frontier_skill_test_identity", identity_basis=self.identity_basis, model="none")

    def _write_sidecar(self, st: Any) -> None:
        """A's reset writes the trial record before it moves: here skill_test.json, written when the attempt ended."""
        st.sidecar_written = True

    def close(self) -> None:
        super().close()
        try:
            self._write_summary()
        except Exception as exc:  # noqa: BLE001 - the summary never breaks the close (A's run manifest follows it)
            self.journal.write("skill_test_summary_failed", error=repr(exc))
            self.term.show(f"[SKILL TEST] the summary was not written: {exc!r}")

    # -- menu -----------------------------------------------------------------------------------------
    def _next_start(self) -> str | None:
        offs = start_offsets(self.component)
        return next((n for n in STARTS if n in offs and n not in self.tried), None)

    def menu(self) -> str:
        while True:
            kind, G, reg = self.component, self.golden.get(self.component), GP.active_region(self.component)
            offs, nxt = start_offsets(kind), self._next_start()
            lines = [f"    {i}. {n:<6} " + (f"x {offs[n]['x']:+.1f} y {offs[n]['y']:+.1f} z {offs[n]['z']:+.1f} mm" + (" (run)" if n in self.tried else "")
                                             if n in offs else "not offered: outside the region") for i, n in enumerate(STARTS, 1)]
            a = self.term.ask(FA.choices(
                f"\n[SKILL TEST {kind} | candidate {self.cand_record['csv_sha256'][:12]} | {'G ' + G['id'] if G else 'no G yet'} | region "
                f"{reg['id'] or 'config'} | start {self.start.start_id}] Starts in G's frame (x along G's jaw axis, y across it, z up):\n" + "\n".join(lines),
                [("Enter", f"start {STARTS.index(nxt) + 1} ({nxt})" if nxt else "nothing: every offered start has run (1-7 runs one again)"),
                 ("1-7", "that start (again)"), ("g", "teach G (or reuse the G saved by an earlier run)"),
                 ("j", "joystick new start (R34 records it; L34 goes to the home, which becomes the start)"), ("0", "exit")]))
            if a is None:
                return "0"
            a = a.strip().lower()
            if a in ("", "g", "j", "0", *map(str, range(1, len(STARTS) + 1))):
                return a
            if a in ("q", "quit"):
                return "0"
            self.term.show("invalid choice: press Enter, 1-7, g, j or 0")

    def run(self) -> None:
        while True:
            choice = self.menu()
            self.journal.write("menu_choice", choice=choice)
            if choice == "0":
                return
            if choice == "g":
                self.teach()
            elif choice == "j":
                self.reposition()  # R34: the new start; L34: the home is the start; refused: the arm is untouched
            else:
                name = self._next_start() if choice == "" else STARTS[int(choice) - 1]
                if name is None:
                    self.term.show("[SKILL TEST] every offered start has run once in this launch: 1-7 runs one again.")
                else:
                    self.test_start(name)

    # -- one start ----------------------------------------------------------------------------------------
    def _refuse(self, name: str, why: str) -> None:
        self.journal.write("skill_test_refused", kind=self.component, start=name, why=why)
        self.term.show(f"[SKILL TEST] start {STARTS.index(name) + 1} ({name}) refused, nothing moved: {why}")

    def test_start(self, name: str) -> None:
        """One attempt from start ``name`` (STARTS). The checks, then (approved) the two legs, the before_ views, the candidate once, the
        return and A's reset, the after_ views and the operator's key. Refusals before the plan is complete are journalled only."""
        kind, n = self.component, STARTS.index(name) + 1
        G, vol, offs = self.golden.get(kind), FA.current_volume(self.live), start_offsets(kind)
        if G is None:
            return self._refuse(name, f"no G for {kind} yet (g = teach G)")
        if name not in offs:
            return self._refuse(name, "it lies outside the success region")
        if vol is None or vol.get("unreadable"):
            return self._refuse(name, "no explore volume is taught (v in frontier_approach)" if vol is None else f"the newest volume file {vol['path']} is unreadable")
        clearance = self._usable_clearance("skill test", vol)
        if clearance is False:
            return  # the operator answered 0 at the clearance question: nothing moved
        if clearance is None:
            return self._refuse(name, "no usable clearance height (c in frontier_approach)")
        check = self.verify_at_start(self.start, timeout_s=1.0)
        if not check["ok"]:
            raise A.Halt(f"arm is not at the session start {self.start.start_id} (joint error {check['joint_error_max_rad']:.4f} rad); refused, no motion")
        m0 = self._measure()
        if m0["tcp_pose"][2] < clearance["z"]:
            return self._refuse(name, f"the arm is at z {m0['tcp_pose'][2]:.4f} m, below the clearance height z {clearance['z']:.4f} m ({clearance['id']}): "
                                      "leg A starts at or above it (j = a joystick start above it)")
        e, reg = offs[name], GP.active_region(kind)
        volume = {**FA.capped_volume(vol, self.home_tcp[2] + FA.EXPLORE_CEILING_ABOVE_HOME_M), "keep_out": None}  # as a trial's volume
        bounds = {"floor_z": G["tcp_pose"][2] - FA.LIMITS["floor_below_G_m"], "floor_rule": FA.REFUSALS["floor"], "ceiling_z": volume["ceiling_z"],
                  "home_xy": self.home_tcp[:2], "home_tcp": self.home_tcp,
                  "volume": {k: volume[k] for k in ("id", "path", "outline_xy_m", "floor_z", "ceiling_z", "keep_out", "taught_ceiling_z", "corners") if k in volume}}
        target = offset_pose(G["tcp_pose"], e)
        above = [target[0], target[1], clearance["z"], *target[3:]]
        leg_a, why = leg(m0["tcp_pose"], above, bounds)
        if why:
            return self._refuse(name, f"leg A, from {self.start.start_id} to above the start: {why} (j = a joystick start nearer the part, turned like G)")
        _, why = leg(leg_a, target, bounds)
        if why:
            return self._refuse(name, f"leg B, down to the start: {why}")
        cand_t, pin_t = skill_targets(self.executor, kind, target), skill_targets(self.native, kind, target)
        cand_g, pin_g = ([int(w.gripper_pos) for w in ex._skills[kind]] for ex in (self.executor, self.native))  # noqa: SLF001 read-only
        problems = skill_problems(cand_t, pin_t, cand_g, pin_g, volume["outline_xy_m"], self.robot.limit_z(), self.home_tcp)
        trial = self._next_trial()
        tdir = self.writer.trial_dir(trial)
        if tdir.exists():
            raise A.Halt(f"trial directory already exists, refusing before any motion: {tdir}")
        tdir.mkdir(parents=True)
        st = self.state = A.TrialState(trial=trial, component=kind, start=self.start, start_class=self.start.class_for(kind))
        rec = self.ft = {
            "schema": SCHEMA, "eval_trial_id": trial.eval_trial_id, "run_id": self.writer.run_id, "config_id": self.config_id, "kind": kind,
            "candidate": self.cand_record, "golden": {k: G.get(k) for k in ("id", "tcp_pose", "gripper_raw", "measured_at", "reused_from_run")},
            "region": {k: reg[k] for k in ("source", "id", "shape", "bounds_mm")},
            "start": {"number": n, "name": name, "offset_mm": e, "region_z_lo_mm": reg["bounds_mm"]["z"][0], "low_start_mm": LOW_START_MM,
                      "frame": "G's: x along G's jaw axis seen from above, y across it, z up (golden_pose); G's orientation",
                      "target_tcp": target, "above_tcp": above},
            "session_start": self.start.to_dict(), "clearance": {"id": clearance["id"], "z": clearance["z"]}, "volume_id": vol["id"], "floor_z": bounds["floor_z"],
            "planned_skill": {"trigger": target, "candidate_targets": cand_t, "pinned_targets": pin_t, "candidate_gripper": cand_g, "pinned_gripper": pin_g,
                              "problems": problems, "compare": compare(cand_t, pin_t, cand_g, pin_g, target)},
            "legs": [], "skill": {"dispatched": False, "outcome": "not_dispatched", "native_grasp_drop_verification": S.NATIVE_VERIFICATION,
                                  "evidence": S.EVIDENCE}, "outcome": None}
        self.journal.write("skill_test_begin", trial=trial.eval_trial_id, kind=kind, start=name, offset_mm=e, golden_id=G["id"], start_id=self.start.start_id,
                           csv_sha256=self.cand_record["csv_sha256"], problems=problems)
        low = (f"; the low start is {LOW_START_MM:+.1f} mm, not the region's z lo {reg['bounds_mm']['z'][0]:+.1f} mm: the floor is G - 5 mm"
               if name == "z-" and reg["bounds_mm"]["z"][0] < LOW_START_MM else "")
        self.term.show(f"\n=== SKILL TEST {trial.eval_trial_id}: start {n} of 7 ({name}), the {kind}, G {G['id']}\n"
                       f"    offset from G: x {e['x']:+.1f} y {e['y']:+.1f} z {e['z']:+.1f} mm{low}\n"
                       f"    leg A: {math.dist(m0['tcp_pose'][:3], leg_a[:3]) * 1000:.0f} mm, one straight move from {self.start.start_id} to above the start at "
                       f"the clearance height z {clearance['z']:.4f} m ({clearance['id']}), turned to G's orientation; then the gripper to "
                       f"{GP.component_cfg(kind)['gripper_raw']}/255\n"
                       f"    leg B: {(clearance['z'] - target[2]) * 1000:.0f} mm straight down to the start, z {target[2]:.4f} m (the floor: z {bounds['floor_z']:.4f} m)\n"
                       "    s = stop (ends the attempt)   q / Ctrl+C = emergency stop")
        t0, self._returning = self.clock(), False  # _returning: A's reset began its move to the start (_move_to_start)
        reset = "not started"
        try:
            try:
                rec["outcome"] = self._attempt(rec, tdir, m0, leg_a, target, bounds)
            except KeyboardInterrupt:  # outside the executor's call (the legs, the settle): A's hard stop by the phase, as a trial
                delivered = self._hard_stop("Ctrl+C") if self.phase in A.HARD_STOP_PHASES else None
                rec["outcome"] = rec["outcome"] or "operator_ctrl_c"
                raise A.HardAbort(f"Ctrl+C: {A._stop_words(delivered)}, no reset") from None  # noqa: SLF001
            except Exception as exc:
                rec["outcome"], rec["error"] = rec["outcome"] or "fault", repr(exc)
                raise
            finally:
                self._keys.close()
                rec["wall_time_s"] = self.clock() - t0
                A.write_json(tdir / RECORD_NAME, rec, exclusive=True)
                self.saved_trials.append(trial.eval_trial_id)
                self.journal.write("skill_test_end", trial=trial.eval_trial_id, start=name, outcome=rec["outcome"], skill_outcome=rec["skill"]["outcome"],
                                   dispatched=rec["skill"]["dispatched"], executor_return=rec["skill"].get("executor_return"), error=rec.get("error"))
            self.phase = "idle"
            if not any(x.get("executed") for x in rec["legs"]):
                return  # nothing moved: no return
            st.settle = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
            if not st.settle["ok"]:
                self.journal.write("skill_test_not_settled", trial=trial.eval_trial_id, outcome=rec["outcome"], settle=st.settle)
                raise A.Halt(f"the arm did not settle after the attempt ({st.settle.get('reason')}): no return question, no reset; the arm stays where it is")
            if not A.enter_or_cancel(self.term, FA.choices(f"[{rec['outcome']}] The arm stays where the attempt ended until you choose.", [
                    ("Enter", f"return to the start {self.start.start_id} (A's reset: {self.lift_words()}, then the joint move)"), ("0", "stay here and halt (no reset)")])):
                self.journal.write("skill_test_reset_declined", trial=trial.eval_trial_id, outcome=rec["outcome"])
                raise A.Halt("operator chose to stay after the attempt (or input closed): no reset; the arm stays where the attempt ended")
            self._reset_after_saved_trial()  # A's: the record first (_write_sidecar: already on disk), then the reset to the session start
            reset = "completed"
        except A.HardAbort:
            raise
        except A.Halt:
            if rec["skill"]["dispatched"]:  # the views and your key where the arm stands, then the halt
                self._outcome(rec, tdir, "started" if self._returning else reset)
            raise
        if rec["skill"]["dispatched"]:
            self._outcome(rec, tdir, reset)

    def _move_to_start(self) -> Any:
        """A's move to the session start, marked for the outcome's "arm" (a reset that began to move and did not complete)."""
        self._returning = True
        return super()._move_to_start()

    def _attempt(self, rec: dict[str, Any], tdir: Path, m0: dict[str, Any], leg_a: list[float], target: list[float], bounds: dict[str, Any]) -> str:
        """The approvals, the legs, the before_ views and the candidate. Returns where the attempt ended ("skill" once it was called)."""
        st, kind = rec["start"], rec["kind"]
        if rec["planned_skill"]["problems"]:
            self.term.show("[SKILL TEST] refused, nothing moved: the candidate from this start breaks the comparison with the pinned skill:\n    "
                           + "\n    ".join(rec["planned_skill"]["problems"]))
            return "refused_by_skill_problems"
        self._enter_keys()
        a = self._approve(f"leg A to start {st['number']} ({st['name']}: x {st['offset_mm']['x']:+.1f} y {st['offset_mm']['y']:+.1f} mm from G, "
                          f"depth z {st['offset_mm']['z']:+.1f} mm)")
        if a == "n":
            return "operator_veto_leg_a"
        if a == "q":
            rec["outcome"] = "operator_abort"
            raise A.Halt("operator q at the approval: the arm is stationary (no stop stack needed); no reset")
        auto = a == "a"  # a: leg B without asking; the skill is always asked
        la = {"observation_id": "leg_a", "measured": m0, "target_tcp_base": leg_a}
        rec["legs"].append(la)
        if self._move(rec, la, np.asarray(leg_a)):
            return "operator_stop_leg_a"
        if la["arrival"]["ended"] == "timeout":
            return self._motion_fault(rec, la)
        m1 = rec["gripper"] = GP.gripper_to_taught(self)
        leg_b, why = leg(m1["tcp_pose"], target, bounds)  # the move sent is checked from the pose measured before it, as a trial's
        if why:
            self.term.show(f"[SKILL TEST] leg B refused from the measured pose, not executed: {why}")
            rec["refused_leg_b"] = why
            return "refused_leg_b"
        if not auto:
            a = self._approve(f"leg B, {(m1['tcp_pose'][2] - target[2]) * 1000:.0f} mm straight down to start {st['number']} ({st['name']}, depth z "
                              f"{st['offset_mm']['z']:+.1f} mm from G)")
            if a == "n":
                return "operator_veto_leg_b"
            if a == "q":
                rec["outcome"] = "operator_abort"
                raise A.Halt("operator q at the approval: the arm is stationary (no stop stack needed); no reset")
        lb = {"observation_id": "leg_b", "measured": m1, "target_tcp_base": leg_b}
        rec["legs"].append(lb)
        if self._move(rec, lb, np.asarray(leg_b)):
            return "operator_stop_leg_b"
        if lb["arrival"]["ended"] == "timeout":
            return self._motion_fault(rec, lb)
        rec["at_start_vs_G"] = GP.error_vs_golden(rec["golden"]["tcp_pose"], lb["measured_after"]["tcp_pose"])
        rec["before_views"] = self._capture(tdir, "before_", self._settled_at)
        self.term.show("[SKILL] the settings that still act: " + "; ".join(self._settings_words(kind)) + ". The skill is always approved on its own.")
        self.term.show(compare_words(rec["planned_skill"]["compare"]))
        a = self._approve(f"the candidate {kind} skill ONCE from here ({rec['candidate']['waypoints']} waypoints, {rec['candidate']['relative_count']} relative)")
        if a == "n":
            return "operator_veto_skill"
        if a == "q":
            rec["outcome"] = "operator_abort"
            raise A.Halt("operator q at the approval of the skill: the arm is stationary (no stop stack needed); no reset")
        rec["outcome"] = "skill"
        self._run_candidate(rec)
        return "skill"

    def _settings_words(self, kind: str) -> list[str]:
        """The candidate executor's settings that still act on the run (its grasp check is disabled)."""
        ex = self.executor
        cfg, wps, rc = ex._exec_configs.get(kind, ex._default_exec_config), ex._skills[kind], ex._relative_counts[kind]  # noqa: SLF001
        starts = [seg.start_idx for seg in sys.modules[type(ex).__module__]._segment_by_gripper(wps)]  # noqa: SLF001
        marked = [i for i, w in enumerate(wps) if w.is_verification]
        words = [f"moveL {ex._move_speed} m/s, accel {ex._move_accel} m/s^2, blend {cfg.get('blend_radius_m')} m, grasp settle {cfg.get('grasp_settle_s')} s",  # noqa: SLF001
                 f"verify_at_wp_idx {cfg.get('verify_at_wp_idx')}: " + (f"the path is split after waypoint {marked}" if marked else "marks no waypoint of the candidate"),
                 f"segments (gripper value, split) start at waypoints {starts}"]
        if cfg.get("first_seg_slow_n_wps"):
            words.append(f"the first {cfg['first_seg_slow_n_wps']} waypoints at {cfg.get('first_seg_slow_speed_mps')} m/s")
        if cfg.get("first_absolute_use_movej"):  # the executor resets the wrist before waypoint rc in every segment but the first, blended one
            first_end = starts[1] if len(starts) > 1 else len(wps)
            words.append(f"the wrist reset (a joint move of joint 5 to HOME's) before waypoint {rc}, the candidate's first absolute one: "
                         + ("it runs" if first_end <= rc < len(wps) else "it does NOT run (" + ("no absolute waypoint" if rc >= len(wps) else
                                                                                               f"waypoint {rc} lies in the first, blended segment") + ")"))
        return words

    def _run_candidate(self, rec: dict[str, Any]) -> None:
        """frontier_then_skill's skill call (129-196), with the candidate's executor and the record's ``skill`` block."""
        kind, tid, ex, out = rec["kind"], rec["eval_trial_id"], self.executor, rec["skill"]
        m = out["trigger_state_measured"] = self._measure()
        trigger = [float(x) for x in m["tcp_pose"]]
        self.journal.write("skill_test_skill_begin", trial=tid, kind=kind, trigger_tcp=trigger, csv_sha256=rec["candidate"]["csv_sha256"])
        self._keys.close()
        self.term.show(f"\n=== CANDIDATE SKILL, {tid}\n    candidate {kind} CSV skill ONCE ({rec['candidate']['waypoints']} waypoints, "
                       f"{rec['candidate']['relative_count']} relative to the measured TCP), from where the gripper stands.\n"
                       "    s = stop the skill   q / Ctrl+C = emergency abort")
        self._enter_keys()  # A's key mode with an entry flush: only a key pressed after the header counts
        ev = self._ev
        if ev.is_set():  # the last check after the header, right before the native call (closed input reads as s)
            out["outcome"], rec["outcome"] = f"cancelled_before_dispatch_{ev.key}", "cancelled_before_dispatch"
            raise A.Halt(f"{ev.key!r} before the candidate {kind} skill was dispatched: no skill; the arm stays at the start; no reset")
        out.update(dispatched=True, trigger_tcp_measured=trigger, dispatched_at=self.clock())
        self.tried.add(rec["start"]["name"])
        self.phase = "skill"
        try:
            with S.donor_cwd(self.donor.root):
                completed, info = ex.execute(kind, trigger_tcp_raw=np.asarray(trigger, dtype=float), interrupt_event=ev)
        except KeyboardInterrupt:
            out["outcome"] = "operator_ctrl_c_during_skill"
            delivered = self._hard_stop("Ctrl+C")
            raise A.HardAbort(f"Ctrl+C during the candidate skill: {A._stop_words(delivered)}, no reset") from None  # noqa: SLF001
        except A.Halt:  # the robot guard (a moveL above the cable height was not sent)
            out["outcome"] = "halt_during_skill"
            raise
        except Exception as exc:  # noqa: BLE001
            out["outcome"], out["error"] = "fault_during_skill", repr(exc)
            delivered = self._hard_stop(f"fault during the candidate {kind} skill")
            raise A.Halt(f"fault during the candidate {kind} skill: {exc!r}; {A._stop_words(delivered)}, no reset") from exc  # noqa: SLF001
        out["executor_return"] = {"completed": bool(completed), "grasp_info": dict(info or {}), "stop_key": ev.key}
        if ev.key == "q":
            out["outcome"] = "operator_q_during_skill"
            self._shim()._full_stop()  # noqa: SLF001 - after the executor's own stopL: the donor q stack, same client, same thread
            raise A.HardAbort("operator q during the skill: executor stop (stopL) then the donor full stop stack on the existing client "
                              "(delivery not confirmed; verify the arm); no reset")
        out["outcome"] = (TS.COMPLETED if completed else f"executor_stopped_by_operator_{'s' if ev.key == 's' else 'input_closed'}" if ev.key
                          else "executor_returned_incomplete")
        settle = out["post_skill_settle"] = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        if settle["ok"]:
            self.phase, self._settled_at = "stopped", self.clock()
        ev.latch.poll()  # keys typed after the executor's last read (the last waypoint, the settle): kept, as in experiment_a_skill
        late = ev.latch.cancel if ev.latch.cancel != ev.key else None
        if late is not None:
            out["post_skill_stop_key"] = late
            self.journal.write("skill_test_late_stop_key", trial=tid, key=late, settled=settle["ok"])
            if late == "q" and not settle["ok"]:
                self._shim()._full_stop()  # noqa: SLF001
                raise A.HardAbort("operator q after the skill returned with the arm not settled: donor full stop stack on the existing client "
                                  "(delivery not confirmed; verify the arm); no reset")
            raise A.Halt(f"operator {late!r} after the candidate {kind} skill returned ({out['outcome']}): the arm stays where it stopped; no return")
        if not (completed and settle["ok"]):
            raise A.Halt(f"the candidate {kind} skill ended as {out['outcome']}{'' if settle['ok'] else ' and the arm did not settle'}: the arm stays "
                         "where it stopped (inspect the arm and the part); no return")
        out["final_measured"] = self._measure()
        self.term.show("[SKILL] the executor returned COMPLETED (software only: native grasp/drop verification is disabled, check the part yourself); "
                       "the arm is settled.")

    def _outcome(self, rec: dict[str, Any], tdir: Path, reset: str) -> None:
        """After a dispatched skill: the after_ views where the arm is now, the operator's key and an optional note. Nothing moves.
        ``reset``: A's return "completed", "started" (it began to move and did not complete) or "not started". skill_test_outcome.json
        is written once, also when the views or the key end the session."""
        st = rec["start"]
        prompt = OUTCOME_PROMPT.format(n=st["number"], name=st["name"], kind=rec["kind"])
        out = {"schema": OUTCOME_SCHEMA, "eval_trial_id": rec["eval_trial_id"], "kind": rec["kind"], "csv_sha256": rec["candidate"]["csv_sha256"],
               "start": {k: st[k] for k in ("number", "name", "offset_mm")}, "skill_outcome": rec["skill"]["outcome"],
               "reset": reset, "arm": ARM_WORDS[reset], "views": None, "key": None,
               "removed": None, "sorted": None, "note": None, "input_closed": False, "interrupted": True, "operator_prompt": prompt}
        a = None
        try:
            settle = out["settle"] = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
            if settle["ok"]:
                self._settled_at = self.clock()
            out["views"] = self._capture(tdir, "after_", self._settled_at if settle["ok"] else self.clock())
            while True:
                a = self.term.ask(prompt)
                if a is None or a.strip() in TS.RESULT_KEYS:
                    break
                self.term.show("an answer is needed: press 1, 2 or 3")
            if a is not None:
                out["key"] = a.strip()
                out["removed"], out["sorted"] = TS.RESULT_KEYS[out["key"]]
                out["note"] = (self.term.ask("Note (one line, optional; Enter = none): ") or "").strip() or None
            out["input_closed"], out["interrupted"] = a is None, False
        finally:
            out["time"] = self.clock()
            A.write_json(tdir / OUTCOME_NAME, out, exclusive=True)
            self.journal.write("skill_test_outcome", trial=rec["eval_trial_id"], key=out["key"], removed=out["removed"], sorted=out["sorted"],
                               note=out["note"], reset=reset, interrupted=out["interrupted"])
        if a is None:
            raise A.Halt(f"input closed at the outcome of {rec['eval_trial_id']}: the session ends")

    def _write_summary(self) -> None:
        """Every attempt of this candidate (the sha256 of its CSV AND of its relative_count.json) in the runs of this launch's mode under
        the output root, with the operator's key. A record or outcome file that cannot be read or lacks a key is listed under "unreadable"
        (path, error) and skipped."""
        kind, mode, rows, unreadable = self.candidate["kind"], "live" if self.live else "sim", [], []
        sha = (self.cand_record["csv_sha256"], self.cand_record["relative_count_sha256"])
        for p in sorted(self.run_dir.parent.glob(f"run_*/{MODEL_ID}/*/{kind}/trial_*/{RECORD_NAME}")):
            try:
                rec, meta = json.loads(p.read_text()), p.parents[4] / "experiment_a" / "session_meta.json"
                if (rec["candidate"]["csv_sha256"], rec["candidate"]["relative_count_sha256"]) != sha or not meta.is_file() or json.loads(meta.read_text()).get("mode") != mode:
                    continue
                o = p.with_name(OUTCOME_NAME)
                rows.append({"run_id": rec["run_id"], "eval_trial_id": rec["eval_trial_id"], "record": str(p), "start": rec["start"],
                             "outcome": rec["outcome"], "skill_outcome": rec["skill"]["outcome"], "problems": rec["planned_skill"]["problems"],
                             "operator": json.loads(o.read_text()) if o.is_file() else None})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                unreadable.append({"path": str(p), "error": repr(exc)})
        A.write_json(self.run_dir / SUMMARY_NAME, {"schema": SUMMARY_SCHEMA, "kind": kind, "csv_sha256": sha[0], "relative_count_sha256": sha[1], "mode": mode,
                                                   "output_root": str(self.run_dir.parent), "attempts": rows, "unreadable": unreadable,
                                                   "written_at": self.clock()}, exclusive=True)


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _seam(session_cls: type, kind: str):
    """frontier_then_skill's seam (the session class, experiment A's hard-stop phases plus "skill", the sim robot that answers the
    executor) plus experiment A's component prompt answered with ``kind``, for one ``frontier_approach.main`` call."""
    saved = A.prompt_component
    A.prompt_component = lambda term, names, **kw: kind
    try:
        with TS._seam(session_cls):  # noqa: SLF001
            yield
    finally:
        A.prompt_component = saved


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    """frontier_approach's main with this session. ``injected`` = frontier_approach's and experiment A's test seams."""
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)  # this entry's options; everything else goes to frontier_approach's parser
    own.add_argument("--kind", required=True, choices=tuple(GP.REGION_SHAPES), help="the kind of the candidate and of the part tested")
    own.add_argument("--candidate", required=True, type=Path, help="the candidate's folder <kind>/ (manifest.json, <kind>.csv, relative_count.json)")
    mine, argv = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    given = [o for o in REFUSED_OPTIONS if any(a == o or a.startswith(o + "=") for a in argv)]
    if given:
        print(f"REFUSED: {', '.join(given)}: frontier_approach's option(s), which write and exit or mean nothing in the skill test (no model, "
              "library, scoring, core, level, decisions, automatic run or no-G trials)", file=sys.stderr)
        return A.EXIT_REFUSED
    argv = [x for a in argv for x in (("--run-id", a.split("=", 1)[1]) if a.startswith("--run-id=") else (a,))]  # frontier_approach looks for "--run-id"
    rest = FA.build_parser().parse_known_args(argv)[1]  # experiment A's own options (the donor root among them)
    donor_root = Path(A.build_parser().parse_known_args(rest)[0].donor_root).resolve()
    try:
        cand = load_candidate(mine.candidate, mine.kind)
        assets = S.authenticate_skill_assets(donor_root)
    except A.Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return A.EXIT_REFUSED
    if "--run-id" not in argv:
        argv += ["--run-id", time.strftime("skilltest_%Y%m%d_%H%M%S", time.localtime(injected.get("clock", time.time)()))]
    cls = type("FrontierSkillTestSession", (SkillTestSession,), {"assets": assets, "candidate": cand})
    with _seam(cls, mine.kind):
        return FA.main(argv, **injected)


if __name__ == "__main__":
    sys.exit(main())
