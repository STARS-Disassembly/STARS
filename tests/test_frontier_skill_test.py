"""A candidate skill from offset starts: the REAL new entry over the unchanged frontier_approach, frontier_then_skill and
experiment_a_skill, the real donor executor and pinned CSV files (read only), an inert robot and NO model (the factory fails the test
if it is called). The candidate is a copy of the pinned cpu_fan CSV, written under the test's tmp folder. No network, GPU or device."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import experiment_a as A
from frontier_disassembly import experiment_a_skill as S
from frontier_disassembly import frontier_approach as F
from frontier_disassembly import frontier_skill_test as K
from frontier_disassembly import frontier_then_skill as TS
from frontier_disassembly import golden_pose as GP
from frontier_disassembly.experiment_b_approach import offset_pose
import test_frontier_approach as T
from test_frontier_approach import donor_root_default, isolate_donor_imports, no_taught_regions, vertical_sim_home  # noqa: F401 - autouse fixtures

pytestmark = T.pytestmark
DONOR = T.DONOR
if not DONOR.is_dir():
    pytest.skip("donor tree not present", allow_module_level=True)
G = [-0.0686, -0.3927, 0.1166, math.pi, 0.0, 0.0]  # where the pinned cpu_fan demonstration starts (its first waypoint, rounded)
START = [G[0] + 0.02, G[1] - 0.01, G[2] + 0.06, *G[3:]]  # above the clearance height
CLEAR_Z = 0.15
BIG = [[-0.30, -0.62], [0.32, -0.62], [0.32, -0.18], [-0.30, -0.18]]  # holds the pinned cpu_fan skill and its drop place
TRIANGLE = [[-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0]]  # a prism's outline (mm): the faces x+ and y+ lie outside it
SCRIPT = ["g", "", "", "", "", "", "", "1", "a note", "0"]  # teach G (then the start); Enter = start 1; clearance; leg A; leg B; skill; return; key; note; exit
KINDS = ("cpu_fan", "ram", "connector", "graphic_card", "cpu")
SKILLS = Path(__file__).resolve().parents[1] / "skills"  # <kind>.csv and relative_counts.json: the five skills of this repository


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pinned_rows(kind="cpu_fan"):
    lines = (DONOR / "configs" / "skills" / f"{kind}.csv").read_text().splitlines()
    return lines[0], [line.split(",") for line in lines[1:]]


def write_candidate(root, kind="cpu_fan", rows=None, rc=4, manifest=None, folder_name=None):
    """A candidate folder <kind>/: <kind>.csv, relative_count.json and manifest.json with their sha256."""
    header, pinned = pinned_rows(kind)
    folder = root / (folder_name or kind)
    folder.mkdir(parents=True)
    text = (header + "\n" + "\n".join(",".join(r) for r in (pinned if rows is None else rows)) + "\n").encode()
    rcb = json.dumps({kind: rc}).encode()
    (folder / f"{kind}.csv").write_bytes(text)
    (folder / "relative_count.json").write_bytes(rcb)
    (folder / "manifest.json").write_text(json.dumps({"kind": kind, "files": {f"{kind}.csv": sha(text), "relative_count.json": sha(rcb)}, **(manifest or {})}))
    return folder


def repo_candidate(root, kind):
    """The skill of this repository for ``kind`` as a candidate folder, in the form that rsi.demo_skill writes."""
    folder = root / kind
    folder.mkdir()
    files = {f"{kind}.csv": (SKILLS / f"{kind}.csv").read_bytes(),
             "relative_count.json": (json.dumps({kind: json.loads((SKILLS / "relative_counts.json").read_text())[kind]}, indent=1) + "\n").encode()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps({"kind": kind, "files": {name: sha(data) for name, data in files.items()}}, indent=1) + "\n")
    return folder


def with_z(rows, idx, dz):
    out = [list(r) for r in rows]
    out[idx][9] = repr(float(out[idx][9]) + dz)
    return out


def write_world(volume=True, clearance=True, outline=BIG, floor=0.06, clear_z=CLEAR_Z):
    if volume:
        T.write_volume(outline_xy_m=outline, floor_z=floor, ceiling_z=0.40, keep_out=None,
                       corners=[{"tcp_pose": [x, y, z, *G[3:]]} for x, y in outline for z in (floor, 0.40)])
    if clearance:
        T.write_clearance(clear_z)


class ReturningSimRobot(A.SimRobot):
    """A joint move to the joints of a recorded pose (HOME at launch, each R34) brings the TCP back to that pose, as on the real arm (A's
    sim arm leaves the TCP where the skill ended); a linear move changes the joints (else the donor's "already at the start" skip would
    hide the return)."""

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False):
        super().move_linear(pose, speed, accel, asynchronous)
        self.q = self.q + 0.01

    def move_joints(self, joints, speed=0.5, accel=0.3):
        super().move_joints(joints, speed, accel)
        at = self.__dict__.setdefault("poses_at", {})
        key = tuple(np.round(np.asarray(joints, dtype=float)[:6], 6))
        if not at:
            at[key] = self.tcp.copy()  # the launch's own move to HOME
        elif key in at:
            self.tcp = at[key].copy()


class Placing(T.PlacingJoystick):
    """T.PlacingJoystick (displaced joints) that records each R34 pose for ReturningSimRobot."""

    def _poll_once(self):
        ev = super()._poll_once()
        if ev and ev[0] == "finish_recording":
            r = self.sink["robot"]
            r.__dict__.setdefault("poses_at", {})[tuple(np.round(r.q, 6))] = r.tcp.copy()
        return ev


@pytest.fixture(autouse=True)
def returning_arm(monkeypatch):
    monkeypatch.setattr(A, "SimRobot", ReturningSimRobot)


def no_model(*a, **kw):
    pytest.fail("the skill test opened a model")


def run(tmp_path, answers, cand=None, *extra, term=None, poses=(G, START), on_call=None, run_id="r1", kind="cpu_fan", run_id_with_equals=False):
    sink, term = {}, term or T.Term(answers)
    cand = cand or write_candidate(tmp_path / "cand")
    argv = ["--kind", kind, "--candidate", str(cand), "--output-root", str(tmp_path / "out"),
            *([f"--run-id={run_id}"] if run_id_with_equals else ["--run-id", run_id]), "--profile-receipt",
            str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4", "--sim", *extra]
    code = K.main(argv, terminal=term, sim_sink=sink, sim_overrides={"fast": True, "on_call": on_call}, sleep=lambda s: None, astra_factory=no_model,
                  joystick_factory=lambda: sink.setdefault("joystick", Placing(sink, poses, True)))
    return code, sink, term, tmp_path / "out" / f"run_{run_id}"


def tdir(run_dir, idx=0, kind="cpu_fan"):
    return run_dir / K.MODEL_ID / "adhoc" / kind / f"trial_{idx:03d}"


def record(run_dir, idx=0):
    return json.loads((tdir(run_dir, idx) / K.RECORD_NAME).read_text())


def spy_execute(monkeypatch, result=None):
    """Every call of the candidate executor's execute (after experiment_a_skill disabled its verification); ``result`` replaces the run."""
    calls, disable = [], S.disable_native_verification

    def wrapped(executor):
        disable(executor)
        private = executor.execute

        def execute(name, **kw):
            calls.append({"name": name, "trigger": [float(x) for x in kw["trigger_tcp_raw"]], "private_copy": private.__func__ is not type(executor).execute,
                          "segmenter": private.__func__.__globals__["_segment_by_gripper"].__name__})
            return result if result is not None else private(name, **kw)
        executor.execute = execute
    monkeypatch.setattr(S, "disable_native_verification", wrapped)
    return calls


def moved(sink):
    """The robot's Cartesian moves after the launch's own lift to HOME."""
    return [(n, kw) for n, kw in sink["robot"].calls if n in ("move_linear", "move_linear_path")][1:]


def events(run_dir):
    return [e["event"] for e in T.journal(run_dir)]


def in_leg(box, leg, key=None, raised=None):
    """on_call hook: during leg ``leg`` (1 = A, 2 = B; the moveL sent in key mode) ``key`` is pressed or ``raised`` is raised."""
    seen = []

    def hook(name, kw):
        if name == "move_linear" and box["term"]._phase is not None:
            seen.append(name)
            if len(seen) == leg:
                if raised:
                    raise raised("during the leg")
                box["term"].pending.append(key)
    return hook


class KeysDuringTheSkill(T.Term):
    """T.Term that answers ``key`` at the ``at``-th read of the keys after the candidate's header (read 1 = the entry's own check right
    before the native call; the later reads are the executor's polling of its interrupt event)."""

    def __init__(self, answers, key, at, **kw):
        super().__init__(answers, **kw)
        self.key, self.at, self.reads = key, at, None

    def show(self, text):
        if "=== CANDIDATE SKILL" in text:
            self.reads = 0
        return super().show(text)

    def drain_keys(self):
        out = super().drain_keys()
        if self.reads is not None and self._phase is not None:
            self.reads += 1
            if self.reads == self.at:
                return [*out, self.key]
        return out


# -- the candidate at launch --------------------------------------------------------------------------------


def test_a_candidate_that_fails_its_manifest_kind_or_rows_is_refused_before_anything_is_written(tmp_path, capsys):
    header, rows = pinned_rows()
    short = [list(r) for r in rows]
    short[2] = short[2][:13]
    bad_number = [list(r) for r in rows]
    bad_number[1][9] = "high"
    cases = {"sha": (write_candidate(tmp_path / "sha", manifest={"files": {"cpu_fan.csv": "0" * 64}}), "is not the manifest's"),
             "folder": (write_candidate(tmp_path / "folder", folder_name="cpu_fan_v2"), "the folder's name is not the kind"),
             "manifest_kind": (write_candidate(tmp_path / "mkind", manifest={"kind": "ram"}), "manifest.json names the kind 'ram'"),
             "short_row": (write_candidate(tmp_path / "short", rows=short), "line(s) 4: fewer than 14 columns"),
             "not_a_number": (write_candidate(tmp_path / "nan", rows=bad_number), "line(s) 3: fewer than 14 columns or not a number"),
             "count": (write_candidate(tmp_path / "count", rc=9), "relative_count.json: 9 is not a count from 1 to the 8 rows")}
    for name, (folder, words) in cases.items():
        code = run(tmp_path / name, [], folder)[0]
        err = capsys.readouterr().err
        assert code == A.EXIT_REFUSED and "REFUSED: --candidate" in err and words in err, (name, err)
        assert not (tmp_path / name / "out").exists()
    code = run(tmp_path / "other_kind", [], write_candidate(tmp_path / "rk"), kind="ram")[0]  # the folder is cpu_fan's, the launch says ram
    assert code == A.EXIT_REFUSED and not (tmp_path / "other_kind" / "out").exists()


def test_the_real_candidate_format_loads(tmp_path):
    folder = write_candidate(tmp_path, rc=3, manifest={"model": "gpt-6.3-astra", "attempt": 1})
    cand = K.load_candidate(folder, "cpu_fan")
    assert (cand["waypoints"], cand["relative_count"], cand["manifest"]["attempt"]) == (8, 3, 1)
    assert cand["sha256"]["cpu_fan.csv"] == sha((folder / "cpu_fan.csv").read_bytes())


# -- the starts ------------------------------------------------------------------------------------------------


def test_the_seven_starts_are_the_regions_centre_and_face_centres_in_Gs_frame_at_a_30_degree_yaw():
    offs = K.start_offsets("connector")  # config region x -4..4, y -7..7, z 0..5
    assert list(offs) == list(K.STARTS)
    assert offs == {"centre": {"x": 0.0, "y": 0.0, "z": 2.5}, "x-": {"x": -4.0, "y": 0.0, "z": 2.5}, "x+": {"x": 4.0, "y": 0.0, "z": 2.5},
                    "y-": {"x": 0.0, "y": -7.0, "z": 2.5}, "y+": {"x": 0.0, "y": 7.0, "z": 2.5}, "z-": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "z+": {"x": 0.0, "y": 0.0, "z": 5.0}}
    for e in offs.values():
        pose = offset_pose(T.G, e)  # T.G is turned 30 degrees about the vertical
        err = GP.error_vs_golden(T.G, pose)
        assert np.allclose([err["dx_mm"], err["dy_mm"], err["dz_mm"]], [e["x"], e["y"], e["z"]], atol=1e-6) and abs(err["yaw_deg"]) < 1e-9 and err["tilt_deg"] < 1e-6
    x = offset_pose(T.G, offs["x+"])  # x is G's jaw axis seen from above: 30 degrees from base x
    assert np.allclose(np.subtract(x[:2], T.G[:2]) * 1000.0, [4.0 * math.cos(math.radians(30)), 4.0 * math.sin(math.radians(30))], atol=1e-6)


def test_ram_and_graphic_card_start_low_at_the_trials_floor_and_pass_its_check(tmp_path):
    vol = {"id": "v", "outline_xy_m": BIG, "floor_z": 0.06, "ceiling_z": 0.35, "keep_out": None, "corners": [{"tcp_pose": [x, y, z, 0, 0, 0]} for x, y in BIG for z in (0.06, 0.40)]}
    for kind, z_lo in (("ram", -11.0), ("graphic_card", -6.0), ("cpu_fan", -2.7)):
        T.taught(kind, shape="box", bounds_mm={"x": [-2.0, 2.0], "y": [-5.0, 5.0], "z": [z_lo, -z_lo]})
        e = K.start_offsets(kind)["z-"]
        assert e == {"x": 0.0, "y": 0.0, "z": max(z_lo, -4.9)} and K.LOW_START_MM == pytest.approx(-4.9)
        target = offset_pose(G, e)
        bounds = {"floor_z": G[2] - F.LIMITS["floor_below_G_m"], "floor_rule": F.REFUSALS["floor"], "ceiling_z": 0.35, "home_xy": [-0.14, -0.43],
                  "home_tcp": [-0.14, -0.43, 0.30, math.pi, 0.0, 0.0], "volume": vol}
        for dz in (-1e-5, 0.0, 1e-5):  # the measured pose above the start differs by micrometres
            got, why = K.leg([target[0], target[1], CLEAR_Z + dz, *G[3:]], target, bounds)
            assert why is None and got[2] >= bounds["floor_z"] and abs(got[2] - target[2]) < 1e-5, (kind, dz, why)
        assert K.leg([target[0], target[1], CLEAR_Z, *G[3:]], offset_pose(G, {**e, "z": -5.5}), bounds)[1] == F.REFUSALS["floor"]  # the floor holds


def test_a_prisms_face_centres_outside_its_outline_are_not_offered():
    T.taught("cpu", shape="prism", outline_mm=TRIANGLE, bounds_mm={"x": [-5.0, 5.0], "y": [-5.0, 5.0], "z": [0.0, 1.0]})
    assert list(K.start_offsets("cpu")) == ["centre", "x-", "y-", "z-", "z+"]


# -- the candidate's targets against the pinned skill ------------------------------------------------------------


HOME = [-0.14, -0.43, 0.30, math.pi, 0.0, 0.0]
WIDE = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
PATH = [[-0.07, -0.39, 0.12, math.pi, 0, 0], [-0.07, -0.39, 0.31, math.pi, 0, 0], [0.20, -0.25, 0.31, math.pi, 0, 0], [0.20, -0.27, 0.10, math.pi, 0, 0],
        [0.20, -0.27, 0.25, math.pi, 0, 0]]  # grasp, lift, transport, put down, rise
GRIPS = [76, 230, 230, 230, 3]  # let go at waypoint 3 (the command 3 is sent there, before the rise)


def native():
    return S.build_native_executor(A.load_donor(DONOR), None, None)


def pinned(kind, dz_mm=-30.0, ex=None):
    """The pinned skill's targets and gripper commands from its own first waypoint moved by ``dz_mm`` (the live boards lie about 30 mm
    lower than in the demonstrations)."""
    ex = ex or native()
    wps = ex._skills[kind]
    return K.skill_targets(ex, kind, offset_pose(list(wps[0].tcp_pose), {"x": 0.0, "y": 0.0, "z": dz_mm})), [int(w.gripper_pos) for w in wps]


def problems(cand, cand_grips, pin, pin_grips, outline=WIDE, guard=0.5, home=HOME):
    return K.skill_problems(cand, pin, cand_grips, pin_grips, outline, guard, home)


def rules(found):
    return sorted({p[:3] for p in found})


def test_every_pinned_skill_passes_against_itself_from_its_demonstration_and_from_a_lower_offset_start():
    ex = native()
    for kind in KINDS:
        for dz in (0.0, -30.0):
            pin, pg = pinned(kind, dz, ex)
            assert problems(pin, pg, pin, pg) == [], (kind, dz)


def test_a_low_drag_split_into_legs_under_150_mm_leaves_the_corridor():
    pin, pg = pinned("ram")
    g, drop = pin[1], pin[4]
    u = np.subtract(drop[:2], g[:2]) / np.linalg.norm(np.subtract(drop[:2], g[:2]))
    drag = [pin[0], g, [g[0] + u[0] * 0.149, g[1] + u[1] * 0.149, g[2], *g[3:]], [drop[0], drop[1], g[2], *g[3:]], *pin[5:]]  # no lift
    assert all(math.dist(a[:2], b[:2]) < 0.150 for a, b in zip(drag, drag[1:]))  # a rule on the transport height would let it through
    found = problems(drag, [*pg[:4], *pg[5:]], pin, pg)
    assert rules(found) == ["(a)"] and found[0].startswith("(a) waypoints 1 to 2: ") and "below the pinned skill's lowest point within 20 mm" in found[0]


@pytest.mark.parametrize("kind, idx", [("cpu_fan", (5, 6)), ("ram", (5, 6)), ("connector", (5, 6)), ("graphic_card", (11, 12)), ("cpu", (23, 24))])
def test_a_release_put_lower_than_the_pinned_one_is_refused_though_above_its_lowest_point(kind, idx):
    pin, pg = pinned(kind)
    low = min(p[2] for p in pin) - 0.0029  # a rule on one global minimum would let it through
    deeper = [[*p[:2], low, *p[3:]] if i in idx else list(p) for i, p in enumerate(pin)]
    assert pin[idx[0]][2] - low > 0.008  # 8 to 26 mm lower than the pinned release (board 30 mm lower than in the demonstration)
    found = problems(deeper, pg, pin, pg)
    assert "(a)" in rules(found) and any(f"waypoints {idx[0] - 1} to {idx[0]}: " in p for p in found), found


def test_a_drag_beside_the_pinned_path_is_refused():
    pin, pg = pinned("cpu_fan")
    g = pin[1]
    side = [g[0], g[1] + 0.140, g[2], *g[3:]]
    found = problems([pin[0], g, side, [side[0], side[1], pin[3][2], *g[3:]], *pin[4:]], [pg[0], pg[1], pg[1], pg[1], *pg[4:]], pin, pg)
    assert rules(found) == ["(a)"] and "mm sideways from the pinned skill's path (at most 20)" in found[0]


def test_the_gripper_must_let_go_where_the_pinned_skill_does_and_be_open_at_the_end():
    pin, pg = pinned("ram")  # [165, 231, 231, 231, 231, 231, 3, 3]: lets go at waypoint 5
    never = problems(pin, [*pg[:-2], 231, 231], pin, pg)
    assert rules(never) == ["(e)"] and "gripper command is 231, not open" in never[0] and "never lets go" in never[1]
    over = problems(pin, [*pg[:3], 3, 3, 3, 3, 3], pin, pg)  # opens over the board right after the lift and stays open
    assert rules(over) == ["(e)"] and len(over) == 1 and over[0].startswith("(e) its last release, at waypoint 2 ")
    twice = problems(pin, [pg[0], pg[1], 3, 231, 231, 231, 3, 3], pin, pg)  # lets go at the grasp, grasps again, lets go in place
    assert rules(twice) == ["(e)"] and len(twice) == 1 and twice[0].startswith("(e) its release at waypoint 1 ")
    assert K.releases(pg) == [5] and K.releases([30, 230, 230, 230, 3, 3, 3, 230, 230, 3]) == [3, 8]


def test_the_outline_the_base_distance_the_guard_and_the_turn_from_home_still_hold():
    assert problems(PATH, GRIPS, PATH, GRIPS) == []
    narrow = [[-0.30, -0.62], [0.15, -0.62], [0.15, -0.18], [-0.30, -0.18]]
    assert rules(problems(PATH, GRIPS, PATH, GRIPS, outline=narrow)) == ["(c)"]
    far = [[p[0], p[1] - 0.55, *p[2:]] for p in PATH]  # the put-down place 0.83 m from the base axis
    assert rules(problems(far, GRIPS, far, GRIPS)) == ["(c)"] and any("from the base axis" in p for p in problems(far, GRIPS, far, GRIPS))
    assert rules(problems(PATH, GRIPS, PATH, GRIPS, guard=0.30)) == ["(d)"]
    turned = [*HOME[:3], *F.matrix_to_pose6(F.pose6_to_matrix(HOME) @ np.diag([-1.0, -1.0, 1.0, 1.0]))[3:]]  # HOME turned 180 deg
    assert rules(problems(PATH, GRIPS, PATH, GRIPS, home=turned)) == ["(d)"]


def test_the_approval_shows_the_lowest_target_the_transport_height_and_the_last_release_of_both():
    lower = [*PATH[:3], [0.20, -0.27, 0.095, math.pi, 0, 0], PATH[4]]
    cmp = K.compare(lower, PATH, GRIPS, GRIPS, PATH[0])
    assert cmp["candidate"]["lowest_from_start_mm"] == pytest.approx(-25.0) and cmp["pinned"]["lowest_from_start_mm"] == pytest.approx(-20.0)
    assert (cmp["candidate"]["transport_z"], cmp["pinned"]["transport_z"]) == (pytest.approx(0.095), pytest.approx(0.10))
    assert cmp["candidate"]["last_release"] == pytest.approx([0.20, -0.27, 0.095]) and cmp["last_release_apart_mm"] == pytest.approx(5.0)
    words = K.compare_words(cmp)
    assert words.startswith("[SKILL] against the pinned skill from this start: lowest target -25.0 mm from the start (pinned -20.0)") and "5 mm apart" in words


class Recording:
    """A robot client that records what the executor commands (every move arrives at once) and where the TCP is at each gripper command."""

    def __init__(self, tcp):
        self.tcp, self.q, self.sent, self.grips = np.asarray(tcp, dtype=float), np.zeros(6), [], []

    def set_gripper_speed(self, speed):
        pass

    def set_gripper(self, pos):
        self.grips.append((int(pos), self.tcp[:3].copy()))

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False):
        self.sent.append([float(x) for x in pose])
        self.tcp = np.asarray(pose, dtype=float)

    def move_linear_path(self, path, asynchronous=False):
        self.sent += [[float(x) for x in wp[:6]] for wp in path]
        self.tcp = np.asarray(path[-1][:6], dtype=float)

    def get_tcp_pose_raw(self):
        return self.tcp.copy()

    def stop_linear(self):
        pass

    def get_joint_state(self):
        return np.append(self.q, 0.0)

    def move_joints(self, joints, speed=0.5, accel=0.3):
        self.q = np.asarray(joints, dtype=float)[:6]

    def get_actual_gripper_pos(self):
        return 100


@pytest.mark.parametrize("kind", KINDS)
def test_the_executor_sends_exactly_the_planned_targets_and_lets_go_where_releases_says(kind, tmp_path, monkeypatch):
    nat = native()
    monkeypatch.setattr(sys.modules[type(nat).__module__], "time", types.SimpleNamespace(time=time.time, sleep=lambda s: None))  # no grasp-settle waits
    folder = repo_candidate(tmp_path, kind)
    cand = K.load_candidate(folder, kind)
    with S.donor_cwd(DONOR):
        cfg = json.loads(Path("configs/skills/execution_config.json").read_text())
        ex = type(nat)(skill_csvs={kind: str(folder / f"{kind}.csv")}, robot_client=None, obs_client=None,
                       relative_counts={kind: cand["relative_count"]}, execution_configs=cfg, move_speed=nat._move_speed)
    trigger = [*nat._skills[kind][0].tcp_pose[:3], *nat._skills["graphic_card"][0].tcp_pose[3:]]  # a G turned like graphic_card's: -90 deg from HOME
    for e in (ex, nat):
        S.disable_native_verification(e)
        robot = e._robot_client = Recording(trigger)
        e._home_j5_cache = 0.0
        with S.donor_cwd(DONOR):
            done, _ = e.execute(kind, trigger_tcp_raw=np.asarray(trigger, dtype=float))
        planned, grips = K.skill_targets(e, kind, trigger), [int(w.gripper_pos) for w in e._skills[kind]]
        assert done and len(robot.sent) == len(planned) and np.allclose(robot.sent, planned, rtol=0.0, atol=1e-12)
        opened = [tcp for (cmd, tcp), (prev, _) in zip(robot.grips[1:], robot.grips) if cmd <= K.CLOSED_ABOVE < prev]
        assert K.releases(grips) and np.allclose(opened, [planned[i][:3] for i in K.releases(grips)], rtol=0.0, atol=1e-12)


def test_the_settings_shown_before_the_skill_name_the_split_and_graphic_cards_wrist_reset():
    native = S.build_native_executor(A.load_donor(DONOR), None, None)
    words = K.SkillTestSession._settings_words(types.SimpleNamespace(executor=native), "graphic_card")
    assert any(w == "verify_at_wp_idx 8: the path is split after waypoint [8]" for w in words)
    assert any(w.startswith("the wrist reset (a joint move of joint 5 to HOME's) before waypoint 10") and w.endswith(": it runs") for w in words)
    native._relative_counts["graphic_card"] = 14  # every waypoint relative: there is no absolute one
    assert any(w.endswith("it does NOT run (no absolute waypoint)") for w in K.SkillTestSession._settings_words(types.SimpleNamespace(executor=native), "graphic_card"))
    assert not any("wrist" in w for w in K.SkillTestSession._settings_words(types.SimpleNamespace(executor=native), "cpu_fan"))


# -- one attempt -----------------------------------------------------------------------------------------------------


def test_an_attempt_goes_to_the_start_in_two_legs_runs_the_candidate_once_returns_and_records_your_key(tmp_path, monkeypatch):
    write_world()
    calls = spy_execute(monkeypatch)
    donor_before = S.authenticate_skill_assets(DONOR)
    before = (F.FrontierSession, A.HARD_STOP_PHASES, A.SimRobot, A.prompt_component)
    code, sink, term, run_dir = run(tmp_path, SCRIPT)
    assert code == 0, term.shown[-6:]
    assert (F.FrontierSession, A.HARD_STOP_PHASES, A.SimRobot, A.prompt_component) == before  # every rebind is restored
    assert S.authenticate_skill_assets(DONOR) == donor_before  # nothing in SEA-VLA changed
    rec = record(run_dir)
    assert rec["schema"] == K.SCHEMA and rec["outcome"] == "skill" and rec["skill"]["outcome"] == TS.COMPLETED and rec["skill"]["dispatched"] is True
    assert rec["start"]["name"] == "centre" and rec["start"]["offset_mm"] == {"x": 0.0, "y": 0.0, "z": 0.0} and rec["planned_skill"]["problems"] == []
    assert rec["candidate"]["csv_sha256"] == sha((tmp_path / "cand" / "cpu_fan" / "cpu_fan.csv").read_bytes())
    assert (run_dir / K.CANDIDATE_DIR / "cpu_fan.csv").read_bytes() == (tmp_path / "cand" / "cpu_fan" / "cpu_fan.csv").read_bytes()
    # the two moveL of the approach: above the start at the clearance height (G's orientation), then straight down to it
    moves = moved(sink)
    above, down = moves[0][1]["pose"], moves[1][1]["pose"]
    assert all(e < tol for e, tol in zip(F.pose_error(above, [G[0], G[1], CLEAR_Z, *G[3:]]), (2e-5, 1e-6)))
    assert all(e < tol for e, tol in zip(F.pose_error(down, G), (2e-5, 1e-6)))
    calls_all = sink["robot"].calls
    i_a, i_b = (next(i for i, c in enumerate(calls_all) if c[0] == "move_linear" and c[1].get("pose") is p) for p in (above, down))
    assert any(n == "set_gripper" and kw["pos"] == GP.component_cfg("cpu_fan")["gripper_raw"] for n, kw in calls_all[i_a:i_b])  # the taught opening between the legs
    # one execute, with native verification disabled, from the pose measured at the start
    assert len(calls) == 1 and calls[0]["name"] == "cpu_fan" and calls[0]["private_copy"] and calls[0]["segmenter"] == "segment_without_verification"
    trigger = rec["skill"]["trigger_tcp_measured"]
    assert np.allclose(trigger, rec["legs"][1]["measured_after"]["tcp_pose"], atol=1e-12) and np.allclose(trigger, calls[0]["trigger"], atol=1e-12)
    # the return, then the views and your key
    t = tdir(run_dir)
    out = json.loads((t / K.OUTCOME_NAME).read_text())
    assert (out["key"], out["removed"], out["sorted"], out["note"], out["arm"]) == ("1", True, True, "a note", "back at the session start (A's reset)")
    assert (t / "before_side.png").is_file() and (t / "after_wrist_crop.png").is_file() and (t / "experiment_a_reset.json").is_file()
    names = [e["event"] for e in T.journal(run_dir)]
    assert names.index("skill_test_skill_begin") < names.index("skill_test_end") < names.index("reset_begin") < names.index("skill_test_outcome")
    assert any(x.startswith("[SKILL] against the pinned skill from this start: lowest target") for x in term.shown)
    assert rec["planned_skill"]["compare"]["last_release_apart_mm"] == pytest.approx(0.0, abs=1e-6)  # the candidate is the pinned cpu_fan file
    summary = json.loads((run_dir / K.SUMMARY_NAME).read_text())
    assert (summary["csv_sha256"], summary["relative_count_sha256"]) == (rec["candidate"]["csv_sha256"], rec["candidate"]["relative_count_sha256"])
    assert [a["outcome"] for a in summary["attempts"]] == ["skill"] and summary["attempts"][0]["operator"]["key"] == "1" and summary["unreadable"] == []


def test_the_low_start_of_a_deep_region_is_the_trials_floor_and_the_record_keeps_the_regions_bottom(tmp_path, monkeypatch):
    write_world()
    spy_execute(monkeypatch, result=(True, {}))
    T.taught("cpu_fan", sim=True, shape="box", bounds_mm={"x": [-2.0, 2.0], "y": [-3.0, 3.0], "z": [-8.0, 2.0]})
    code, sink, term, run_dir = run(tmp_path, ["g", "6", "", "", "", "", "", "3", "", "0"])
    rec = record(run_dir)
    assert code == 0 and rec["start"]["name"] == "z-" and rec["start"]["offset_mm"]["z"] == pytest.approx(-4.9) and rec["start"]["region_z_lo_mm"] == -8.0
    assert abs(rec["legs"][1]["measured_after"]["tcp_pose"][2] - (G[2] - 0.0049)) < 2e-5 and rec["floor_z"] == pytest.approx(G[2] - 0.005)
    assert any("the low start is -4.9 mm, not the region's z lo -8.0 mm" in x for x in term.shown)
    assert any(a.startswith("Approve leg A to start 6 (z-:") and "depth z -4.9 mm" in a for a in term.asked)


def test_a_repeated_start_gets_a_new_folder_and_the_summary_covers_every_run_of_the_csv(tmp_path, monkeypatch):
    write_world()
    spy_execute(monkeypatch, result=(True, {}))
    first = ["g", "", "", "", "", "", "", "1", "", "1", "", "", "", "", "2", "", "0"]  # start 1, then start 1 again (the clearance is asked once)
    cand = write_candidate(tmp_path / "cand")
    code, sink, term, run1 = run(tmp_path, first, cand)
    assert code == 0 and [record(run1, i)["start"]["name"] for i in (0, 1)] == ["centre", "centre"]
    code, sink, term, run2 = run(tmp_path, ["g", "p", "", "", "", "", "", "", "3", "", "0"], cand, run_id="r2")  # reuse r1's G; start 1 from HOME
    assert code == 0 and record(run2)["golden"]["reused_from_run"] == "r1"
    summary = json.loads((run2 / K.SUMMARY_NAME).read_text())
    assert [(a["run_id"], a["operator"]["key"]) for a in summary["attempts"]] == [("r1", "1"), ("r1", "2"), ("r2", "3")]
    assert len(json.loads((run1 / K.SUMMARY_NAME).read_text())["attempts"]) == 2
    other = write_candidate(tmp_path / "cand_rc3", rc=3)  # the same CSV with another relative count: another candidate
    code, sink, term, run3 = run(tmp_path, ["g", "p", "", "", "", "", "", "", "1", "", "0"], other, run_id="r3")
    assert code == 0 and [a["run_id"] for a in json.loads((run3 / K.SUMMARY_NAME).read_text())["attempts"]] == ["r3"]


# -- keys and faults during the skill: frontier_then_skill's outcome names ------------------------------------------------


AFTER_SKILL = ["g", "", "", "", "", "", "3", "it slipped"]  # ... the skill approved; then (a halt) the key and the note where the arm stands


@pytest.mark.parametrize("key, at, outcome, hard", [("s", 3, "executor_stopped_by_operator_s", False), ("s", 1, "cancelled_before_dispatch_s", False),
                                                    ("q", 3, "operator_q_during_skill", True)])
def test_keys_during_the_skill_end_it_as_frontier_then_skill_does(tmp_path, monkeypatch, key, at, outcome, hard):
    write_world()
    term = KeysDuringTheSkill(AFTER_SKILL, key, at)
    code, sink, term, run_dir = run(tmp_path, None, term=term)
    rec = record(run_dir)
    assert code == A.EXIT_HALT and rec["skill"]["outcome"] == outcome and rec["skill"]["dispatched"] is (at != 1)
    assert rec["outcome"] == ("cancelled_before_dispatch" if at == 1 else "skill")
    j = T.journal(run_dir)
    assert not any(e["event"] == "reset_begin" for e in j)  # no return
    outcome_file = tdir(run_dir) / K.OUTCOME_NAME
    if hard or at == 1:  # q: no question after the abort; s before the dispatch: no skill ran
        assert not outcome_file.exists()
    else:
        out = json.loads(outcome_file.read_text())
        assert (out["key"], out["note"], out["arm"], out["skill_outcome"]) == ("3", "it slipped", "where the attempt stopped (no return)", outcome)
        assert (tdir(run_dir) / "after_side.png").is_file()


@pytest.mark.parametrize("raised, outcome", [(KeyboardInterrupt, "operator_ctrl_c_during_skill"), (RuntimeError, "fault_during_skill")])
def test_ctrl_c_or_a_fault_in_the_executor_hard_stops(tmp_path, raised, outcome):
    write_world()

    armed = []

    def hook(name, kw):  # the executor's first moveL (it sets the gripper speed 30 first)
        if name == "set_gripper_speed" and kw["speed"] == 30:
            armed.append(name)
        elif name == "move_linear" and armed:
            raise raised("in the executor's move")
    code, sink, term, run_dir = run(tmp_path, AFTER_SKILL, on_call=hook)
    rec = record(run_dir)
    assert code == A.EXIT_HALT and rec["skill"]["outcome"] == outcome
    assert any(e["event"] == "hard_stop" for e in T.journal(run_dir))
    assert (tdir(run_dir) / K.OUTCOME_NAME).exists() is (raised is RuntimeError)  # a fault halts (views and key); Ctrl+C aborts


def test_an_incomplete_return_halts_after_the_views_and_your_key(tmp_path, monkeypatch):
    write_world()
    spy_execute(monkeypatch, result=(False, {}))
    code, sink, term, run_dir = run(tmp_path, AFTER_SKILL)
    assert code == A.EXIT_HALT and record(run_dir)["skill"]["outcome"] == "executor_returned_incomplete"
    assert json.loads((tdir(run_dir) / K.OUTCOME_NAME).read_text())["key"] == "3"
    assert not any(e["event"] == "reset_begin" for e in T.journal(run_dir))


def test_a_stop_key_typed_after_the_executors_last_read_halts(tmp_path):
    write_world()
    counting = KeysDuringTheSkill(SCRIPT, "s", 10 ** 6)
    assert run(tmp_path / "count", None, term=counting)[0] == 0
    term = KeysDuringTheSkill(AFTER_SKILL, "s", counting.reads)  # the entry's own read after the settle is the last of the skill
    code, sink, term, run_dir = run(tmp_path / "late", None, term=term)
    rec = record(run_dir)
    assert code == A.EXIT_HALT and rec["skill"]["outcome"] == TS.COMPLETED and rec["skill"]["post_skill_stop_key"] == "s"
    assert not any(e["event"] == "reset_begin" for e in T.journal(run_dir))


# -- refusals: nothing moves --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case, answers, words", [
    ("no_g", ["", "0"], "start 1 (centre) refused, nothing moved: no G for cpu_fan yet"),
    ("no_volume", ["g", "", "0"], "no explore volume is taught"),
    ("no_clearance", ["g", "", "0"], "no usable clearance height"),
    ("low_start", ["g", "", "", "0"], "below the clearance height z 0.1500 m (c001)"),
    ("prism", ["g", "3", "0"], "start 3 (x+) refused, nothing moved: it lies outside the success region"),
    ("floor", ["g", "", "", "0"], "leg B, down to the start: " + F.REFUSALS["floor"]),
    ("turn", ["g", "", "", "0"], "leg A, from start_001_joystick to above the start: rotation"),
])
def test_a_refused_start_moves_nothing(tmp_path, case, answers, words):
    write_world(volume=case != "no_volume", clearance=case != "no_clearance")
    poses = (G, START)
    if case == "low_start":
        poses = (G, [*START[:2], CLEAR_Z - 0.01, *START[3:]])
    elif case == "prism":
        T.taught("cpu_fan", sim=True, shape="prism", outline_mm=TRIANGLE, bounds_mm={"x": [-5.0, 5.0], "y": [-5.0, 5.0], "z": [0.0, 1.0]})
    elif case == "floor":
        T.taught("cpu_fan", sim=True, shape="box", bounds_mm={"x": [-2.0, 2.0], "y": [-2.0, 2.0], "z": [-12.0, -6.0]})  # its centre: 9 mm below G
    elif case == "turn":
        poses = (G, [*START[:3], *F.matrix_to_pose6(F.pose6_to_matrix(START) @ np.diag([-1.0, -1.0, 1.0, 1.0]))[3:]])  # the start turned 180 deg from G
    code, sink, term, run_dir = run(tmp_path, answers, poses=poses)
    assert code == 0 and any(words in x for x in term.shown), term.shown[-4:]
    assert moved(sink) == [] and not (run_dir / K.MODEL_ID).exists()
    assert any(e["event"] == "skill_test_refused" for e in T.journal(run_dir))


def never_lets_go(rows):
    out = [list(r) for r in rows]
    for r in out[5:]:
        r[13] = "230"
    return out


@pytest.mark.parametrize("change, rule", [(lambda rows: with_z(rows, 5, -0.010), "(a)"), (never_lets_go, "(e)")])  # the drop 10 mm lower; never opens
def test_a_candidate_that_breaks_a_comparison_is_recorded_and_moves_nothing(tmp_path, change, rule):
    write_world()
    header, rows = pinned_rows()
    code, sink, term, run_dir = run(tmp_path, ["g", "", "", "0"], write_candidate(tmp_path / "cand", rows=change(rows)))
    rec = record(run_dir)
    assert code == 0 and rec["outcome"] == "refused_by_skill_problems" and rules(rec["planned_skill"]["problems"]) == [rule]
    assert moved(sink) == [] and rec["legs"] == [] and not (tdir(run_dir) / K.OUTCOME_NAME).exists()
    assert json.loads((run_dir / K.SUMMARY_NAME).read_text())["attempts"][0]["problems"] == rec["planned_skill"]["problems"]


# -- the menu's mark: a start counts as run only when the skill was dispatched ---------------------------------------------------------------


def menus(term):
    """Per menu shown: the starts marked "(run)" and what Enter offers."""
    shown = [a.splitlines() for a in term.asked if a.startswith("\n[SKILL TEST cpu_fan | candidate")]
    return [([x.split()[1] for x in m if x.endswith(" (run)")], next(x for x in m if x.startswith("  Enter ")).split(maxsplit=1)[1]) for m in shown]


@pytest.mark.parametrize("attempt, outcome", [(["n"], "operator_veto_leg_a"), (["", "n", ""], "operator_veto_leg_b"), (["", "", "n", ""], "operator_veto_skill"),
                                              ([], "refused_by_skill_problems")])  # the approvals (n = the veto), then the return if a leg moved
def test_a_vetoed_or_refused_start_is_not_marked_as_run_and_enter_offers_it_again(tmp_path, monkeypatch, attempt, outcome):
    write_world()
    move = ReturningSimRobot.move_linear

    def farther(self, *a, **kw):  # 0.03 rad per linear move: after leg A alone the arm is outside the donor's 0.02 rad "already at the start"
        move(self, *a, **kw)
        self.q = self.q + 0.02
    monkeypatch.setattr(ReturningSimRobot, "move_linear", farther)
    cand = write_candidate(tmp_path / "cand", rows=never_lets_go(pinned_rows()[1])) if outcome == "refused_by_skill_problems" else None
    code, sink, term, run_dir = run(tmp_path, ["g", "", "", *attempt, "", *attempt, "0"], cand)  # Enter twice (the clearance is asked once)
    assert code == 0, term.shown[-6:]
    assert [(r["start"]["name"], r["outcome"], r["skill"]["dispatched"]) for r in (record(run_dir, 0), record(run_dir, 1))] == [("centre", outcome, False)] * 2
    assert menus(term) == [([], "start 1 (centre)")] * 4  # before G, after G, after each attempt


def test_a_dispatched_start_is_marked_as_run_and_enter_goes_to_the_next_one(tmp_path, monkeypatch):
    write_world()
    spy_execute(monkeypatch, result=(True, {}))
    code, sink, term, run_dir = run(tmp_path, [*SCRIPT[:-1], "", "n", "0"])  # start 1 runs; Enter = start 2, vetoed at leg A
    assert code == 0, term.shown[-6:]
    assert [(r["start"]["name"], r["skill"]["dispatched"]) for r in (record(run_dir, 0), record(run_dir, 1))] == [("centre", True), ("x-", False)]
    assert menus(term) == [([], "start 1 (centre)")] * 2 + [(["centre"], "start 2 (x-)")] * 2


# -- a whole graphic_card attempt; keys during the legs; the settle and the return; the summary -----------------------------------------------


GC_G = [float(x) for x in pinned_rows("graphic_card")[1][0][7:13]]  # where the pinned graphic_card demonstration starts: turned -90 deg from HOME
GC_START = [GC_G[0] + 0.02, GC_G[1] - 0.01, GC_G[2] + 0.06, *GC_G[3:]]  # a joystick start turned like G
GC_OUTLINE = [[-0.30, -0.66], [0.26, -0.66], [0.26, -0.45], [-0.30, -0.45]]  # holds the pinned graphic_card skill


def test_a_whole_graphic_card_attempt_turned_like_its_g_runs_with_the_wrist_reset(tmp_path):
    write_world(outline=GC_OUTLINE, floor=0.03, clear_z=0.17)
    cand = write_candidate(tmp_path / "cand", kind="graphic_card", rc=10)  # the pinned graphic_card file as the candidate
    code, sink, term, run_dir = run(tmp_path, SCRIPT, cand, kind="graphic_card", poses=(GC_G, GC_START))
    assert code == 0, term.shown[-6:]
    rec = json.loads((tdir(run_dir, kind="graphic_card") / K.RECORD_NAME).read_text())
    assert rec["outcome"] == "skill" and rec["skill"]["outcome"] == TS.COMPLETED and rec["planned_skill"]["problems"] == []
    assert abs(F.yaw_turn_deg(rec["skill"]["trigger_tcp_measured"], HOME) + 90.0) < 0.01
    calls = [n for n, kw in sink["robot"].calls]
    begin = next(i for i, (n, kw) in enumerate(sink["robot"].calls) if n == "set_gripper_speed" and kw["speed"] == 30)
    end = next(i for i, (n, kw) in enumerate(sink["robot"].calls) if n == "set_gripper_speed" and kw["speed"] == 255 and i > begin)
    assert calls[begin:end].count("move_joints") == 1  # the wrist reset before the first absolute waypoint
    assert rec["planned_skill"]["compare"]["last_release_apart_mm"] == pytest.approx(0.0, abs=1e-6) and any("against the pinned skill" in x for x in term.shown)
    out = json.loads((tdir(run_dir, kind="graphic_card") / K.OUTCOME_NAME).read_text())
    assert (out["key"], out["reset"]) == ("1", "completed")


@pytest.mark.parametrize("leg", [1, 2])
@pytest.mark.parametrize("how", ["s", "ctrl_c"])
def test_s_or_ctrl_c_during_a_leg_ends_the_attempt_before_the_skill(tmp_path, leg, how):
    write_world()
    box = {}
    term = box["term"] = T.Term(["g", "", "", *[""] * leg, *(["", "0"] if how == "s" else [])])  # ...; the legs approved; s: the return, then exit
    code, sink, term, run_dir = run(tmp_path, None, term=term, on_call=in_leg(box, leg, "s", KeyboardInterrupt if how == "ctrl_c" else None))
    rec, names = record(run_dir), events(run_dir)
    assert len(rec["legs"]) == leg and rec["skill"]["dispatched"] is False and not (tdir(run_dir) / K.OUTCOME_NAME).exists()
    if how == "s":
        assert code == 0 and rec["outcome"] == f"operator_stop_leg_{'ab'[leg - 1]}" and rec["legs"][-1]["executed"] and rec["legs"][-1]["stop_key"] == "s"
        assert "reset_begin" in names and (tdir(run_dir) / "experiment_a_reset.json").is_file()
    else:
        assert code == A.EXIT_HALT and rec["outcome"] == "operator_ctrl_c" and "executed" not in rec["legs"][-1]
        assert "hard_stop" in names and "reset_begin" not in names


def test_an_arm_that_did_not_settle_after_the_attempt_gets_no_return_question(tmp_path, monkeypatch):
    write_world()
    settled = A.wait_settled

    def wait(*a, **kw):  # only the settle after the attempt fails
        return {"ok": False, "reason": "still moving (test)"} if sys._getframe(1).f_code.co_name == "test_start" else settled(*a, **kw)
    monkeypatch.setattr(A, "wait_settled", wait)
    box = {}
    term = box["term"] = T.Term(["g", "", "", ""])
    code, sink, term, run_dir = run(tmp_path, None, term=term, on_call=in_leg(box, 1, "s"))
    names = events(run_dir)
    assert code == A.EXIT_HALT and record(run_dir)["outcome"] == "operator_stop_leg_a" and "skill_test_not_settled" in names and "reset_begin" not in names
    assert not any("The arm stays where the attempt ended" in a for a in term.asked)


def test_a_return_that_began_and_did_not_complete_is_recorded_as_such(tmp_path):
    write_world()
    seen = []

    def hook(name, kw):  # the return's joint move fails (after the executor's first and last gripper speed)
        if name == "set_gripper_speed":
            seen.append(kw["speed"])
        elif name == "move_joints" and seen[-2:] == [30, 255]:
            raise RuntimeError("the joint move of the return failed")
    code, sink, term, run_dir = run(tmp_path, SCRIPT[:-1], on_call=hook)
    out = json.loads((tdir(run_dir) / K.OUTCOME_NAME).read_text())
    assert code == A.EXIT_HALT and "reset_begin" in events(run_dir) and not (tdir(run_dir) / "experiment_a_reset.json").exists()
    assert (out["reset"], out["arm"], out["key"]) == ("started", K.ARM_WORDS["started"], "1")


def test_an_unreadable_record_under_the_output_root_is_listed_and_the_exit_completes(tmp_path):
    write_world()
    old = tmp_path / "out" / "run_old" / K.MODEL_ID / "adhoc" / "cpu_fan" / "trial_000"
    old.mkdir(parents=True)
    (old / K.RECORD_NAME).write_text("")  # e.g. Ctrl+C between the exclusive open and the write
    code, sink, term, run_dir = run(tmp_path, ["0"])
    summary = json.loads((run_dir / K.SUMMARY_NAME).read_text())
    assert code == 0 and (run_dir / "experiment_a" / "run_manifest.json").is_file() and summary["attempts"] == []
    assert [u["path"] for u in summary["unreadable"]] == [str(old / K.RECORD_NAME)] and "JSONDecodeError" in summary["unreadable"][0]["error"]


def test_a_failing_summary_is_journalled_and_shown_never_raised(tmp_path, monkeypatch):
    write_world()
    monkeypatch.setattr(K.SkillTestSession, "_write_summary", lambda self: 1 / 0)
    code, sink, term, run_dir = run(tmp_path, ["0"])
    assert code == 0 and (run_dir / "experiment_a" / "run_manifest.json").is_file() and "skill_test_summary_failed" in events(run_dir)
    assert any("the summary was not written: ZeroDivisionError" in x for x in term.shown)


# -- frontier_approach's options -------------------------------------------------------------------------------


def test_every_frontier_approach_option_is_in_the_refused_list():
    assert set(K.REFUSED_OPTIONS) == {o for a in F.build_parser()._actions for o in a.option_strings} - {"-h", "--help"}


@pytest.mark.parametrize("extra", [["--pin-texts"], ["--model=gpt-x"], ["--level", "1"], ["--core"], ["--knowledge-dir", "k"], ["--no-g"], ["--auto-starts", "5,3"]])
def test_a_frontier_approach_option_is_refused_before_anything_is_written(tmp_path, capsys, extra):
    pin = F.SCORED_PIN_PATH.read_bytes() if F.SCORED_PIN_PATH.is_file() else None
    code = run(tmp_path, [], None, *extra)[0]
    err = capsys.readouterr().err
    assert code == A.EXIT_REFUSED and f"REFUSED: {extra[0].split('=')[0]}: frontier_approach's option" in err and not (tmp_path / "out").exists()
    assert (F.SCORED_PIN_PATH.read_bytes() if F.SCORED_PIN_PATH.is_file() else None) == pin


def test_a_run_id_given_with_an_equals_sign_names_the_run(tmp_path):
    write_world()
    code, sink, term, run_dir = run(tmp_path, ["0"], run_id="x9", run_id_with_equals=True)
    assert code == 0 and [d.name for d in (tmp_path / "out").iterdir()] == ["run_x9"]
