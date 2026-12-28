"""Frontier approach T4: the REAL entry over the unchanged experiment_a main/session, the real donor modules, inert
robot/cameras/joystick and a scripted Astra. No network, GPU, socket or device."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from frontier_disassembly import experiment_a as A
from frontier_disassembly import frontier_approach as F
from frontier_disassembly import golden_pose as GP
from frontier_disassembly.codex_astra import ForbiddenToolRequest, ProtocolError
from frontier_disassembly.geometry import matrix_to_pose6, pose6_to_matrix, rotation_about_axis
from test_experiment_a import DONOR, ScriptedTerminal, donor_root_default, isolate_donor_imports  # noqa: F401 - autouse fixtures

pytestmark = pytest.mark.skipif(not (DONOR / "scripts" / "run_stage_b_rollout_eval.py").is_file(), reason="donor tree not present")


def down_pose(xyz, yaw_deg):
    """Tool pointing down (base -Z) with a yaw about base Z."""
    T = np.eye(4)
    T[:3, :3] = rotation_about_axis([0, 0, 1], math.radians(yaw_deg)) @ rotation_about_axis([1, 0, 0], math.pi)
    T[:3, 3] = xyz
    return matrix_to_pose6(T).tolist()


G = down_pose([-0.10, -0.45, 0.15], 30.0)  # a 30 deg yaw: G's tool-frame error differs from base
START = [G[0] + 0.02, G[1] - 0.01, G[2] + 0.03, *G[3:]]  # 20 / -10 / +30 mm from G in base, G's orientation
SERVED = {"model": "gpt-6.2-astra", "model_provider": "openai", "reasoning_effort": "xhigh"}


def mv(t, r=(0.0, 0.0, 0.0), reason="step"):
    return {"decision": "MOVE", "translation_m": list(t), "rotation_rotvec_rad": list(r), "reason": reason}


def end(decision="DONE"):
    return {"decision": decision, "translation_m": None, "rotation_rotvec_rad": None, "reason": "end"}


def result_reply(rule="keep the screw centred between the fingertips in WRIST CROP", revise=False):
    return {"skills_used": [], "lessons": [{"situation": "above the screw", "mistake": "none observed", "rule": rule}], "revise_library": revise}


@pytest.fixture(autouse=True)
def no_taught_regions(tmp_path, monkeypatch):
    """Never the real data/success_regions: the region is the config one unless a test teaches one here. Every session here is --sim,
    so it reads and writes the sibling success_regions_sim (sim_dir); SIM_REGIONS is restored after each test. The same for the explore
    volume: never the real data/explore_volume (a --sim session uses explore_volume_sim)."""
    monkeypatch.setattr(GP, "REGIONS_DIR", tmp_path / "success_regions")
    monkeypatch.setattr(F, "VOLUME_DIR", tmp_path / "explore_volume")
    monkeypatch.setattr(F, "CLEARANCE_DIR", tmp_path / "clearance_height")
    monkeypatch.setattr(F, "SCORED_PIN_PATH", tmp_path / "frontier_scored_texts.json")  # never the copy's configs/
    monkeypatch.setattr(GP, "SIM_REGIONS", False)


@pytest.fixture(autouse=True)
def vertical_sim_home(monkeypatch):
    """For the tilt limit: the real HOME points straight down (tool z 0.0 degrees from vertical), A's sim arm starts
    tilted 17 degrees ([2.84, 0, 0]). Here the sim arm starts as the real one does, so G-like poses (straight down) are not tilted."""
    init = A.SimRobot.__init__

    def vertical(self, *a, **kw):
        init(self, *a, **kw)
        self.tcp[3:] = [math.pi, 0.0, 0.0]
    monkeypatch.setattr(A.SimRobot, "__init__", vertical)


TILT_EDITS = (("up to 0.30 m and without rotation, is allowed", "up to 0.30 m, is allowed"),
            (", or tilt the tool's z axis more than 10 degrees from its direction at HOME. A refused move", ". A refused move"))


def without_the_tilt_limit(text):
    """A text without two INTERFACE edits, the tilt limit and "without rotation" (each must occur exactly once)."""
    for a, b in TILT_EDITS:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    return text


DECISION_EDITS = (("\n\nEach reply is one decision. Decisions are slow, and their number is what is measured: reach the goal pose in as few decisions as "
              "you can.", ""),
             (" Set then_done to true if the gripper will be at the goal pose after this move; the episode then ends as DONE without another "
              "decision.", ""),
             (" Set then_done to true if the gripper will be at the goal pose after all moves of this call; the episode then ends as DONE without "
              "another decision.", ""),
             ("set translation_m, rotation_rotvec_rad and then_done to null", "set translation_m and rotation_rotvec_rad to null"))


def without_the_decision_sentences(text):
    """A trial instruction text without the decisions sentence and the then_done sentences."""
    for a, b in DECISION_EDITS:
        text = text.replace(a, b)
    return text


ROTATION_EDIT = ("|rotation_rotvec_rad| <= 1.57 rad (90 degrees). A longer translation, up to 0.30 m, is",
            "|rotation_rotvec_rad| <= 0.3 rad. A longer translation, up to 0.30 m and without rotation, is")


DEFER_EDIT = ("- DEFER: you cannot make progress safely (for example the target cannot be found, or a move would carry a finger sideways into a taller "
            "part). No motion.",
            "- DEFER: you cannot make progress safely (for example the target is not visible, or occlusion prevents judging clearance). No motion.")


UNSURE_EDITS = (("If you cannot judge that clearance, lift first and move sideways higher up.", "If occlusion prevents you from judging that clearance, answer DEFER."),
             ("- DONE: the gripper is at the pose you believe is the goal pose. No further motion.", "- DONE: the gripper is at the goal pose now. No further motion."))


TRANSLATION_EDIT = ("Limits per move (vector norms): |translation_m| <= 0.30 m and |rotation_rotvec_rad| <= 1.57 rad (90 degrees). The controller also refuses "
            "a move whose",
            "Limits per move (vector norms): |translation_m| <= 0.04 m and |rotation_rotvec_rad| <= 1.57 rad (90 degrees). A longer translation, up to "
            "0.30 m, is allowed when every point of its straight path is at or above the clearance height given at step 0; if none is set, 0.04 m holds "
            "for every move. The controller also refuses a move whose")


def with_the_earlier_translation_limit(text):
    """An INTERFACE-based text with the earlier translation limit (0.04 m, a longer move only at or above the clearance height) in place
    of one limit of 0.30 m at every height."""
    assert text.count(TRANSLATION_EDIT[0]) == 1
    return text.replace(*TRANSLATION_EDIT)


def with_the_earlier_defer_sentences(text):
    """A trial instruction text with the earlier sentences, in which a trial still told Astra to DEFER when it cannot see clearly (now DONE
    is the pose it believes is the goal pose). Explore texts are returned unchanged."""
    text = with_the_earlier_translation_limit(text)
    for new, old in UNSURE_EDITS:
        text = text.replace(new, old)
    return text.replace(*DEFER_EDIT)


def with_the_earlier_rotation_limits(text):
    """An INTERFACE-based text with the earlier rotation limits (now one limit of 90 degrees for every move, a long move may rotate)."""
    text = with_the_earlier_defer_sentences(text)
    assert text.count(ROTATION_EDIT[0]) == 1
    return text.replace(*ROTATION_EDIT)


def sim_dir():
    return GP.REGIONS_DIR.with_name("success_regions_sim")


class Term(ScriptedTerminal):
    """ScriptedTerminal plus SkillTerminal's drain_keys: ``pending`` keys are read in key mode; entering key mode flushes them.
    The operator-verdict prompt takes its answers from ``verdicts`` (default: Enter = none), not from ``answers``."""

    def __init__(self, answers, verdicts=(), **kw):
        super().__init__(answers, **kw)
        self.pending: list[str] = []
        self.verdicts = list(verdicts)

    def ask(self, prompt):
        if prompt != F.VERDICT_PROMPT:
            return super().ask(prompt)
        self.asked.append(prompt)
        return self.verdicts.pop(0) if self.verdicts else ""

    @contextlib.contextmanager
    def keys(self):
        self.pending = []
        with super().keys():
            yield

    def drain_keys(self):
        if self._phase is None:
            return []
        out, self.pending = self.pending, []
        return out


class FakeAstra:
    """Scripted transport. A reply may be a dict (sent as JSON), a str (sent raw) or an exception (raised by the turn)."""

    isolation = {"argv": ["fake"]}

    def __init__(self, replies, on_turn=None):
        self.replies, self.on_turn, self.compactions = list(replies), on_turn, {}  # compactions: turn number -> contextCompaction items
        self.check, self.checked = {"status": "verified", "rollout": "fake.jsonl", "found": []}, []  # the scripted input check
        self.threads, self.instructions, self.turns, self.closed, self.opened_with, self.is_alive = [], [], [], False, None, True

    def new_thread(self, episode_id, instructions=F.INSTRUCTIONS):
        self.threads.append(episode_id)
        self.instructions.append(instructions)
        return {"thread_id": f"thread-{len(self.threads)}", "served": dict(SERVED)}

    def alive(self):
        return self.is_alive

    def turn(self, thread, text, images, schema=F.SCHEMA):
        self.turns.append({"thread": thread, "text": text, "images": [str(p) for p in images], "schema": schema})
        if self.on_turn:
            self.on_turn(len(self.turns))
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, dict) and "then_done" in schema.get("properties", {}):  # trial schemas require then_done
            r = {"then_done": None, **r}
        return {"raw": r if isinstance(r, str) else json.dumps(r), "elapsed_s": 0.01, "turn_id": f"turn-{len(self.turns)}",
                "context_compactions": self.compactions.get(len(self.turns), 0)}

    def input_check(self, thread, instructions, text, images):
        self.checked.append({"thread": thread, "turns_before": len(self.turns), "instructions": instructions, "text": text})
        return dict(self.check)

    def close(self):
        self.closed = True


class PlacingJoystick(A.SimJoystick):
    """Sim joystick that does not move; each R34 puts the sim TCP at the next planned pose (G, then the start)."""

    def __init__(self, sink, poses, displace=False):
        super().__init__(polls_before_finish=3, velocity=(0.0,) * 6)
        self.sink, self.poses, self.displace = sink, list(poses), displace
        self.event_at: dict[str, int] = {}  # a scripted event -> len(robot.calls) when it was sent

    def _poll_once(self):
        ev = super()._poll_once()
        if ev and ev[0] == "finish_recording":
            nxt = self.poses.pop(0)
            if isinstance(nxt, str):  # a donor event at this joystick step instead of R34: "home_and_save" (L34) or "interrupt"
                self.event_at[nxt] = len(self.sink["robot"].calls)
                return (nxt, None)
            robot = self.sink["robot"]
            robot.tcp = np.asarray(nxt, dtype=float)
            if self.displace:  # the joints leave HOME too, as on the real arm (else the donor's "already home" skip hides the HOME move)
                robot.q = robot.q + 0.05
        return ev


def travelled(L, v, a, t):
    """Distance along a moveL of length L after t seconds: trapezoid, or triangle when L is too short to reach v."""
    ta = v / a
    if L < v * ta:
        th = math.sqrt(L / a)
        return 0.5 * a * t * t if t < th else L - 0.5 * a * max(0.0, 2 * th - t) ** 2
    tc = (L - v * ta) / v
    if t < ta:
        return 0.5 * a * t * t
    if t < ta + tc:
        return 0.5 * v * ta + v * (t - ta)
    return L - 0.5 * a * max(0.0, 2 * ta + tc - t) ** 2


class InterpolatingSimRobot(A.SimRobot):
    """A's SimRobot whose async moveL really takes time; stopL freezes the arm where it is."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.motion = None

    def _advance(self):
        if self.motion is None:
            return
        p0, p1, t0, v, acc = self.motion
        L = float(np.linalg.norm(p1[:3] - p0[:3]))
        s = 1.0 if L == 0 else min(1.0, travelled(L, v, acc, time.time() - t0) / L)
        pose = p0.copy()
        pose[:3] = p0[:3] + (p1[:3] - p0[:3]) * s
        pose[3:] = Slerp([0.0, 1.0], Rotation.from_rotvec([p0[3:], p1[3:]]))(s).as_rotvec()
        self.tcp = p1.copy() if s >= 1.0 else pose
        if s >= 1.0:
            self.motion = None

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False):
        if not asynchronous:  # the donor reset's lift
            return super().move_linear(pose, speed, accel, asynchronous)
        self._log("move_linear", pose=[float(x) for x in pose], asynchronous=True)
        self.motion = (self.tcp.copy(), np.asarray(pose, dtype=float).copy(), time.time(), float(speed), float(accel))

    def get_tcp_pose_raw(self):
        self._advance()
        return super().get_tcp_pose_raw()

    def stop_linear(self):
        self._advance()
        self.motion = None
        super().stop_linear()


def run(tmp_path, answers, replies, *extra, poses=(G, START), on_turn=None, on_call=None, term=None, astra=None, displace=False):
    sink, astra = {}, astra or FakeAstra(replies, on_turn)
    term = term or Term(answers)

    def factory(folder, model, effort):
        astra.opened_with = (model, effort)
        return astra

    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--profile-receipt", str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4",
            "--knowledge-dir", str(tmp_path / "knowledge"), "--sim", *extra]
    code = F.main(argv, terminal=term, sim_sink=sink, sim_overrides={"fast": True, "on_call": on_call}, sleep=lambda s: None,
                  astra_factory=factory, joystick_factory=lambda: sink.setdefault("joystick", PlacingJoystick(sink, poses, displace)))
    return code, sink, astra, term, tmp_path / "out" / "run_r1"


def record(run_dir, idx=0, comp="cpu_fan"):
    tdir = run_dir / "astra" / "adhoc" / comp / f"trial_{idx:03d}"
    return json.loads((tdir / F.RECORD_NAME).read_text()), tdir


def moves_in_trial(robot):
    return [kw["pose"] for name, kw in robot.calls if name == "move_linear"][1:]  # [0] = the initial HOME lift


def feedback_of(turn):
    return json.loads(turn["text"].splitlines()[-1])


# ---------------------------------------------------------------------------
# moves, views, feedback
# ---------------------------------------------------------------------------


def test_base_frame_moves_three_views_observation_ids_and_measured_feedback(tmp_path):
    R = pose6_to_matrix(START)[:3, :3]
    replies = [mv([0.01, 0.0, -0.005]), mv([0.0, 0.0, 0.0], [0.0, 0.0, 0.1]), end()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "a", "", "0"], replies)
    assert code == 0 and astra.opened_with == ("gpt-6.2-astra", "xhigh")
    poses = moves_in_trial(sink["robot"])
    assert np.allclose(poses[0][:3], np.add(START[:3], [0.01, 0.0, -0.005])) and np.allclose(pose6_to_matrix(poses[0])[:3, :3], R)
    assert np.allclose(poses[1][:3], poses[0][:3])  # a base rotation turns about the TCP point
    assert np.allclose(pose6_to_matrix(poses[1])[:3, :3], rotation_about_axis([0, 0, 1], 0.1) @ R)
    rec, tdir = record(run_dir)
    assert rec["outcome"] == "done" and (rec["model"], rec["effort"]) == ("gpt-6.2-astra", "xhigh") and rec["served_by_thread_start"] == SERVED
    assert [s["observation_id"] for s in rec["steps"]] == ["obs00", "obs01", "obs02"] and [s.get("operator") for s in rec["steps"]] == ["enter", "a", None]
    fb = feedback_of(astra.turns[2])
    assert fb["observation_id"] == "obs02" and fb["previous_move"] == {"observation_id": "obs01", "requested": {"translation_m": [0.0, 0.0, 0.0], "rotation_rotvec_rad": [0.0, 0.0, 0.1]},
                                                                       "measured_displacement": {"translation_m": [0.0, 0.0, 0.0], "rotation_rotvec_rad": [0.0, 0.0, 0.1]}}
    assert [p.rsplit("/", 1)[1] for p in astra.turns[0]["images"]] == ["step_00_side.png", "step_00_wrist_marked.png", "step_00_wrist_crop.png"]
    assert Image.open(tdir / "step_00_wrist.png").size == (1280, 720) and Image.open(tdir / "step_00_wrist_crop.png").size == (625, 355)
    marked, native = np.asarray(Image.open(tdir / "step_00_wrist_marked.png")), np.asarray(Image.open(tdir / "step_00_wrist.png"))
    assert tuple(marked[95, 800]) == F.ROI_COLOUR and tuple(native[95, 800]) != F.ROI_COLOUR and tuple(marked[300, 800]) == tuple(native[300, 800])
    assert all(s["images"][f"{v}_timestamp"] > s["images"]["settled_at"] > 0 for s in rec["steps"] for v in ("side", "wrist"))
    assert "Base +Z is up" in F.INSTRUCTIONS and all(text in F.INSTRUCTIONS for text, _ in F.CELL_FACTS.values())


def test_moves_run_to_the_target_without_an_early_stop(tmp_path, monkeypatch):
    """A 1 mm and a 40 mm request both end within the arrival tolerance on an arm that moves over time."""
    monkeypatch.setattr(A, "SimRobot", InterpolatingSimRobot)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], [mv([0.001, 0.0, 0.0]), mv([0.0, -0.04, 0.0]), end()])
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "done"
    for s, want in zip(rec["steps"][:2], ([0.001, 0.0, 0.0], [0.0, -0.04, 0.0])):
        a = s["arrival"]
        assert a["ended"] == "arrived" and a["pos_err_m"] <= F.ARRIVAL_POS_M and a["rot_err_rad"] <= F.ARRIVAL_ROT_RAD  # no stop was sent
        assert np.allclose(s["measured_displacement"]["translation_m"], want, atol=F.ARRIVAL_POS_M)
    assert rec["steps"][1]["arrival"]["duration_s"] >= 1.0  # the 40 mm move really took ~1.3 s (0.05 m/s, 0.1 m/s^2)
    assert not any("WARNING" in x for x in term.shown)


def test_each_rule_refuses():
    for reply, rule in [
        (mv([0.0, 0.0, 0.0]) | {"translation_m": None}, "needs translation_m"),
        (mv([float("nan"), 0.0, 0.0]), "finite"),
        (mv([0.22, 0.22, 0.0]), "300 mm per-move limit"),  # one limit, 0.30 m
        (mv([0.0, 0.0, 0.0], [0.0, 1.2, 1.1]), "1.571 rad"),  # each component under the cap, the vector norm over it
        (mv([0.0, 0.0, -0.04]), "floor"),
        (mv([0.0, 0.0, 0.04]), "above the HOME height"),
        (mv([0.04, 0.0, 0.0]), "sideways"),
        (mv([0.0, 0.0, 0.0], [0.0, 0.0, math.radians(3.0)]), "turned 102 degrees about the vertical from the HOME orientation; the limit is 100"),
    ]:
        tcp = ([-0.10, -0.45, 0.32, *G[3:]] if "HOME height" in rule else [0.29, -0.45, 0.20, *G[3:]] if "sideways" in rule
               else down_pose(START[:3], 99.0) if "turned" in rule else START)
        target, why = F.check_move(reply, tcp, floor_z=G[2] - 0.005, ceiling_z=0.35, home_xy=[-0.14, -0.43], home_tcp=down_pose([-0.14, -0.43, 0.30], 0.0))
        assert target is None and rule in why and f"{G[2]:.3f}" not in why
    target, why = F.check_move(mv([0.0, 0.0, 0.0], [0.0, 0.0, math.radians(-3.0)]), down_pose(START[:3], -98.0), floor_z=0.0, ceiling_z=0.35,
                               home_xy=[-0.14, -0.43], home_tcp=down_pose([-0.14, -0.43, 0.30], 0.0))  # -101 degrees: the turn is measured both ways
    assert target is None and "turned 101 degrees" in why and F.LIMITS["max_yaw_from_home_deg"] == 100.0


def test_refused_requests_never_move_count_against_the_budget_and_are_fed_back(tmp_path):
    replies = [mv([float("nan"), 0, 0]), mv([0.31, 0, 0]), mv([0, 0, 0], [0, 0, 1.6]), mv([0, 0, -0.04])]  # 310 mm is over the limit
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--budget", "4")
    assert code == 0 and moves_in_trial(sink["robot"]) == []
    rec, _ = record(run_dir)
    assert rec["outcome"] == "budget_exhausted" and rec["totals"]["moves_refused"] == 4 and rec["totals"]["moves_executed"] == 0
    prev = feedback_of(astra.turns[3])["previous_move"]
    assert prev["observation_id"] == "obs02" and prev["refused"].startswith("rotation 1.600 rad") and "measured_displacement" not in prev
    assert "floor" in rec["steps"][3]["refused"]


# ---------------------------------------------------------------------------
# results, gate, keys
# ---------------------------------------------------------------------------


def test_done_ends_the_trial_with_the_error_of_a_known_offset_then_returns_to_the_start(tmp_path):
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    goal_base = np.add(G[:3], [c * 0.003 - s * -0.004, s * 0.003 + c * -0.004, 0.0])  # G + (x 3, y -4, z 0) mm in G's tool frame
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], [mv(np.subtract(goal_base, START[:3]).tolist()), end()])
    assert code == 0
    rec, tdir = record(run_dir)
    assert rec["outcome"] == "done" and rec["final_in_region"] is True and rec["final_rotation_ok"] is True and rec["auto_success"] is True
    assert rec["success_region"]["source"] == "config" and rec["success_region"]["bounds_mm"]["z"] == [0.0, 0.0] and rec["rotation_limits_deg"]["yaw"] == 90.0
    for k, v in {"dx_mm": 3.0, "dy_mm": -4.0, "dz_mm": 0.0, "dist_mm": 5.0, "yaw_deg": 0.0}.items():
        assert rec["final_vs_G"][k] == pytest.approx(v, abs=1e-6)
    assert rec["final_vs_G"]["tilt_deg"] == pytest.approx(0.0, abs=1e-4)  # acos near 1
    assert rec["start_vs_G"]["dz_mm"] == pytest.approx(30.0) and rec["start_vs_G"]["dist_mm"] == pytest.approx(math.sqrt(20 ** 2 + 10 ** 2 + 30 ** 2))
    t = rec["totals"]
    assert t["model_calls"] == 2 and t["moves_executed"] == 1 and t["path_length_m"] == pytest.approx(float(np.linalg.norm(np.subtract(goal_base, START[:3]))))
    i = next(k for k, x in enumerate(term.shown) if x.startswith("[RESULT] cpu_fan done: dx=+3.0 dy=-4.0 dz="))
    assert ("yaw=+0.0 deg  tilt=0.0 deg\n    position INSIDE, rotation OK [position judged along / across the final jaw axis: dx +3.0 dy -4.0 mm], "
            "declared DONE -> SUCCESS  (2 decisions, 1 moves") in term.shown[i] and "folded" not in term.shown[i]
    assert "return to the trial start" in term.asked[-2]  # the gate comes after the result line, before the reset
    assert (tdir / "experiment_a_reset.json").is_file() and (tdir / "final_wrist_crop.png").is_file()
    assert rec["G_evaluator_only"]["id"] == "g001_cpu_fan" and rec["gripper_set"]["commanded"] == 150 and astra.closed


@pytest.mark.parametrize("answer", ["0", None])  # 0, or closed input, at the gate
def test_the_gate_before_the_reset_can_keep_the_arm_where_the_trial_ended(tmp_path, answer):
    answers = ["cpu_fan", "g", "", "a"] + ([answer] if answer else [])
    code, sink, astra, term, run_dir = run(tmp_path, answers, [mv([0.01, 0, 0]), end()])
    rec, tdir = record(run_dir)
    assert code == A.EXIT_HALT and rec["outcome"] == "done" and not (tdir / "experiment_a_reset.json").exists()
    assert sink["robot"].count("move_joints") == 1  # only the initial HOME


def test_the_yaw_is_never_folded():
    """No component may be turned 180 degrees (the wrist camera would be on the wrong side): the plain yaw, wrapped to +-180."""
    e = F.vs_golden(G, down_pose(G[:3], 30.0 + 183.0))
    assert e["yaw_deg"] == pytest.approx(-177.0) and "yaw_folded_deg" not in e and not hasattr(F, "fold_yaw") and not hasattr(GP, "fold_yaw")
    assert F.yaw_turn_deg(down_pose(G[:3], 170.0), down_pose(G[:3], -170.0)) == pytest.approx(-20.0)


def test_operator_n_vetoes_without_motion(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "n", "", "0"], [mv([0.01, 0, 0])])
    rec, tdir = record(run_dir)
    assert code == 0 and rec["outcome"] == "operator_veto" and moves_in_trial(sink["robot"]) == []
    assert (tdir / "experiment_a_reset.json").is_file()


@pytest.mark.parametrize("key,outcome,code_want", [("s", "operator_stop", 0), ("q", "operator_emergency_stop", A.EXIT_HALT)])
def test_s_or_q_during_the_move(tmp_path, key, outcome, code_want):
    box = {}

    def on_call(name, kw):
        if name == "move_linear" and box["term"]._phase is not None:  # the trial's move (key mode), not the HOME lift
            box["term"].pending.append(key)

    term = box["term"] = Term(["cpu_fan", "g", "", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [mv([0.01, 0, 0]), end()], on_call=on_call, term=term)
    rec, tdir = record(run_dir)
    names = [n for n, _ in sink["robot"].calls]
    assert code == code_want and rec["outcome"] == outcome and rec["steps"][0]["stop_key"] == key and "stop_linear" in names
    assert len(astra.turns) == 1  # the trial ended with the stop
    assert term.asked.count(F.VERDICT_PROMPT) == (1 if key == "s" else 0)  # s ends the trial normally; q is an abort
    if key == "s":
        assert rec["steps"][0]["arrival"]["ended"] == "key" and (tdir / "experiment_a_reset.json").is_file()
    else:
        i = len(names) - 1 - names[::-1].index("speed_stop")  # the donor full stop stack, right after the stopL
        assert names[i - 1:i + 3] == ["stop_linear", "speed_stop", "stop_linear", "stop_joints"] and not (tdir / "experiment_a_reset.json").exists()


def test_s_while_astra_thinks_ends_the_trial_before_any_move(tmp_path):
    box = {}
    term = box["term"] = Term(["cpu_fan", "g", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [mv([0.01, 0, 0])], on_turn=lambda n: box["term"].pending.append("s"), term=term)
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "operator_stop" and moves_in_trial(sink["robot"]) == []


# ---------------------------------------------------------------------------
# model faults, camera frames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [TimeoutError("app-server reply timed out"), "not json", json.dumps({"decision": "MOVE"}), ProtocolError("turn ended failed")])
def test_a_model_fault_ends_the_trial_and_the_session_goes_on(tmp_path, bad):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "0"], [bad, end()])
    first, _ = record(run_dir, 0)
    second, _ = record(run_dir, 1)
    assert code == 0 and first["outcome"] == "model_fault" and first["model_fault"] and second["outcome"] == "done"
    assert astra.threads == [first["eval_trial_id"], second["eval_trial_id"]] and moves_in_trial(sink["robot"]) == []
    assert term.asked.count(F.VERDICT_PROMPT) == 1 and first["auto_success"] is False  # no operator verdict after the fault


@pytest.mark.parametrize("exc,alive", [(ProtocolError("app server closed stdout"), False), (ForbiddenToolRequest("unexpected commandExecution"), True)])
def test_a_dead_app_server_or_tool_use_still_halts_the_session(tmp_path, exc, alive):
    astra = FakeAstra([exc])
    astra.is_alive = alive
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], None, astra=astra)
    rec, tdir = record(run_dir)
    assert code == A.EXIT_HALT and rec["outcome"] == "fault_transport" and not (tdir / "experiment_a_reset.json").exists()


class Cam:
    def __init__(self, stamps):
        self.stamps = list(stamps)

    def read(self, img_size=None):
        ts = self.stamps.pop(0) if len(self.stamps) > 1 else self.stamps[0]
        return ts, np.full((720, 1280, 3), 50, dtype=np.uint8), None


def test_frames_must_be_newer_than_the_settled_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FRAME_WAIT_S", 0.2)
    fresh = types.SimpleNamespace(cameras={"base": Cam([5.0, 9.0, 11.0]), "wrist": Cam([10.5])})
    shots = F.FrontierSession._capture(fresh, tmp_path, "a_", 10.0)
    assert (shots["side_timestamp"], shots["wrist_timestamp"], shots["settled_at"]) == (11.0, 10.5, 10.0)
    for cams, name in (({"base": Cam([0.0]), "wrist": Cam([10.5])}, "base"), ({"base": Cam([11.0]), "wrist": Cam([9.9])}, "wrist")):  # placeholder / stale
        with pytest.raises(A.Halt, match=f"the {name} camera delivered no frame newer"):
            F.FrontierSession._capture(types.SimpleNamespace(cameras=cams), tmp_path, "b_", 10.0)


# ---------------------------------------------------------------------------
# level 3, threads, transport
# ---------------------------------------------------------------------------


def saved_g_folder(root, component="cpu_fan"):
    d = root / "prev_run" / "golden" / f"g001_{component}"
    d.mkdir(parents=True)
    rgb = np.full((720, 1280, 3), 70, dtype=np.uint8)
    F.save_views(rgb, rgb, d, "")
    (d / "golden.json").write_text(json.dumps({"component": component, "run_id": "prev", "config_id": "config_009", "golden": {"id": f"g001_{component}"}}))
    return d


def test_level3_attaches_the_reference_views_once_and_model_flags_are_recorded(tmp_path):
    ref = saved_g_folder(tmp_path)
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv([0.01, 0, 0]), smv(None, "DONE"), result_reply()], "--level", "3",
                                           "--reference-dir", str(ref), "--model", "astra-test", "--effort", "low")
    rec, _ = record(run_dir)
    assert code == 0 and rec["level"] == 3 and rec["reference"]["dir"] == str(ref.resolve())
    assert astra.opened_with == ("astra-test", "low") and (rec["model"], rec["effort"]) == ("astra-test", "low")
    first, second, post = astra.turns
    assert first["images"][3:] == [str(ref.resolve() / f"{v}.png") for v in F.SENT_VIEWS] and len(second["images"]) == 3
    assert [p.rsplit("/", 1)[1] for p in post["images"]] == ["final_side.png", "final_wrist_marked.png", "final_wrist_crop.png"]  # the final views
    assert F.REFERENCE_NOTE in first["text"] and F.REFERENCE_NOTE not in second["text"]
    assert ("Images: 1 = SIDE (1280x720), 2 = WRIST (1280x720, crop rectangle drawn), 3 = WRIST CROP (625x355); 4 = REFERENCE SIDE (1280x720), "
            "5 = REFERENCE WRIST (1280x720, crop rectangle drawn), 6 = REFERENCE WRIST CROP (625x355).") in first["text"]


def test_level3_refuses_a_reference_from_the_current_run(tmp_path):
    inside = tmp_path / "out" / "run_r1" / "golden" / "g001_cpu_fan"
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan"], [], "--level", "3", "--reference-dir", str(inside))
    assert code == A.EXIT_REFUSED and astra.turns == [] and not any(n.startswith("move") for n, _ in sink["robot"].calls)
    with pytest.raises(A.Refused, match="current run"):
        F.load_reference(inside, run_dir)


def test_level1_with_a_reference_dir_gets_the_reference_views_once_and_nothing_else(tmp_path):
    """Direct Control: goal + reference images; no library, no lessons, no turn after the trial."""
    ref = saved_g_folder(tmp_path)
    store(tmp_path)  # a library in the knowledge directory is not sent at level 1
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([0.01, 0, 0]), end()], "--reference-dir", str(ref))
    rec, tdir = record(run_dir)
    assert code == 0 and rec["level"] == 1 and rec["reference"]["dir"] == str(ref.resolve()) and rec["information"]["reference"]["component"] == "cpu_fan"
    first, second = astra.turns
    assert first["images"][3:] == [str(ref.resolve() / f"{v}.png") for v in F.SENT_VIEWS] and len(second["images"]) == 3
    assert F.REFERENCE_NOTE in first["text"] and F.REFERENCE_NOTE not in second["text"] and "4 = REFERENCE SIDE (1280x720)" in first["text"]
    assert "LIBRARY (version" not in first["text"] and "LESSONS:" not in first["text"] and "TASK NUMBERS" not in first["text"]
    assert rec["information"]["library_version"] is None and not (tdir / F.POST_RECORD_NAME).exists()
    # level 2 does not get it
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv(None, "DONE"), reflect()], "--run-id", "r2", "--level", "2", "--reference-dir", str(ref))
    rec, _ = record(tmp_path / "out" / "run_r2")
    assert code == 0 and rec["level"] == 2 and rec["reference"] is None and F.REFERENCE_NOTE not in astra.turns[0]["text"] and len(astra.turns[0]["images"]) == 3


def test_reference_dir_is_given_once_per_component(tmp_path, capsys):
    fan, ram = saved_g_folder(tmp_path), saved_g_folder(tmp_path, "ram")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [end()], "--reference-dir", str(ram), "--reference-dir", str(fan))
    rec, _ = record(run_dir)
    assert code == 0 and rec["reference"]["dir"] == str(fan.resolve()) and astra.turns[0]["images"][3] == str(fan.resolve() / f"{F.SENT_VIEWS[0]}.png")
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_session")["reference_dir"] == {"ram": str(ram), "cpu_fan": str(fan)}
    # a component that has no folder among those given is refused before anything moves
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [], "--run-id", "r2", "--reference-dir", str(ram))  # "g", "": run r1 saved a G; Enter = teach
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == []
    assert "[TRIAL] refused, nothing moved: no --reference-dir folder is for cpu_fan (given: ram)" in term.shown
    # two folders for one component are refused at launch
    again = saved_g_folder(tmp_path / "again")
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan"], [], "--run-id", "r3", "--reference-dir", str(fan), "--reference-dir", str(again))
    assert code == A.EXIT_REFUSED and astra.turns == [] and not any(n.startswith("move") for n, _ in sink["robot"].calls)
    assert "are both for cpu_fan; give one folder per component" in capsys.readouterr().err
    # so is a folder whose golden.json names no component
    g = json.loads((again / "golden.json").read_text())
    (again / "golden.json").write_text(json.dumps({k: v for k, v in g.items() if k != "component"}))
    code = run(tmp_path, ["cpu_fan"], [], "--run-id", "r4", "--reference-dir", str(again))[0]
    assert code == A.EXIT_REFUSED and "its golden.json names no component" in capsys.readouterr().err


def test_the_reference_folders_leave_experiment_as_own_references_alone(tmp_path):
    """The folders are not experiment A's ``references`` (its evaluator references, read at menu 3
    and written to session_meta.json)."""
    fan, ram = saved_g_folder(tmp_path), saved_g_folder(tmp_path, "ram")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "3", "ram", "3", "cpu_fan", "0"], [], "--reference-dir", str(fan), "--reference-dir", str(ram))
    assert code == 0, term.shown[-6:]
    picked = [e for e in journal(run_dir) if e["event"] == "component_selected"]
    assert [e["component"] for e in picked][-2:] == ["ram", "cpu_fan"] and all(e["reference"]["bound"] is False for e in picked)
    assert json.loads((run_dir / "experiment_a" / "session_meta.json").read_text())["references"] == {}


def test_every_trial_is_a_new_thread_with_a_blank_context(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "0"], [end("DEFER"), end("DONE")])
    assert code == 0 and len(astra.threads) == len(set(astra.threads)) == 2
    assert [t["thread"] for t in astra.turns] == ["thread-1", "thread-2"] and all(t["text"].startswith("GOAL (cpu_fan)") for t in astra.turns)
    assert [record(run_dir, i)[0]["outcome"] for i in (0, 1)] == ["defer", "done"]


def fake_app_server(tmp_path, modes, features=None, rollouts=None, config=None):
    """A stdio stand-in for `codex app-server` that keeps thread state. Turn k (over all threads) behaves as modes[k-1]: ok | retry (a
    willRetry error, then the answer) | fatal (a non-retryable error) | late (the answer only after 1.5 s) | tool (a commandExecution item)
    | view (an imageView item, not on codex_astra's list) | compact (a contextCompaction item, then the answer) | offer (the answer, but
    the rollout also offers a tool and holds a host developer block).
    Like the real server, an interrupted turn is then completed with status interrupted (a stale completion on that thread).
    It also answers open_astra's account/read, experimentalFeature/list (``features``: name -> enabled) and config/read.
    With ``rollouts`` (a CODEX_HOME) it writes each answered turn's rollout as Codex does: sessions/Y/M/D/rollout-<time>-<thread>.jsonl."""
    p = tmp_path / "fake_server.py"
    p.write_text(f"""import sys, json, time, pathlib
MODES = {list(modes)!r}
FEATURES = {dict(features or {})!r}
ROLLOUTS = {str(rollouts) if rollouts else None!r}
CONFIG = {dict(config or {})!r}
def send(x): print(json.dumps(x), flush=True)
def msg(role, content): return {{'type': 'response_item', 'payload': {{'type': 'message', 'role': role, 'content': content}}}}
def rollout(th, params, answer, mode):
    if not ROLLOUTS: return
    d = pathlib.Path(ROLLOUTS) / 'sessions' / '2000' / '01' / '01'
    d.mkdir(parents=True, exist_ok=True)
    user = []
    for x in params['input']:
        user += [{{'type': 'input_text', 'text': x['text']}}] if x['type'] == 'text' else [
            {{'type': 'input_text', 'text': '<image name=[Image #%d] path="%s">' % (len(user), x['path'])}}, {{'type': 'input_image', 'image_url': 'data:'}},
            {{'type': 'input_text', 'text': '</image>'}}]
    rows = [{{'type': 'session_meta', 'payload': {{'id': th}}}}]
    if mode == 'offer':
        rows.append({{'type': 'response_item', 'payload': {{'type': 'additional_tools', 'tools': [{{'type': 'namespace', 'name': 'web', 'tools': [{{'name': 'run'}}]}}]}}}})
    rows += [msg('developer', [{{'type': 'input_text', 'text': THREADS[th]['baseInstructions']}}]),
             msg('developer', [{{'type': 'input_text', 'text': THREADS[th]['developerInstructions']}}])]
    if mode == 'offer':
        rows.append(msg('developer', [{{'type': 'input_text', 'text': '<skills_instructions> host skills </skills_instructions>'}}]))
    rows += [msg('user', user), msg('assistant', [{{'type': 'output_text', 'text': answer}}])]
    (d / ('rollout-2000-01-01T00-00-00-%s.jsonl' % th)).write_text(''.join(json.dumps(r) + '\\n' for r in rows))
THREADS = {{}}
n = k = 0
for line in sys.stdin:
    r = json.loads(line); m = r.get('method'); i = r.get('id'); p = r.get('params', {{}})
    if i is None: continue
    if m == 'initialize': send({{'id': i, 'result': {{}}}})
    elif m == 'account/read': send({{'id': i, 'result': {{'account': {{'type': 'chatgpt'}}, 'requiresOpenaiAuth': True}}}})
    elif m == 'experimentalFeature/list':
        send({{'id': i, 'result': {{'data': [{{'name': f, 'enabled': v}} for f, v in FEATURES.items()], 'nextCursor': None}}}})
    elif m == 'config/read':
        send({{'id': i, 'result': {{'config': {{'agents': {{'enabled': False}}, 'web_search': 'disabled', 'features': FEATURES, **CONFIG}}}}}})
    elif m == 'thread/start':
        n += 1; THREADS['t%d' % n] = p
        send({{'id': i, 'result': {{'thread': {{'id': 't%d' % n}}, 'model': p['model'], 'modelProvider': 'openai', 'reasoningEffort': 'xhigh'}}}})
    elif m == 'turn/interrupt':
        send({{'id': i, 'result': {{}}}})
        send({{'method': 'turn/completed', 'params': {{'threadId': p['threadId'], 'turn': {{'id': p['turnId'], 'status': 'interrupted'}}}}}})
    elif m == 'turn/start':
        k += 1; th = p['threadId']; u = 'u%d' % k; mode = MODES[k - 1]
        send({{'id': i, 'result': {{'turn': {{'id': u}}}}}})
        if mode in ('tool', 'view'):
            kind = 'commandExecution' if mode == 'tool' else 'imageView'
            send({{'method': 'item/started', 'params': {{'threadId': th, 'turnId': u, 'item': {{'type': kind, 'id': 'x'}}}}}}); continue
        if mode == 'compact':
            for ev in ('item/started', 'item/completed'):
                send({{'method': ev, 'params': {{'threadId': th, 'turnId': u, 'item': {{'type': 'contextCompaction', 'id': 'c'}}}}}})
        if mode in ('retry', 'fatal'):
            send({{'method': 'error', 'params': {{'threadId': th, 'turnId': u, 'error': {{'message': 'stream'}}, 'willRetry': mode == 'retry'}}}})
            if mode == 'fatal': continue
        if mode == 'late': time.sleep(1.5)
        ok = p['outputSchema']['required'] == ['decision', 'translation_m', 'rotation_rotvec_rad', 'then_done', 'reason'] and p['input'][1]['type'] == 'localImage'
        ok = ok and (p['model'], p['effort']) == ('gpt-6.2-astra', 'xhigh')
        text = json.dumps({{'decision': 'DEFER' if ok else 'BAD', 'translation_m': None, 'rotation_rotvec_rad': None, 'then_done': None, 'reason': th}})
        rollout(th, p, text, mode)
        send({{'method': 'item/completed', 'params': {{'threadId': th, 'turnId': u, 'item': {{'id': 'a', 'type': 'agentMessage', 'phase': 'final_answer', 'text': text}}}}}})
        send({{'method': 'turn/completed', 'params': {{'threadId': th, 'turn': {{'id': u, 'status': 'completed'}}}}}})
""")
    return [sys.executable, str(p)]


def transport(tmp_path, name, modes, timeout=5.0, rollouts=None):
    return F.AstraTransport(tmp_path / name, tmp_path / name / "reg.json", argv=fake_app_server(tmp_path, modes, rollouts=rollouts), model=F.DEFAULT_MODEL,
                            effort=F.DEFAULT_EFFORT, timeout=timeout)


def test_transport_new_thread_per_trial_served_model_schema_and_tool_lockout(tmp_path):
    img = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(img)
    with transport(tmp_path, "w", ["ok", "ok"]) as t:
        threads = [t.new_thread(ep) for ep in ("trial_a", "trial_b")]
        replies = [json.loads(t.turn(th["thread_id"], "obs", [img])["raw"]) for th in threads]
        assert t.alive()
    assert [r["decision"] for r in replies] == ["DEFER", "DEFER"] and [r["reason"] for r in replies] == ["t1", "t2"]
    assert threads[0]["served"] == {"model": "gpt-6.2-astra", "model_provider": "openai", "reasoning_effort": "xhigh"}
    assert json.loads((tmp_path / "w" / "reg.json").read_text()) == {"model": "gpt-6.2-astra", "effort": "xhigh", "episodes": {"trial_a": "t1", "trial_b": "t2"}}
    with transport(tmp_path, "w2", ["tool"]) as t:
        with pytest.raises(ForbiddenToolRequest):
            t.turn(t.new_thread("trial_c")["thread_id"], "obs", [img])


def test_transport_item_allow_list_halts_on_any_other_item_and_counts_compactions(tmp_path):
    """Isolation C: an item type outside userMessage / agentMessage / reasoning / contextCompaction is ForbiddenToolRequest, also the ones
    codex_astra's list does not name; a contextCompaction is allowed and counted for the step."""
    img = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(img)
    assert F.ALLOWED_ITEMS == ("userMessage", "agentMessage", "reasoning", "contextCompaction")
    with transport(tmp_path, "w", ["view"]) as t:
        with pytest.raises(ForbiddenToolRequest, match="unexpected imageView"):
            t.turn(t.new_thread("trial_a")["thread_id"], "obs", [img])
    with transport(tmp_path, "w2", ["compact", "ok"]) as t:
        r1, r2 = (t.turn(t.new_thread(ep)["thread_id"], "obs", [img]) for ep in ("trial_b", "trial_c"))
    assert (json.loads(r1["raw"])["decision"], r1["context_compactions"], r2["context_compactions"]) == ("DEFER", 1, 0)


def test_transport_input_check_reads_the_threads_rollout(tmp_path, monkeypatch):
    """Automatic input check on the rollout Codex writes: verified (only our texts), violated (an offered tool, a host developer block, an
    image we did not send), unverified (no rollout within the wait)."""
    img = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(img)
    home = tmp_path / "codex_home"
    monkeypatch.setattr(F, "CODEX_HOME", home)
    monkeypatch.setattr(F, "INPUT_CHECK_WAIT_S", 0.3)
    with transport(tmp_path, "w", ["ok", "offer"], rollouts=home) as t:
        a, b = t.new_thread("trial_a", "INSTR A")["thread_id"], t.new_thread("trial_b")["thread_id"]
        t.turn(a, "obs a", [img])
        t.turn(b, "obs b", [img])
        ok, bad = t.input_check(a, "INSTR A", "obs a", [img]), t.input_check(b, F.INSTRUCTIONS, "obs b", [img])
        other = t.input_check(a, "INSTR A", "obs a", [tmp_path / "other.png"])
    assert ok == {"status": "verified", "rollout": str(home / "sessions" / "2000" / "01" / "01" / "rollout-2000-01-01T00-00-00-t1.jsonl"), "found": []}
    assert bad["status"] == "violated" and bad["found"] == [
        "offered tools: web (run)", "3 developer blocks, not exactly our 2; not ours: ['<skills_instructions> host skills </skills_instructions>']"]
    assert other["status"] == "violated" and other["found"][0].startswith("user block not ours: '<image name=[Image #1] path=")
    monkeypatch.setattr(F, "CODEX_HOME", tmp_path / "empty_home")
    with transport(tmp_path, "w2", ["ok"]) as t:  # nothing written where the check looks
        th = t.new_thread("trial_c")["thread_id"]
        t.turn(th, "obs c", [img])
        start = time.monotonic()
        res = t.input_check(th, F.INSTRUCTIONS, "obs c", [img])
    assert res["status"] == "unverified" and res["rollout"] is None and "no rollout of thread t1" in res["why"] and time.monotonic() - start >= 0.3


def test_the_input_check_runs_once_per_thread_after_its_first_turn(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "", "0"], [mv([0.01, 0, 0]), end(), end("DEFER")])
    rec, _ = record(run_dir)
    assert code == 0 and [(c["thread"], c["turns_before"]) for c in astra.checked] == [("thread-1", 1), ("thread-2", 3)]
    assert astra.checked[0]["text"] == astra.turns[0]["text"] and astra.checked[0]["instructions"] == F.INSTRUCTIONS
    assert term.shown.count(F.INPUT_VERIFIED) == 2 and rec["information"]["astra_input_check"] == astra.check
    assert [(j["status"], j["thread_id"]) for j in journal(run_dir) if j["event"] == "frontier_input_check"] == [("verified", "thread-1"), ("verified", "thread-2")]


def test_a_violated_thread_input_halts_before_any_move_and_the_record_is_written(tmp_path):
    astra = FakeAstra([mv([0.01, 0, 0]), end()])
    astra.check = {"status": "violated", "rollout": "r.jsonl", "found": ["offered tools: web (run)"]}
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], None, astra=astra)
    rec, tdir = record(run_dir)
    assert code == A.EXIT_HALT and len(astra.turns) == 1 and moves_in_trial(sink["robot"]) == [] and rec["totals"]["moves_executed"] == 0
    assert rec["outcome"] == "fault_isolation" and rec["information"]["astra_input_check"]["found"] == ["offered tools: web (run)"]
    assert "[ISOLATION] thread input violated: offered tools: web (run). The session ends before any motion; the arm is stationary." in term.shown
    assert not (tdir / "experiment_a_reset.json").exists() and not (tdir / F.POST_RECORD_NAME).exists()


def test_an_unverified_thread_input_warns_and_the_trial_goes_on(tmp_path):
    astra = FakeAstra([mv([0.01, 0, 0]), end()])
    astra.check = {"status": "unverified", "rollout": None, "found": [], "why": "no rollout of thread thread-1 under /x/sessions"}
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], None, astra=astra)
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "done" and rec["totals"]["moves_executed"] == 1 and rec["information"]["astra_input_check"]["status"] == "unverified"
    assert ('[ISOLATION] WARNING: thread input NOT verified (no rollout of thread thread-1 under /x/sessions); going on. Check this thread\'s rollout '
            'by hand.') in term.shown


def test_a_context_compaction_is_recorded_on_its_step(tmp_path):
    astra = FakeAstra([mv([0.01, 0, 0]), end()])
    astra.compactions = {2: 1}
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], None, astra=astra)
    rec, _ = record(run_dir)
    assert code == 0 and [s["context_compactions"] for s in rec["steps"] if "turn_id" in s] == [0, 1]


def test_isolated_argv_and_catalog(tmp_path, monkeypatch):
    """Isolation B: codex_astra's base flags + memories, goals, hooks off, the -c keys, the edited catalog, --strict-config."""
    argv = F.isolated_argv(Path("/x/model_catalog.json"), F.DEFAULT_EFFORT)
    pairs = set(zip(argv, argv[1:]))
    assert argv[0] == "codex" and argv[-3:] == ["app-server", "--strict-config", "--stdio"]
    assert all(("--disable", f) in pairs for f in ("shell_tool", "unified_exec", "multi_agent", "view_image", "sleep_tool", "memories", "goals", "hooks"))
    assert {("-c", "agents.enabled=false"), ("-c", "skills.include_instructions=false"), ("-c", "include_environment_context=false"),
            ("-c", 'web_search="disabled"'), ("-c", "project_doc_max_bytes=0"), ("-c", 'model_catalog_json="/x/model_catalog.json"')} <= pairs
    home = tmp_path / "codex_home"
    home.mkdir()
    entry = {"slug": F.DEFAULT_MODEL, "tool_mode": "code_mode_only", "apply_patch_tool_type": "freeform", "experimental_supported_tools": ["clock"],
             "context_window": 272000}
    (home / "models_cache.json").write_text(json.dumps({"fetched_at": "2000-01-02T00:00:00Z", "identity": "not copied", "models": [{"slug": "other"}, entry]}))
    monkeypatch.setattr(F, "CODEX_HOME", home)
    facts = F.isolated_catalog(F.DEFAULT_MODEL, tmp_path / "run")
    assert json.loads((tmp_path / "run" / "model_catalog.json").read_text()) == {
        "models": [{"slug": F.DEFAULT_MODEL, "tool_mode": None, "apply_patch_tool_type": None, "experimental_supported_tools": [], "context_window": 272000}]}
    assert facts["edited"]["tool_mode"] == ["code_mode_only", None] and facts["fetched_at"] == "2000-01-02T00:00:00Z"
    with pytest.raises(A.Refused, match="no catalog entry for astra-x"):
        F.isolated_catalog("astra-x", tmp_path / "run")


def test_open_astra_neutral_cwd_registry_in_the_run_and_the_servers_own_feature_state(tmp_path, monkeypatch):
    """Isolation E / F: the app-server and every thread run in a fresh empty temp directory outside the run and the repo (removed at
    close); the registry and the catalog stay in the run's folder; a feature the server reports on refuses the launch."""
    home = tmp_path / "codex_home"
    home.mkdir()
    (home / "models_cache.json").write_text(json.dumps({"models": [{"slug": F.DEFAULT_MODEL, "tool_mode": "code_mode_only"}]}))
    monkeypatch.setattr(F, "CODEX_HOME", home)
    monkeypatch.setattr(F, "isolated_argv", lambda catalog, effort, tier=None: fake_app_server(tmp_path, [], {"memories": False, "goals": False, "hooks": False},
                                                                                               config={"service_tier": tier}))
    folder = tmp_path / "out" / "run_r1" / "codex"
    t = F.open_astra(folder, F.DEFAULT_MODEL, F.DEFAULT_EFFORT)
    try:
        cwd = Path(t.isolation["cwd"])
        assert cwd == t.workdir and cwd.parent == Path(tempfile.gettempdir()).resolve() and list(cwd.iterdir()) == []
        assert not {folder, Path(F.__file__).resolve().parents[2]} & set(cwd.parents) and "run_r1" not in cwd.name
        assert t.isolation["features_enabled"]["memories"] is False and t.isolation["features_enabled"]["shell_tool"] is None
        assert t.isolation["config"]["agents.enabled"] is False and t.isolation["config"]["web_search"] == "disabled"
        assert t.isolation["model_catalog"]["path"] == str(folder / "model_catalog.json") and t.isolation["codex_version"].startswith("Python")
        t.new_thread("trial")
        assert json.loads((folder / "astra_threads.json").read_text())["episodes"] == {"trial": "t1"}
    finally:
        t.close()
    assert not cwd.exists()
    for features, named in (({"memories": True, "goals": False, "hooks": False}, "memories"), ({"memories": False, "goals": False}, "hooks")):
        monkeypatch.setattr(F, "isolated_argv", lambda catalog, effort, tier=None: fake_app_server(tmp_path, [], features))
        with pytest.raises(A.Refused, match=f"does not report {named} off despite --disable"):
            F.open_astra(tmp_path / "out" / "run_r2" / "codex", F.DEFAULT_MODEL, F.DEFAULT_EFFORT)


def test_the_fast_tier_is_asked_for_by_default_and_the_server_must_read_it_back(tmp_path, monkeypatch):
    """Every Astra call on Codex's Fast tier. The service tier is one more -c key unless the caller says None; it is
    recorded as the server reads it back; a server that reads back another tier refuses the launch."""
    plain, fast = F.isolated_argv(Path("/x/model_catalog.json"), F.DEFAULT_EFFORT), F.isolated_argv(Path("/x/model_catalog.json"), F.DEFAULT_EFFORT, F.FAST_TIER)
    assert not any("service_tier" in a for a in plain) and F.FAST_TIER == "priority"
    assert [a for a in fast if a not in plain] == ['service_tier="priority"'] and ("-c", 'service_tier="priority"') in set(zip(fast, fast[1:])) and fast[-3:] == plain[-3:]
    home = tmp_path / "codex_home"
    home.mkdir()
    (home / "models_cache.json").write_text(json.dumps({"models": [{"slug": F.DEFAULT_MODEL, "tool_mode": "code_mode_only"}]}))
    monkeypatch.setattr(F, "CODEX_HOME", home)
    off, seen = {"memories": False, "goals": False, "hooks": False}, []
    monkeypatch.setattr(F, "isolated_argv", lambda catalog, effort, tier=None: seen.append(tier) or fake_app_server(tmp_path, [], off, config={"service_tier": "priority"}))
    t = F.open_astra(tmp_path / "out" / "run_r1" / "codex", F.DEFAULT_MODEL, F.DEFAULT_EFFORT)  # nothing said: the Fast tier
    try:
        assert seen == ["priority"] and t.isolation["config"]["service_tier"] == "priority"
    finally:
        t.close()
    t = F.open_astra(tmp_path / "out" / "run_r2" / "codex", F.DEFAULT_MODEL, F.DEFAULT_EFFORT, None)  # the standard tier: not asked for, not read, not recorded
    try:
        assert seen == ["priority", None] and "service_tier" not in t.isolation["config"]
    finally:
        t.close()
    monkeypatch.setattr(F, "isolated_argv", lambda catalog, effort, tier=None: fake_app_server(tmp_path, [], off))  # a server that does not read the tier back
    with pytest.raises(A.Refused, match="reports the service tier None, not 'priority'"):
        F.open_astra(tmp_path / "out" / "run_r3" / "codex", F.DEFAULT_MODEL, F.DEFAULT_EFFORT)


def test_the_launch_carries_the_sessions_effort_and_nothing_else_in_the_argv_changes(tmp_path, monkeypatch):
    """A thread that opens at ~/.codex/config.toml's effort is switched to xhigh only by its first turn. The effort is one more -c key of
    the launch; without that pair the argv is the one before it; open_astra launches with its own effort."""
    cat = Path("/x/model_catalog.json")
    for tier in (None, F.FAST_TIER):
        argv = F.isolated_argv(cat, "xhigh", tier)
        i = argv.index('model_reasoning_effort="xhigh"')
        other_keys = {**F.ISOLATION_CONFIG, "model_catalog_json": str(cat), **({"service_tier": tier} if tier else {})}  # the other keys in their order
        assert argv[i - 1] == "-c" and argv[:i - 1] + argv[i + 1:] == ["codex", *[x for f in F.DISABLED_FEATURES for x in ("--disable", f)],
                                                                       *[x for k, v in other_keys.items() for x in ("-c", f"{k}={json.dumps(v)}")], "app-server", "--strict-config", "--stdio"]
    assert [a for a in F.isolated_argv(cat, "medium") if a not in F.isolated_argv(cat, "xhigh")] == ['model_reasoning_effort="medium"']
    home = tmp_path / "codex_home"
    home.mkdir()
    (home / "models_cache.json").write_text(json.dumps({"models": [{"slug": F.DEFAULT_MODEL, "tool_mode": "code_mode_only"}]}))
    monkeypatch.setattr(F, "CODEX_HOME", home)
    real, launched = F.isolated_argv, []
    monkeypatch.setattr(F, "isolated_argv", lambda *a: launched.append(real(*a)) or fake_app_server(tmp_path, [], {"memories": False, "goals": False, "hooks": False}))
    F.open_astra(tmp_path / "out" / "run_r1" / "codex", F.DEFAULT_MODEL, "high", None).close()
    assert len(launched) == 1 and ("-c", 'model_reasoning_effort="high"') in set(zip(launched[0], launched[0][1:]))


def test_the_tier_is_recorded_in_the_session_and_the_trial_and_no_fast_gives_the_standard_one(tmp_path):
    replies = lambda: [mv([0.01, 0.0, -0.005]), mv([0.0, 0.0, 0.0], [0.0, 0.0, 0.1]), end()]  # noqa: E731 - the trial of the first test of this section
    session = lambda run_dir: next(json.loads(x) for x in (run_dir / "experiment_a" / "journal.jsonl").read_text().splitlines() if json.loads(x)["event"] == "frontier_session")  # noqa: E731
    code, sink, astra, term, run_dir = run(tmp_path / "default", ["cpu_fan", "g", "", "", "a", "", "0"], replies())
    rec, _ = record(run_dir)
    assert code == 0 and rec["service_tier"] == "priority" and session(run_dir)["service_tier"] == "priority" and rec["outcome"] == "done"
    assert any("model=gpt-6.2-astra (effort xhigh)" in x for x in term.shown) and not any("standard tier" in x for x in term.shown)
    code, sink, astra, term, run_dir = run(tmp_path / "standard", ["cpu_fan", "g", "", "", "a", "", "0"], replies(), "--no-fast")
    rec, _ = record(run_dir)
    assert code == 0 and rec["service_tier"] is None and session(run_dir)["service_tier"] is None and rec["outcome"] == "done"
    assert any("model=gpt-6.2-astra (effort xhigh, standard tier)" in x for x in term.shown)


def test_a_launch_opens_astra_on_the_fast_tier_unless_no_fast(tmp_path, monkeypatch):
    """Without the tests' transport factory the session calls open_astra itself: with the Fast tier, or with None under --no-fast."""
    opened = []
    monkeypatch.setattr(F, "open_astra", lambda folder, model, effort, service_tier="unset": opened.append((model, effort, service_tier)) or FakeAstra([], None))
    for name, extra in (("default", []), ("standard", ["--no-fast"])):
        sink = {}
        argv = ["--output-root", str(tmp_path / name / "out"), "--run-id", "r1", "--profile-receipt", str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4",
                "--knowledge-dir", str(tmp_path / name / "knowledge"), "--sim", *extra]
        code = F.main(argv, terminal=Term(["cpu_fan", "0"]), sim_sink=sink, sim_overrides={"fast": True, "on_call": None}, sleep=lambda s: None,
                      joystick_factory=lambda: sink.setdefault("joystick", PlacingJoystick(sink, (G, START), False)))
        assert code == 0
    assert opened == [("gpt-6.2-astra", "xhigh", "priority"), ("gpt-6.2-astra", "xhigh", None)]


def test_transport_skips_retried_errors_raises_on_fatal_ones_and_never_returns_a_late_reply(tmp_path):
    img = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(img)
    with transport(tmp_path, "w", ["retry", "fatal"]) as t:
        assert json.loads(t.turn(t.new_thread("a")["thread_id"], "obs", [img])["raw"])["reason"] == "t1"  # willRetry: the turn completes
        with pytest.raises(ProtocolError, match="stream"):
            t.turn(t.new_thread("b")["thread_id"], "obs", [img])
    with transport(tmp_path, "w2", ["late", "ok"], timeout=1.0) as t:
        with pytest.raises(TimeoutError):
            t.turn(t.new_thread("trial_1")["thread_id"], "obs", [img])
        reply = json.loads(t.turn(t.new_thread("trial_2")["thread_id"], "obs", [img])["raw"])  # trial 1's late answer arrives meanwhile
    assert reply["reason"] == "t2"


# ---------------------------------------------------------------------------
# levels 2 and 3, explore, skills (knowledge directory)
# ---------------------------------------------------------------------------

from frontier_disassembly import frontier_knowledge as K  # noqa: E402

STEPS = '''def steps(tcp, mm, n):
    x = tool_axes(tcp)["x"]
    return [{"translation_m": [x[0] * mm / 1000.0, x[1] * mm / 1000.0, 0.0], "rotation_rotvec_rad": [0.0, 0.0, 0.0]} for i in range(int(n))]
'''
DOWN = '''def down(tcp, mm):
    return [{"translation_m": [0.0, 0.0, -mm / 1000.0], "rotation_rotvec_rad": [0.0, 0.0, 0.0]} for i in range(2)]
'''
HOME_Z = 0.30  # the sim TCP height at HOME (A's sim arm, after its +0.10 m lift); explore runs from HOME here, without G


def skill_def(name, code, params):
    return {"name": name, "description": f"{name} skill", "params": [{"name": p, "description": p} for p in params], "code": code,
            "example_args": [{"name": p, "value": 1.0} for p in params]}


def lib_reply(notes="base +x points right in SIDE"):
    return {"notes": notes, "skills": [skill_def("steps", STEPS, ["mm", "n"]), skill_def("down", DOWN, ["mm"])]}


def changes(notes=(), skills=(), remove=()):
    """A level-3 revision: only what changes. ``notes``: (paragraph, text) pairs."""
    return {"notes": [{"paragraph": n, "text": t} for n, t in notes], "skills": list(skills), "remove_skills": list(remove)}


def store(tmp_path, kind="manual", notes="hand-written notes"):
    lib = lib_reply(notes)
    return K.write_library(tmp_path / "knowledge", lib["notes"], lib["skills"], {"kind": kind, "run_id": None, "eval_trial_id": None, "model": None, "effort": None}, 1.0)


def call(name, args, k=None, reason="skill"):
    return {"decision": "SKILL", "translation_m": None, "rotation_rotvec_rad": None, "skill_name": name,
            "skill_args": [{"name": n, "value": v} for n, v in args.items()], "skill_max_moves": k, "reason": reason}


def smv(t, decision="MOVE"):
    return {"decision": decision, "translation_m": t, "rotation_rotvec_rad": [0.0, 0.0, 0.0] if t is not None else None, "skill_name": None,
            "skill_args": None, "skill_max_moves": None, "reason": decision.lower()}


def reflect(revise=False):
    return {"skills_used": [{"name": "steps", "status": "worked_as_is"}], "comment": "fine", "revise_library": revise}


def journal(run_dir):
    return [json.loads(line) for line in (run_dir / "experiment_a" / "journal.jsonl").read_text().splitlines()]


def post_record(run_dir, idx=0, comp="cpu_fan"):
    return json.loads((run_dir / "astra" / "adhoc" / comp / f"trial_{idx:03d}" / F.POST_RECORD_NAME).read_text())


def key_during_moves(box, key, at=1):
    """on_call hook: ``key`` pressed during the ``at``-th trial moveL (key mode), never the HOME lift."""
    seen = []

    def hook(name, kw):
        if name == "move_linear" and box["term"]._phase is not None:
            seen.append(1)
            if len(seen) == at:
                box["term"].pending.append(key)
    return hook


def test_level1_is_unchanged_apart_from_the_image_sizes_and_never_sees_knowledge(tmp_path):
    import hashlib
    # The hashes below are those of earlier versions of the text: undoing the later edits one by one (the rotation limit, the decisions
    # sentence and then_done, the tilt limit, the long-move sentence, the ceiling number) must give each of them back, so nothing else
    # changed.
    assert F.INSTRUCTIONS.count(DEFER_EDIT[0]) == 1 and "occlusion" not in F.INSTRUCTIONS  # no trial text tells it to DEFER for occlusion
    assert all(F.INSTRUCTIONS.count(new) == 1 for new, _ in UNSURE_EDITS) and "occlusion" not in F.skill_instructions("result")
    assert "If occlusion prevents you from judging that clearance, answer DEFER." in F.EXPLORE_INSTRUCTIONS  # explore keeps the careful rule
    assert hashlib.sha256(with_the_earlier_defer_sentences(F.INSTRUCTIONS).encode()).hexdigest() == "be2844c99d7ad3830e8fff7cd4e58a9a56e642b6187c8f3bcc404294b121f8e1"
    assert hashlib.sha256(with_the_earlier_rotation_limits(F.INSTRUCTIONS).encode()).hexdigest() == "ca606f5faae244a52bf37e74c31f0d441d6744aa2a6649b1c3adcd369c1964b5"
    without_decisions = without_the_decision_sentences(with_the_earlier_rotation_limits(F.INSTRUCTIONS))
    assert hashlib.sha256(without_decisions.encode()).hexdigest() == "c4f28a18a7bb91ddd6ccb979d31308a5ea05510a625a4db3d6982ff4d7aeaf40"
    assert hashlib.sha256(without_the_tilt_limit(without_decisions).encode()).hexdigest() == "18cf240f1bad763ecb1689df6c0668ef515cbf0b88ba0dfeaf2f00adacebe0c3"
    without = without_the_tilt_limit(without_decisions).replace(" A longer translation, up to 0.30 m, is allowed when every point of its straight path is at or above the clearance height given at step 0; if none is set, 0.04 m holds for every move.", "")
    assert hashlib.sha256(without.encode()).hexdigest() == "3a7f4303710eeaca85023f555b12ed002e27cda477b1cae87c7043453dc50367"
    assert hashlib.sha256(without.replace("more than 0.08 m above the arm's HOME height", "more than 0.05 m above the arm's HOME height")
                          .encode()).hexdigest() == "320707ce7128d80aaaa157e3e17fa23f79f7dadbd063a84153c666b8b542b3e5"
    assert ("the HOME position. The controller also refuses a move that would turn the tool more than 100 degrees about the vertical from its "
            "orientation at HOME, or tilt the tool's z axis more than 10 degrees from its direction at HOME. A refused move") in F.INTERFACE
    # SCHEMA with then_done
    assert hashlib.sha256(json.dumps(F.SCHEMA, sort_keys=True).encode()).hexdigest() == "b5983a37dc62030538f293a95f4b8200590e95da36980c694ffe37a721b9e726"
    assert F.SCHEMA["required"] == ["decision", "translation_m", "rotation_rotvec_rad", "then_done", "reason"]
    assert F.DEVELOPER_INSTRUCTIONS == ("No tools. No filesystem or robot actions. Use only the supplied images and text. Return the structured decision. "
                                        "Use nothing from outside this conversation: no memory of earlier sessions and no files. Everything you may use is given in it.")
    assert sorted(F.CLEARANCE) == sorted(F.GOALS) and not any("Tolerance" in g or "Move sideways" in g for g in F.GOALS.values())
    assert all(g.endswith(F._DEFER) for g in F.GOALS.values())
    store(tmp_path)
    K.append_experience(tmp_path / "knowledge", {"component": "cpu_fan", "lessons": [{"situation": "s", "mistake": "m", "rule": "secret"}]})
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([0.01, 0, 0]), end()])
    rec, tdir = record(run_dir)
    assert code == 0 and astra.instructions == [F.INSTRUCTIONS] and all(t["schema"] is F.SCHEMA for t in astra.turns) and len(astra.turns) == 2
    first = astra.turns[0]["text"].splitlines()
    assert first[0] == f"GOAL (cpu_fan): {F.GOALS['cpu_fan']}" and len(first) == 4
    assert first[1] == F.NO_CLEARANCE_HEIGHT_LINE == "CLEARANCE HEIGHT: none has been taught."
    assert first[2] == ("OBSERVATION obs00 (step 0; decisions used so far 0; moves used 0 of 25, 25 left). "
                        "Images: 1 = SIDE (1280x720), 2 = WRIST (1280x720, crop rectangle drawn), 3 = WRIST CROP (625x355).")
    assert rec["information"] == {"level": 1, "knowledge_dir": str(tmp_path / "knowledge"), "frozen": False, "library_version": None, "library_sha256": None,
                                  "task_numbers": None, "reference": None, "lessons_given": None, "decision_limit": None,
                                  "astra_input_check": astra.check}
    assert rec["schema"] == "frontier_approach_trial.v3" and rec["kind"] == "trial" and not (tdir / F.POST_RECORD_NAME).exists()


def test_explore_without_G_writes_a_draft_tests_it_and_stores_it(tmp_path):
    replies = [smv([0.0, 0.0, 0.005]), smv(None, "WRITE"), lib_reply(), call("steps", {"mm": 2.0, "n": 3}, k=1), smv(None, "DONE")]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "", "0"], replies)  # no g: explore needs no G
    rec, tdir = record(run_dir)
    assert code == 0 and rec["kind"] == "explore" and rec["outcome"] == "done" and astra.instructions == [F.EXPLORE_INSTRUCTIONS]
    assert "G_evaluator_only" not in rec and "start_vs_G" not in rec and "final_vs_G" not in rec and "auto_success" not in rec  # unrated
    assert F.VERDICT_PROMPT not in term.asked and not (tdir / F.VERDICT_NAME).exists()
    assert rec["bounds_base_m"]["floor_z"] == pytest.approx(HOME_Z - F.EXPLORE_FLOOR_BELOW_START_M) and rec["bounds_base_m"]["floor_rule"] == F.REFUSALS["explore_floor"]
    t = astra.turns
    assert [x["schema"] for x in t] == [F.EXPLORE_SCHEMA_NO_SKILL, F.EXPLORE_SCHEMA_NO_SKILL, F.LIBRARY_SCHEMA, F.EXPLORE_SCHEMA, F.EXPLORE_SCHEMA]
    assert t[0]["text"].startswith(F.EXPLORE_TEXT) and "the safety floor mentioned above is 40 mm below the start height, not near the board surface" in t[0]["text"]
    # the scene line names no component and carries no task description
    assert F.SCENE_TEXT == "SCENE: the board and its parts are real. You are not asked to reach anything; you may use any part as a landmark."
    assert "\n" + F.SCENE_TEXT + "\n" in t[0]["text"] and F.NO_LIBRARY in t[0]["text"] and "GOAL (" not in t[0]["text"]
    assert "Find the CPU fan" not in t[0]["text"] and "cpu_fan" not in t[0]["text"] and not hasattr(F, "SCENES")
    assert "wrist camera on the correct side" not in t[0]["text"] and rec["goal_text"] == F.SCENE_TEXT
    assert t[2] == {"thread": "thread-1", "text": F.LIBRARY_REQUEST, "images": [], "schema": F.LIBRARY_SCHEMA}
    assert "never where anything in this scene is" in F.LIBRARY_REQUEST and F.LIBRARY_REQUEST in F.LIBRARY_FORCED and F.LIBRARY_REQUEST in F.LIBRARY_REVISE
    assert feedback_of(t[3])["previous_move"]["write"] == F.WRITE_ACCEPTED.format(n=2)
    s = rec["steps"][2]["skill"]  # steps: MOVE, WRITE (its library turn belongs to it), SKILL, DONE
    assert s["library"] == "draft" and len(s["computed_moves"]) == 3 and s["to_run"] == 1 and s["executed"] == 1
    assert any("  * 1) MOVE base" in x and "    3) MOVE base" in x and "(not run)" in x for x in term.shown)  # every computed move, the running ones marked
    assert feedback_of(t[4])["previous_move"]["executed"] == 1 and rec["budget_used"] == 3  # MOVE 1 + WRITE 1 + one skill move
    assert rec["totals"]["skill_calls"] == 1 and rec["totals"]["writes"] == 1 and rec["totals"]["library_calls"] == 1
    v1 = K.current_library(tmp_path / "knowledge")
    assert v1["version"] == 1 and v1["library"]["source"]["kind"] == "explore" and v1["library"]["skills"] == lib_reply()["skills"]
    post = post_record(run_dir)
    assert post["kind"] == "explore_library" and post["written_in_episode"] and post["turns"] == [] and post["stored"]["version"] == 1
    assert any("def steps(tcp, mm, n):" in x for x in term.shown) and any(j["event"] == "frontier_knowledge_write" for j in journal(run_dir))


def test_explore_floor_is_stated_and_a_forced_library_follows_the_budget(tmp_path):
    replies = [smv([0.0, 0.0, -0.03]), smv([0.0, 0.0, -0.03]), lib_reply()]  # the second descent ends below start - 40 mm
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "a", "", "0"], replies, "--explore-budget", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "budget_exhausted" and rec["steps"][1]["refused"] == F.REFUSALS["explore_floor"]
    assert feedback_of(astra.turns[1])["previous_move"]["measured_displacement"]["translation_m"] == [0.0, 0.0, -0.03]
    assert astra.turns[2]["text"] == F.LIBRARY_FORCED and post_record(run_dir)["stored"]["version"] == 1


def test_explore_forced_library_after_s(tmp_path):
    box = {}
    term = box["term"] = Term(["cpu_fan", "e", "", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv([0.0, 0.0, 0.005]), lib_reply()], on_call=key_during_moves(box, "s"), term=term)
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "operator_stop" and astra.turns[1]["text"] == F.LIBRARY_FORCED and post_record(run_dir)["stored"]["version"] == 1


def test_s_typed_during_a_write_exchange_ends_the_episode_when_the_exchange_ends(tmp_path):
    box = {}
    term = box["term"] = Term(["cpu_fan", "e", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "WRITE"), lib_reply()], term=term,
                                           on_turn=lambda n: box["term"].pending.append("s") if n == 2 else None)
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "operator_stop" and len(astra.turns) == 2  # no further decision turn
    assert post_record(run_dir)["stored"]["version"] == 1  # the draft written before the stop is stored; no forced turn


def test_explore_sends_problems_back_and_forces_a_library_at_the_end(tmp_path):
    bad = {"notes": "n", "skills": [skill_def("down", "import os\n" + DOWN, ["mm"])]}
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "0"], [smv(None, "DONE"), bad, lib_reply()])
    post = post_record(run_dir)
    assert code == 0 and astra.turns[1]["text"] == F.LIBRARY_FORCED and astra.turns[2]["text"].startswith("The library was rejected: skill 1 (down)")
    assert "(attempt 2 of 3)" in astra.turns[2]["text"] and post["turns"][0]["problems"] and post["stored"]["version"] == 1
    assert [t["kind"] for t in post["turns"]] == ["library", "library"] and post["totals"]["model_calls"] == 2


def test_explore_given_an_existing_library_to_improve(tmp_path):
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "0"], [call("down", {"mm": 5.0}, k=1), smv(None, "DONE"), lib_reply("hand-written notes")])
    rec, _ = record(run_dir)
    t = astra.turns
    assert code == 0 and t[0]["schema"] is F.EXPLORE_SCHEMA and ("CURRENT LIBRARY (version v001). The board may have been moved and turned since it was written. First use it as a trial would and note "
                                                                     'what no longer holds; then revise it so that it holds for every placement you have seen: {"notes": ') in t[0]["text"] and '"example_args"' in t[0]["text"]
    assert rec["steps"][0]["skill"]["library"] == "v001" and rec["steps"][0]["skill"]["executed"] == 1 and rec["information"]["library_version"] == 1
    assert post_record(run_dir)["stored"] == "not stored: equal to the current version v001"


def test_level2_needs_a_library_then_runs_skills_and_reflects_with_the_final_views(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "l", "2", "0"], [], "--level", "2")
    assert code == 0 and astra.threads == [] and any("level 2 needs a library: run e = explore first" in x for x in term.shown)
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    store(tmp2)
    replies = [call("steps", {"mm": 3.0, "n": 2}), smv([0.0, 0.0, 0.004]), smv(None, "DONE"), reflect(revise=True), lib_reply("revised notes")]
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "a", "", "0"], replies, "--level", "2")
    rec, tdir = record(run_dir)
    assert code == 0 and astra.instructions == [F.skill_instructions("manual")] and F.LIBRARY_ORIGIN["manual"] in astra.instructions[0]
    assert [x["schema"] for x in astra.turns[:3]] == [F.SKILL_SCHEMA] * 3 and astra.turns[3]["schema"] is F.REFLECT_SCHEMA
    step0 = astra.turns[0]["text"]
    assert "LIBRARY (version v001): " in step0 and '"example_args"' not in step0 and "TASK NUMBERS" not in step0 and "LESSONS" not in step0
    fb = feedback_of(astra.turns[1])["previous_move"]
    assert fb["skill"]["name"] == "steps" and fb["executed"] == 2 and fb["measured_total_displacement"]["translation_m"][0] == pytest.approx(0.006 * math.cos(math.radians(30)), abs=1e-5)
    assert rec["budget_used"] == 3 and rec["totals"]["moves_executed"] == 3 and rec["totals"]["skill_calls"] == 1 and rec["information"]["library_version"] == 1
    final = [str(tdir / f"final_{v}.png") for v in F.SENT_VIEWS]
    assert astra.turns[3]["images"] == final and astra.turns[3]["text"] == (F.FINAL_VIEWS.format(images=F.images_line(final)) + "\n" + F.REFLECT_TEXT.format(outcome="done"))
    assert astra.turns[4]["images"] == [] and astra.turns[4]["text"] == F.LIBRARY_REVISE  # library turns stay text only
    post = post_record(run_dir)
    assert post["kind"] == "reflect" and post["stored"]["version"] == 2 and K.current_library(tmp2 / "knowledge")["library"]["source"]["kind"] == "reflect"
    assert [t["kind"] for t in post["turns"]] == ["reflect", "library"] and "post_trial_model_time_s" not in rec["totals"]


def test_reflect_revision_is_not_stored_after_a_floor_refusal(tmp_path):
    store(tmp_path)
    replies = [smv([0.0, 0.0, -0.04]), smv(None, "DONE"), reflect(revise=True), lib_reply("revised notes")]  # 30 mm above G: below G - 5 mm
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"] == F.REFUSALS["floor"]
    post = post_record(run_dir)
    assert post["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)" and post["revision"]["notes"] == "revised notes"
    assert K.current_library(tmp_path / "knowledge")["version"] == 1


def test_frozen_at_level2_runs_reflect_but_stores_no_revision(tmp_path):
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), reflect(revise=True), lib_reply("revised")],
                                           "--level", "2", "--freeze-knowledge")
    post = post_record(run_dir)
    assert code == 0 and post["stored"] == "not stored: the knowledge directory is frozen" and post["revision"]["notes"] == "revised"
    assert K.current_library(tmp_path / "knowledge")["version"] == 1


def test_skill_costs_truncation_refusal_and_failure(tmp_path):
    store(tmp_path)
    replies = [call("nope", {}), call("steps", {"mm": 1.0, "n": 3}, k=1), call("down", {"mm": 20.0}), reflect()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--level", "2", "--budget", "4")
    rec, _ = record(run_dir)
    s0, s1, s2 = (rec["steps"][i]["skill"] for i in range(3))
    assert s0["error"] == F.SKILL_UNKNOWN.format(name="nope") and feedback_of(astra.turns[1])["previous_move"]["error"] == s0["error"]
    assert (s0["executed"], s0["measured_total_displacement"]) == (0, None)
    assert (s1["to_run"], s1["executed"]) == (1, 1) and s2["executed"] == 1 and s2["refused"] == F.SKILL_MOVE_REFUSED.format(index=2, why=F.REFUSALS["floor"])
    assert rec["outcome"] == "budget_exhausted" and rec["budget_used"] == 4 and rec["totals"]["moves_refused"] == 1 and post_record(run_dir)["stored"].startswith("nothing")


def test_skill_truncated_by_the_budget_left(tmp_path):
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], [smv([0.0, 0.0, 0.004]), call("steps", {"mm": 1.0, "n": 3}), reflect()],
                                           "--level", "2", "--budget", "2")
    rec, _ = record(run_dir)
    s = rec["steps"][1]["skill"]
    assert (len(s["computed_moves"]), s["to_run"], s["executed"]) == (3, 1, 1) and rec["budget_used"] == 2 and rec["outcome"] == "budget_exhausted"


@pytest.mark.parametrize("answer,outcome,code_want", [("n", "operator_veto", 0), ("q", "operator_abort", A.EXIT_HALT)])
def test_n_and_q_at_a_skill_approval(tmp_path, answer, outcome, code_want):
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", answer, "", "0"], [call("steps", {"mm": 1.0, "n": 2}), reflect()], "--level", "2")
    rec, tdir = record(run_dir)
    assert code == code_want and rec["outcome"] == outcome and moves_in_trial(sink["robot"]) == [] and rec["steps"][0]["skill"]["executed"] == 0
    assert (tdir / F.POST_RECORD_NAME).exists() == (answer == "n")  # q halts before any post-trial turn


def test_s_between_the_moves_of_one_skill_call(tmp_path):
    store(tmp_path)
    box = {}
    term = box["term"] = Term(["cpu_fan", "g", "", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [call("steps", {"mm": 2.0, "n": 4}), reflect()], "--level", "2", on_call=key_during_moves(box, "s"), term=term)
    rec, _ = record(run_dir)
    s = rec["steps"][0]["skill"]
    assert code == 0 and rec["outcome"] == "operator_stop" and len(moves_in_trial(sink["robot"])) == 1 and s["executed"] == 1
    assert s["measured_total_displacement"] is not None and len(s["moves"]) == 1


def test_a_motion_fault_inside_a_skill_call_halts_and_keeps_the_skill_block(tmp_path):
    store(tmp_path)
    box = {}

    def fail_second(name, kw):
        if name == "move_linear" and box["term"]._phase is not None:
            box.setdefault("n", []).append(1)
            if len(box["n"]) == 2:
                raise ConnectionError("rtde link lost")

    term = box["term"] = Term(["cpu_fan", "g", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [call("steps", {"mm": 2.0, "n": 3})], "--level", "2", on_call=fail_second, term=term)
    rec, tdir = record(run_dir)
    s = rec["steps"][0]["skill"]
    assert code == A.EXIT_HALT and rec["outcome"] == "fault_motion" and s["executed"] == 1 and s["measured_total_displacement"] is not None
    assert not (tdir / F.POST_RECORD_NAME).exists() and not (tdir / "experiment_a_reset.json").exists()


def test_the_record_is_on_disk_during_the_post_trial_turn_and_ctrl_c_there_is_recorded(tmp_path):
    store(tmp_path)
    box = {}
    astra = FakeAstra([smv(None, "DONE"), KeyboardInterrupt()])

    def check_files(n):
        if n == 2:  # the REFLECT turn
            tdir = box["run_dir"] / "astra" / "adhoc" / "cpu_fan" / "trial_000"
            box["during"] = ((tdir / F.RECORD_NAME).exists(), (tdir / F.POST_RECORD_NAME).exists())

    astra.on_turn = check_files
    box["run_dir"] = tmp_path / "out" / "run_r1"
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], None, "--level", "2", astra=astra)
    rec, _ = record(run_dir)
    post = post_record(run_dir)
    assert box["during"] == (True, False) and code == A.EXIT_HALT and rec["outcome"] == "done"
    assert post["turns"][0]["kind"] == "reflect" and post["turns"][0]["error"] == "KeyboardInterrupt()" and "stored" not in post


def test_a_malformed_stored_library_is_refused_before_any_motion(tmp_path):
    bad = lib_reply()
    del bad["skills"][0]["description"]
    K.write_library(tmp_path / "knowledge", bad["notes"], bad["skills"], {"kind": "manual"}, 1.0)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan"], [], "--level", "2")
    assert code == A.EXIT_REFUSED and not any(n.startswith("move") for n, _ in sink["robot"].calls)
    tmp2 = tmp_path / "second"
    tmp2.mkdir()

    def drop_malformed(n):  # a hand-written file appears during the session
        K.write_library(tmp2 / "knowledge", bad["notes"], bad["skills"], {"kind": "manual"}, 1.0)

    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "l", "2", "e", "0"], [end()], on_turn=drop_malformed)
    assert code == 0 and len(astra.threads) == 1 and any("level 2 refused: library v001 is malformed: skill 1 (steps): description must be a string" in x for x in term.shown)
    assert any("[EXPLORE] refused, nothing moved: library v001 is malformed" in x for x in term.shown)


def test_level3_builds_on_level2_and_refuses_without_a_library(tmp_path):
    """Isolation A: a level-3 trial (launch-time level 3 too) and `l` -> 3 need the library, exactly as level 2 does; nothing moves."""
    ref = saved_g_folder(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "l", "3", "0"], [], "--level", "3", "--reference-dir", str(ref))
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == [] and not (run_dir / "astra").exists()
    assert "[TRIAL] refused, nothing moved: level 3 builds on level 2: run e = explore first." in term.shown
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "l", "3", "0"], [], "--reference-dir", str(ref))
    assert code == 0 and "level 3 builds on level 2: run e = explore first; level unchanged" in term.shown
    assert not any(e["event"] == "frontier_level" for e in journal(run_dir))
    session = next(e for e in journal(run_dir) if e["event"] == "frontier_session")
    assert session["astra_isolation"] == FakeAstra.isolation and session["developer_instructions"] == F.DEVELOPER_INSTRUCTIONS


def test_level3_task_numbers_lessons_result_turn_and_the_library(tmp_path):
    ref = saved_g_folder(tmp_path)
    store(tmp_path, kind="explore")
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    to_goal = np.subtract(np.add(G[:3], [c * 0.003 - s * -0.004, s * 0.003 + c * -0.004, 0.0]), START[:3]).tolist()
    replies = [smv(to_goal), smv(None, "DONE"), result_reply("rule one"), smv(None, "DONE"), result_reply("rule two")]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "", "", "0"], replies, "--level", "3", "--reference-dir", str(ref),
                                           "--task-numbers")
    (first, tdir), second = record(run_dir, 0), record(run_dir, 1)[0]
    t = astra.turns
    assert code == 0 and astra.instructions == [F.skill_instructions("explore")] * 2 and t[0]["schema"] is F.SKILL_SCHEMA and t[3]["schema"] is F.SKILL_SCHEMA
    assert ("TASK NUMBERS (cpu_fan): Tolerance, as final pose minus goal pose: -5.5 to +5.5 mm along the jaw axis, -8.5 to +8.5 mm across it, and "
            "-0.5 to +0.5 mm in height relative to the goal. The tool's turn about the vertical must stay within 90 degrees of its turn at the goal "
            "pose; a pose turned 180 degrees is a failure. The tool may tilt at most 5 degrees away from its orientation at the "
            "goal pose. For this target, along and across the jaw axis refer to your own final jaw axis. "
            + F.CLEARANCE["cpu_fan"]) in t[0]["text"] and F.NO_LESSONS in t[0]["text"]  # the config region, widened by 0.5 mm
    assert "LIBRARY (version v001)" in t[0]["text"] and first["information"]["library_version"] == second["information"]["library_version"] == 1
    assert t[2]["schema"] is F.RESULT_SCHEMA and t[2]["text"].startswith("FINAL POSE (measured at rest after the trial ended). Images: 1 = SIDE (1280x720)")
    assert t[2]["images"] == [str(tdir / f"final_{v}.png") for v in F.SENT_VIEWS]
    assert "dx +3.0 mm, dy -4.0 mm, dz " in t[2]["text"] and "Sign convention: each value is final minus goal." in t[2]["text"]
    assert F.X_AXIS_OWN in t[2]["text"] and F.X_AXIS_GOAL not in t[2]["text"]  # cpu_fan: judged along / across the final jaw axis
    assert ("yaw +0.0 deg, tilt 0.0 deg, total distance 5.0 mm. Position: inside the success region. Rotation: within the limits. You used 2 "
            "decisions; fewer is better.") in t[2]["text"]
    assert post_record(run_dir, 0)["turns"][0]["reply"]["lessons"][0]["rule"] == "rule one"
    assert '"rule": "rule one"' in t[3]["text"] and second["information"]["lessons_given"][0]["rule"] == "rule one" and "LIBRARY (version v001)" in t[3]["text"]
    assert [les["rule"] for les in K.latest_lessons(tmp_path / "knowledge", "cpu_fan")] == ["rule two"] and post_record(run_dir, 1)["kind"] == "result"
    rows = [json.loads(line) for line in (tmp_path / "knowledge" / "experience.jsonl").read_text().splitlines()]
    assert [r["eval_trial_id"] for r in rows] == [first["eval_trial_id"], second["eval_trial_id"]] and rows[0]["final_vs_G"]["dx_mm"] == pytest.approx(3.0)


def test_frozen_knowledge_refuses_explore_records_post_trial_turns_and_writes_nothing(tmp_path):
    ref = saved_g_folder(tmp_path)
    store(tmp_path)
    before = sorted(p.relative_to(tmp_path) for p in (tmp_path / "knowledge").rglob("*"))
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "e", "", "", "0"], [smv(None, "DONE"), result_reply()], "--level", "3",
                                           "--reference-dir", str(ref), "--freeze-knowledge")
    rec, _ = record(run_dir)
    post = post_record(run_dir)
    assert code == 0 and any("frozen" in x and "[EXPLORE] refused" in x for x in term.shown) and len(astra.threads) == 1
    assert rec["information"]["frozen"] is True and post["stored"] == "not stored: the knowledge directory is frozen"
    assert post["turns"][0]["reply"] == result_reply() and sorted(p.relative_to(tmp_path) for p in (tmp_path / "knowledge").rglob("*")) == before


def test_the_result_text_sign_convention_matches_golden_pose():
    """RESULT_TEXT: final minus goal; x = G's tool +x projected horizontally; y = 90 deg counter-clockwise from x seen from above; z up;
    yaw counter-clockwise seen from above positive (golden_pose.error_vs_golden = experiment_b._tool_mm with G's yaw)."""
    R = pose6_to_matrix(G)[:3, :3]
    xh = np.array([R[0, 0], R[1, 0], 0.0]) / math.hypot(R[0, 0], R[1, 0])
    yh = np.cross([0.0, 0.0, 1.0], xh)
    for d, key in ((xh, "dx_mm"), (yh, "dy_mm"), (np.array([0.0, 0.0, 1.0]), "dz_mm")):
        e = F.vs_golden(G, [*np.add(G[:3], 0.003 * d), *G[3:]])
        assert e[key] == pytest.approx(3.0, abs=1e-6) and e["dist_mm"] == pytest.approx(3.0, abs=1e-6)
    assert F.vs_golden(G, down_pose(G[:3], 40.0))["yaw_deg"] == pytest.approx(10.0)
    assert "each value is final minus goal" in F.RESULT_TEXT and "90 degrees counter-clockwise from x seen from above" in F.RESULT_TEXT


def test_transport_ignores_a_faulted_turns_late_completion_on_the_same_thread(tmp_path):
    """After a failed turn the server completes it (interrupted); the next turn on that thread must not take it."""
    img = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(img)
    with transport(tmp_path, "w", ["fatal", "ok"]) as t:
        th = t.new_thread("trial")["thread_id"]
        with pytest.raises(ProtocolError, match="stream"):
            t.turn(th, "obs", [img])
        assert json.loads(t.turn(th, "obs", [img])["raw"]) == {"decision": "DEFER", "translation_m": None, "rotation_rotvec_rad": None, "then_done": None,
                                                              "reason": "t1"}


# ---------------------------------------------------------------------------
# the explore start gate, its wording, a fault inside a skill call
# ---------------------------------------------------------------------------


def test_explore_gate_states_the_floor_and_cancel_moves_nothing(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "0", "0"], [])
    gate = next(a for a in term.asked if a.startswith("[EXPLORE] Astra may descend"))
    assert code == 0 and gate == F.EXPLORE_GATE.format(floor_z=HOME_Z - 0.04, start_z=HOME_Z) and "floor z = 0.2600 m (start z = 0.3000 m)" in gate
    assert astra.threads == [] and not (run_dir / "astra").exists() and sink["robot"].count("set_gripper") == 1  # only the initial HOME's gripper
    assert moves_in_trial(sink["robot"]) == [] and any("[EXPLORE] cancelled, nothing moved." in x for x in term.shown)


def test_explore_is_refused_from_a_start_too_close_above_a_taught_G(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "e", "0"], [])  # the usual start: 30 mm above G
    assert code == 0 and astra.threads == [] and not any(a.startswith("[EXPLORE] Astra may descend") for a in term.asked)
    assert any(x == F.EXPLORE_TOO_LOW.format(mm=30.0, component="cpu_fan", min_mm=35.0) for x in term.shown)
    assert "this start is only 30 mm above G for cpu_fan; exploration could descend into the target. Joystick a higher start (2), at least 35 mm above G." in F.EXPLORE_TOO_LOW.format(mm=30.0, component="cpu_fan", min_mm=35.0)
    assert [j for j in journal(run_dir) if j["event"] == "frontier_explore_refused"][0]["start_above_G_mm"] == pytest.approx(30.0)


def test_explore_runs_from_a_start_far_enough_above_a_taught_G(tmp_path):
    high = [G[0] + 0.02, G[1] - 0.01, G[2] + 0.04, *G[3:]]  # 40 mm above G: floor G - 0 mm >= G - 5 mm
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "e", "", "", "0"], [smv(None, "DONE"), lib_reply()], poses=(G, high))
    rec, _ = record(run_dir)
    assert code == 0 and rec["kind"] == "explore" and rec["bounds_base_m"]["floor_z"] == pytest.approx(G[2]) and "G_evaluator_only" not in rec
    assert "the safety floor mentioned above is 40 mm below the start height, not near the board surface." in astra.turns[0]["text"]


def test_the_final_pose_line_says_when_the_arm_did_not_settle(tmp_path):
    rec = {"final_images": {v: f"final_{v}.png" for v in F.SENT_VIEWS}, "final_settle": {"ok": False}}
    for v in F.SENT_VIEWS:
        Image.new("RGB", (8, 8)).save(tmp_path / f"final_{v}.png")
    line, _ = F.FrontierSession._final_views(None, rec, tmp_path)
    assert line.startswith("FINAL POSE (after the trial ended; the arm did not confirm settling). Images: 1 = SIDE (8x8)")
    rec["final_settle"]["ok"] = True
    assert F.FrontierSession._final_views(None, rec, tmp_path)[0].startswith("FINAL POSE (measured at rest after the trial ended).")


def test_reflect_revision_is_not_stored_after_a_floor_refusal_inside_a_skill_call(tmp_path):
    store(tmp_path)
    replies = [call("down", {"mm": 40.0}), smv(None, "DONE"), reflect(revise=True), lib_reply("revised notes")]  # move 1: 30 mm above G, down 40
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], replies, "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["skill"]["refused"] == F.SKILL_MOVE_REFUSED.format(index=1, why=F.REFUSALS["floor"])
    assert post_record(run_dir)["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)"
    assert K.current_library(tmp_path / "knowledge")["version"] == 1


# ---------------------------------------------------------------------------
# taught success region, rotation in the verdict, auto_success, operator verdict, generated level-3 tolerance
# ---------------------------------------------------------------------------


def near_G(dx=0.0, dy=0.0, dz=0.0, yaw=0.0, tilt=0.0):
    """G moved by (dx, dy, dz) mm in G's horizontal tool frame, turned by ``yaw`` degrees about base Z, tilted ``tilt`` degrees about tool x."""
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    T = pose6_to_matrix(G)
    T[:3, :3] = rotation_about_axis([0, 0, 1], math.radians(yaw)) @ T[:3, :3] @ rotation_about_axis([1, 0, 0], math.radians(tilt))
    T[:3, 3] = np.add(G[:3], [(c * dx - s * dy) / 1000.0, (s * dx + c * dy) / 1000.0, dz / 1000.0])
    return matrix_to_pose6(T).tolist()


def own_words(e):
    """What golden_pose.verdict appends for an OWN_JAW_FRAME component (cpu_fan): the x / y the position was judged with."""
    return f" [position judged along / across the final jaw axis: dx {e['dx_own_mm']:+.1f} dy {e['dy_own_mm']:+.1f} mm]"


def to(pose):
    """The MOVE translation from START to ``pose`` (base frame, metres)."""
    return np.subtract(pose[:3], START[:3]).tolist()


def taught(comp, n=1, run_id="older_run", sim=False, **region):
    """A stored region file with the fields the verdict reads (``teach_region`` also stores the raw poses, G and more)."""
    A.write_json((sim_dir() if sim else GP.REGIONS_DIR) / comp / f"r{n:03d}.json", {"schema": GP.REGION_SCHEMA, "id": f"r{n:03d}", "run_id": run_id, **region})


PENTAGON = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [2.0, 5.0], [0.0, 3.0]]  # a five-sided outline with a pointed corner, as for the cpu


def test_region_from_taught_poses_only_highest_number_is_current_and_config_is_the_fallback(tmp_path):
    vs = [{"vs_G": GP.error_vs_golden(G, near_G(*p))} for p in ((2.0, 1.0, 0.5), (5.0, 3.0, 1.0))]
    box = GP.region_from(vs, "box")  # G is NOT added: the region is the taught poses only
    assert box["shape"] == "box" and [box["bounds_mm"][a] for a in ("x", "y", "z")] == [
        pytest.approx([2.0, 5.0], abs=1e-9), pytest.approx([1.0, 3.0], abs=1e-9), pytest.approx([0.5, 1.0], abs=1e-9)]
    assert GP.golden_words(box) == "outside the region: x by 2.0 mm, y by 1.0 mm, z by 0.5 mm" and GP.region_from(vs[:1], "box") is None
    e = GP.error_vs_golden(G, near_G(1.0, 1.0, 1.5))  # dz +1.5: outside the config cpu_fan z (0 +- 0.5)
    assert GP.active_region("cpu_fan")["source"] == "config" and not GP.in_region("cpu_fan", e)
    for n, z in ((1, [-1.0, 1.0]), (2, [-1.0, 2.0])):
        taught("cpu_fan", n, shape="box", bounds_mm={"x": [-1.0, 4.0], "y": [-6.0, 2.0], "z": z})
    reg = GP.active_region("cpu_fan")
    assert (reg["source"], reg["id"], reg["run_id"], reg["bounds_mm"]["z"]) == ("taught", "r002", "older_run", (-1.0, 2.0))
    assert GP.in_region("cpu_fan", e) and GP.verdict("cpu_fan", e)["words"] == "position INSIDE, rotation OK" + own_words(e) and GP.judge_label("cpu_fan", e) == "READY"
    (GP.REGIONS_DIR / "cpu_fan").rename(tmp_path / "moved_away")  # the doc's way back to the config region
    assert GP.verdict("cpu_fan", e) == {"in_region": False, "rotation_ok": True, "words": "position OUTSIDE (dz +1.5 mm), rotation OK" + own_words(e)}


def test_prism_region_outline_from_taught_poses_and_its_verdict_with_the_margin():
    vs = [{"vs_G": {"dx_mm": x, "dy_mm": y, "dz_mm": z}} for x, y, z in ((0, 0, 0), (4, 0, 1), (4, 3, 2), (2, 5, 1), (0, 3, 0), (2, 2, 1))]
    prism = GP.region_from(vs, "prism")  # (2, 2) lies inside: not a corner
    assert prism == {"shape": "prism", "outline_mm": PENTAGON, "bounds_mm": {"x": [0, 4], "y": [0, 5], "z": [0, 2]}}
    assert GP.region_from(vs[:2], "prism") is None and GP.region_from([{"vs_G": {"dx_mm": t, "dy_mm": t, "dz_mm": 0}} for t in (0, 1, 2)], "prism") is None
    taught("cpu", shape="prism", outline_mm=PENTAGON, bounds_mm={"x": [0.0, 4.0], "y": [0.0, 5.0], "z": [0.0, 2.0]})
    assert GP.region_bounds_mm("cpu") == {"x": (0.0, 4.0), "y": (0.0, 5.0), "z": (0.0, 2.0)}  # the outline's ranges, for display
    for pose, inside, words in ((near_G(2.0, 2.0, 1.0), True, "position INSIDE"),
                                (near_G(3.5, 3.8, 1.0), True, "position INSIDE"),  # 0.2 mm outside the outline: within the 0.5 mm margin
                                (near_G(3.8, 4.5, 1.0), False, "position OUTSIDE (dx +3.8 dy +4.5 mm, 0.9 mm outside the outline)"),  # in the ranges
                                (near_G(2.0, 2.0, 3.0), False, "position OUTSIDE (dz +3.0 mm)")):
        e = GP.error_vs_golden(G, pose)
        v = GP.verdict("cpu", e)
        assert (v["in_region"], GP.in_region("cpu", e), GP.judge_label("cpu", e) == "READY", v["words"]) == (inside, inside, inside, words + ", rotation OK")


@pytest.mark.parametrize("comp,pose,ok,words", [
    ("cpu_fan", near_G(yaw=60.0), True, "rotation OK"),  # cpu_fan: 90 degrees
    ("cpu_fan", near_G(yaw=120.0), False, "rotation OUTSIDE (yaw +120.0 deg)"),
    ("ram", near_G(yaw=30.0), False, "rotation OUTSIDE (yaw +30.0 deg)"),
    ("ram", near_G(yaw=180.0), False, "rotation OUTSIDE (yaw -180.0 deg)"),  # no folding: turned 180 degrees is a failure
    ("ram", near_G(yaw=183.0), False, "rotation OUTSIDE (yaw -177.0 deg)"),
    ("cpu", near_G(yaw=180.0), False, "rotation OUTSIDE (yaw -180.0 deg)"),
    ("connector", near_G(yaw=-6.0), False, "rotation OUTSIDE (yaw -6.0 deg)"),
    ("cpu_fan", near_G(tilt=6.0), False, "rotation OUTSIDE (tilt 6.0 deg)"),  # tilt: every component
    ("graphic_card", near_G(yaw=6.0, tilt=6.0), False, "rotation OUTSIDE (yaw +6.0 deg, tilt 6.0 deg)"),
    ("cpu", near_G(yaw=4.0, tilt=4.0), True, "rotation OK"),
])
def test_rotation_limits_plain_yaw_and_tilt_for_every_component(comp, pose, ok, words):
    e = GP.error_vs_golden(G, pose)
    v = GP.verdict(comp, e)
    assert v["rotation_ok"] is ok and v["words"] == "position INSIDE, " + words + (own_words(e) if comp in GP.OWN_JAW_FRAME else "") and v["in_region"] is True


GOAL = near_G(3.0, -4.0, 0.0)


@pytest.mark.parametrize("replies,extra,outcome,success,words", [
    ([mv(to(GOAL)), end()], (), "done", True, "position INSIDE, rotation OK, declared DONE -> SUCCESS"),
    ([mv(to(GOAL)), end("DEFER")], (), "defer", False, "position INSIDE, rotation OK, not declared DONE (defer) -> FAIL"),
    ([mv(to(GOAL))], ("--budget", "1"), "budget_exhausted", False, "position INSIDE, rotation OK, not declared DONE (budget_exhausted) -> FAIL"),
    ([mv(to(near_G(3.0, -4.0, 3.0))), end()], (), "done", False, "position OUTSIDE (dz +3.0 mm), rotation OK, declared DONE -> FAIL"),
    ([mv(to(GOAL), [0.12, 0.0, 0.0]), end()], (), "done", False, "position INSIDE, rotation OUTSIDE (tilt 6.9 deg), declared DONE -> FAIL"),
])
def test_auto_success_needs_a_declared_done_and_position_and_rotation(tmp_path, replies, extra, outcome, success, words):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, *extra)
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == outcome and rec["auto_success"] is success
    own = own_words(rec["final_vs_G"])  # cpu_fan: the verdict words end with the own-frame x / y, before "declared ..."
    line = words.replace(", declared", own + ", declared").replace(", not declared", own + ", not declared")
    assert any(x.startswith(f"[RESULT] cpu_fan {outcome}: ") and f"\n    {line}  (" in x for x in term.shown)
    end_row = next(j for j in journal(run_dir) if j["event"] == "frontier_trial_end")
    assert end_row["auto_success"] is success and end_row["final_rotation_ok"] is ("OUTSIDE (tilt" not in words)


def test_operator_verdict_comes_after_the_record_and_before_the_post_trial_turn_and_never_reaches_astra(tmp_path):
    store(tmp_path)
    tdir = tmp_path / "out" / "run_r1" / "astra" / "adhoc" / "cpu_fan" / "trial_000"
    seen = {}

    def on_turn(n):
        if n == 3:  # the REFLECT turn
            seen["files"] = ((tdir / F.RECORD_NAME).is_file(), (tdir / F.VERDICT_NAME).is_file())

    term = Term(["cpu_fan", "g", "", "a", "", "0"], verdicts=["7", "1"])
    replies = [smv(to(GOAL)), smv(None, "DONE"), reflect()]
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "2", on_turn=on_turn, term=term)
    rec, _ = record(run_dir)
    row = json.loads((tdir / F.VERDICT_NAME).read_text())
    assert code == 0 and seen["files"] == (True, True) and "invalid choice: press 1, 2 or Enter" in term.shown
    assert (row["schema"], row["verdict"], row["input_closed"], row["auto_success"]) == (F.VERDICT_SCHEMA, "success", False, True)
    assert [j["verdict"] for j in journal(run_dir) if j["event"] == "frontier_operator_verdict"] == ["success"]
    assert term.asked.index(F.VERDICT_PROMPT) < next(i for i, a in enumerate(term.asked) if "return to the trial start" in a)
    assert not [k for k in rec if "verdict" in k] and not any("verdict" in t["text"].lower() for t in astra.turns)  # never sent to Astra


def test_r_teaches_the_region_from_boundary_poses_and_the_next_trial_is_scored_with_it(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "r", "0"], [])
    assert code == 0 and "[TEACH REGION] no G for cpu_fan in this session: teach G first (g)." in term.shown and not sim_dir().exists()
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    target = near_G(2.0, -3.0, 1.5)  # dz +1.5: a FAIL with the config region (z 0 +- 0.5), inside the taught one
    poses = (G, START, near_G(4.0, 0.0, 2.0), near_G(0.0, -6.0, -1.0), START)  # g; its new start; r: two boundary poses, then the new start
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "r", "", "0", "", "a", "", "0"], [mv(to(target)), end()], poses=poses)
    reg = json.loads((sim_dir() / "cpu_fan" / "r001.json").read_text())
    assert code == 0 and reg["schema"] == GP.REGION_SCHEMA and reg["golden"]["id"] == "g001_cpu_fan" and len(reg["poses"]) == 2
    assert [reg["bounds_mm"][a] for a in ("x", "y", "z")] == [pytest.approx([0.0, 4.0], abs=1e-6), pytest.approx([-6.0, 0.0], abs=1e-6), pytest.approx([-1.0, 2.0], abs=1e-6)]
    assert reg["poses"][0]["vs_G"]["dz_mm"] == pytest.approx(2.0, abs=1e-6) and reg["poses"][1]["tcp_pose"] == pytest.approx(poses[3])
    assert term.asked.count(GP.NEXT_POSE_PROMPT) == 2
    assert "| region config |" in term.asked[1] and any("| region r001 (this session) |" in a for a in term.asked[2:])
    assert reg["shape"] == "box" and reg["golden_position"] == "inside the region" and "[TEACH REGION] g001_cpu_fan lies inside the region." in term.shown
    assert any(j["event"] == "success_region_taught" and j["id"] == "r001" for j in journal(run_dir))
    rec, _ = record(run_dir)
    assert rec["success_region"]["source"] == "taught" and rec["success_region"]["id"] == "r001" and rec["start"]["start_id"] != "start_000_home"
    assert rec["final_vs_G"]["dz_mm"] == pytest.approx(1.5, abs=1e-6) and rec["auto_success"] is True


def test_the_level3_tolerance_sentence_follows_the_taught_region(tmp_path):
    taught("ram", shape="box", bounds_mm={"x": [-3.0, 4.0], "y": [-20.0, 25.0], "z": [-1.0, 2.0]})
    assert F.task_numbers("ram") == (
        "Tolerance, as final pose minus goal pose: -3.5 to +4.5 mm along the jaw axis, -20.5 to +25.5 mm across it, and -1.5 to +2.5 mm in height "
        "relative to the goal. The tool's turn about the vertical must stay within 5 degrees of its turn at the goal pose; a pose turned 180 "
        "degrees is a failure. The tool may tilt at most 5 degrees away from its orientation at the goal pose. Move sideways only at least about "
        "19 mm above the goal height, then descend vertically.")
    assert "Too far toward tool -x collides with the card." in F.task_numbers("graphic_card") and "within 90 degrees" in F.task_numbers("cpu_fan")


def test_r_for_the_cpu_teaches_a_prism_from_three_poses_not_on_one_line(tmp_path):
    poses = (G, START, near_G(0.0, 0.0, 0.0), near_G(4.0, 0.0, 1.0), near_G(2.0, 5.0, 2.0), START)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu", "g", "r", "", "", "0", "0"], [], poses=poses)
    reg = json.loads((sim_dir() / "cpu" / "r001.json").read_text())
    assert code == 0 and reg["shape"] == "prism" and len(reg["poses"]) == 3 and reg["golden_position"] == "inside the region"
    assert reg["outline_mm"] == [pytest.approx(c, abs=1e-6) for c in ([0.0, 0.0], [4.0, 0.0], [2.0, 5.0])]
    assert reg["bounds_mm"]["z"] == pytest.approx([0.0, 2.0], abs=1e-6) and any("| region r001 (this session) |" in a for a in term.asked)
    assert GP.active_region("cpu")["shape"] == "prism"


def test_r_with_too_few_poses_stores_nothing_and_g_outside_the_region_is_reported_without_blocking(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "r", "0", "0"], [], poses=(G, START, near_G(1.0, 1.0, 0.0), START))
    assert code == 0 and "[TEACH REGION] a box region needs at least 2 poses; 1 recorded: nothing stored." in term.shown
    assert not sim_dir().exists() and any(x.startswith("[TEACH REGION] The arm stays at the last boundary pose") for x in term.shown)
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    poses = (G, START, near_G(2.0, 1.0, 0.5), near_G(5.0, 3.0, 1.0), START)
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "r", "", "0", "0"], [], poses=poses)
    assert code == 0 and (sim_dir() / "cpu_fan" / "r001.json").is_file()
    assert ("[TEACH REGION] g001_cpu_fan lies outside the region: x by 2.0 mm, y by 1.0 mm, z by 0.5 mm. Teach G again or teach the region "
            "again.") in term.shown


def test_the_menu_header_says_where_the_active_region_comes_from(tmp_path):
    taught("cpu_fan", run_id="r_earlier", sim=True, shape="box", bounds_mm={"x": [-1.0, 4.0], "y": [-6.0, 2.0], "z": [-1.0, 2.0]})
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "0"], [])
    assert code == 0 and "| region r001 (from run r_earlier) |" in term.asked[1]


def test_no_text_folds_the_yaw_and_every_goal_states_the_camera_side():
    e = GP.error_vs_golden(G, near_G(yaw=183.0))
    assert "yaw=-177.0 deg  tilt=" in F.error_words(e) and "folded" not in F.error_words(e)
    text = F.result_text("done", e, True, False)
    assert "yaw -177.0 deg, tilt 0.0 deg" in text and "Rotation: outside the limits." in text and "folded" not in text
    assert ("yaw is the turn of your final jaw axis relative to the goal's, counter-clockwise seen from above positive, from -180 to +180 degrees; "
            "a pose turned 180 degrees is a failure.") in F.RESULT_TEXT
    for comp, goal in F.GOALS.items():
        tn = F.task_numbers(comp)
        assert "a pose turned 180 degrees is a failure" in tn and not any(w in tn for w in ("folded", "counts as the same", "Any yaw"))
        assert goal.endswith(F._START + " The core of the task: bring the gripper to the pose you believe is the goal pose and declare DONE there; "
                             "where you stop is what is measured. Not seeing the last stretch clearly is no reason to DEFER or to stop short: with "
                             "the decisions you have, end at the pose you believe is the goal pose. A light contact of the fingertips with the "
                             "target itself is acceptable in a trial. DEFER only when the target itself cannot be found, or when every way on "
                             "would carry a finger sideways into a taller part.")
        assert "small vertical steps" not in goal  # that sentence made the library finish 4 mm per decision
        assert "occlusion" not in goal
        assert "If occlusion prevents you from judging the clearance, DEFER" not in goal
    assert "The jaw direction is free" not in F.GOALS["cpu_fan"] and "Any yaw" not in F.GOALS["cpu_fan"]
    # the direction of the wrist camera is given by the target's own parts
    assert "face the wrist camera along the lever from its pivot toward its hooked free end" in F.GOALS["cpu"]
    assert "the wrist camera facing the bracket's connector openings" in F.GOALS["graphic_card"]
    assert "Face the wrist camera lengthwise along the stick's top edge" in F.GOALS["ram"] and "choose the one nearer the CPU fan" in F.GOALS["ram"]
    assert "Face the wrist camera toward the plug from the side where the wires emerge" in F.GOALS["connector"]


def test_the_level3_tolerance_sentence_of_a_prism_names_the_outline_corners(tmp_path):
    taught("cpu", shape="prism", outline_mm=PENTAGON, bounds_mm={"x": [0.0, 4.0], "y": [0.0, 5.0], "z": [0.0, 2.0]})
    assert F.task_numbers("cpu") == (
        "Tolerance, as final pose minus goal pose: seen from above, the position must lie inside the outline with the corners (+0.0, +0.0), "
        "(+4.0, +0.0), (+4.0, +3.0), (+2.0, +5.0), (+0.0, +3.0) (each pair is mm along the jaw axis, then mm across it), or within 0.5 mm of "
        "that outline, and -0.5 to +2.5 mm in height relative to the goal. The tool's turn about the vertical must stay within 5 degrees of its "
        "turn at the goal pose; a pose turned 180 degrees is a failure. The tool may tilt at most 5 degrees away from its orientation at the goal "
        "pose. Keep the rest of the approach strictly above the goal. Move sideways only at least about 4 mm above the goal height, then "
        "descend vertically.")


# ---------------------------------------------------------------------------
# the turn about the vertical: at most 100 degrees from HOME (the sim HOME has yaw 0), and the start check against G
# ---------------------------------------------------------------------------

TURN = '''def turn(tcp, deg):
    return [{"translation_m": [0.0, 0.0, 0.0], "rotation_rotvec_rad": [0.0, 0.0, deg * math.pi / 180.0]}]
'''
REFUSED_101 = "the target would be turned 101 degrees about the vertical from the HOME orientation; the limit is 100"


def at_yaw(pose, yaw):
    """``pose``'s position with the tool pointing down, turned ``yaw`` degrees about the vertical from HOME's orientation."""
    return down_pose(pose[:3], yaw)


def turn_move(deg, explore=False):
    r = [0.0, 0.0, math.radians(deg)]
    return {**smv([0.0, 0.0, 0.0]), "rotation_rotvec_rad": r} if explore else mv([0.0, 0.0, 0.0], r)


def test_a_move_turned_more_than_100_degrees_from_home_is_refused_and_counts_while_a_start_at_92_still_translates(tmp_path):
    G95 = at_yaw(G, 95.0)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], [turn_move(6.0), turn_move(4.0), end()], poses=(G95, at_yaw(START, 95.0)))
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"] == REFUSED_101 and REFUSED_101 in astra.turns[1]["text"]
    assert (rec["totals"]["moves_refused"], rec["totals"]["moves_executed"], rec["budget_used"]) == (1, 1, 2)
    assert F.yaw_turn_deg(rec["final_measured"]["tcp_pose"], rec["bounds_base_m"]["home_tcp"]) == pytest.approx(99.0, abs=0.05)
    assert rec["bounds_base_m"]["max_yaw_from_home_deg"] == 100.0
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    G92 = at_yaw(G, 92.0)
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "a", "", "0"], [mv([0.005, 0.0, 0.0]), end()], poses=(G92, at_yaw(START, 92.0)))
    rec, _ = record(run_dir)
    assert code == 0 and (rec["totals"]["moves_refused"], rec["totals"]["moves_executed"]) == (0, 1)


def test_the_turn_limit_applies_to_every_move_of_a_skill_call(tmp_path):
    K.write_library(tmp_path / "knowledge", "notes", [skill_def("turn", TURN, ["deg"])], {"kind": "manual", "run_id": None, "eval_trial_id": None,
                                                                                         "model": None, "effort": None}, 1.0)
    G95 = at_yaw(G, 95.0)
    replies = [call("turn", {"deg": 6.0}), call("turn", {"deg": 4.0}), smv(None, "DONE"), reflect()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--level", "2", poses=(G95, at_yaw(START, 95.0)))
    rec, _ = record(run_dir)
    first, second = rec["steps"][0]["skill"], rec["steps"][1]["skill"]
    assert code == 0 and first["moves"][0]["refused"] == "move 1: " + REFUSED_101 and first["executed"] == 0 and second["executed"] == 1
    assert (rec["totals"]["moves_refused"], rec["totals"]["moves_executed"], rec["budget_used"]) == (1, 1, 2)


def test_the_turn_limit_applies_in_explore(tmp_path):
    replies = [turn_move(6.0, explore=True), turn_move(4.0, explore=True), smv(None, "DONE"), lib_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "e", "", "a", "", "0"], replies, poses=(at_yaw(START, 95.0),))  # no G: none needed
    rec, _ = record(run_dir)
    assert code == 0 and rec["kind"] == "explore" and rec["steps"][0]["refused"] == REFUSED_101
    assert (rec["totals"]["moves_refused"], rec["totals"]["moves_executed"]) == (1, 1)


def test_a_trial_whose_start_is_turned_more_than_90_degrees_from_g_is_refused_before_astra(tmp_path):
    Gm = at_yaw(G, -30.0)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "0"], [], poses=(Gm, at_yaw(START, 65.0)))  # 95 degrees from G
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == [] and not (run_dir / "astra").exists()
    assert "[TRIAL] refused, nothing moved: the start is turned more than 90 degrees from G (+95 degrees about the vertical): joystick a new start (2)." in term.shown
    assert [j["turn_from_G_deg"] for j in journal(run_dir) if j["event"] == "frontier_start_turned"] == [pytest.approx(95.0)]
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [end("DEFER")], poses=(Gm, at_yaw(START, 55.0)))  # 85 degrees: runs
    assert code == 0 and record(run_dir)[0]["outcome"] == "defer"


def test_a_region_taught_under_sim_is_never_seen_by_a_live_session(tmp_path):
    """A --sim session reads and writes success_regions_sim; a live session (set_session_mode(live=True) at its start) never reads it."""
    poses = (G, START, near_G(4.0, 0.0, 2.0), near_G(0.0, -6.0, -1.0), START)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "r", "", "0", "0"], [], poses=poses)
    assert code == 0 and GP.SIM_REGIONS is True and (sim_dir() / "cpu_fan" / "r001.json").is_file() and not GP.REGIONS_DIR.exists()
    assert GP.active_region("cpu_fan")["id"] == "r001" and GP.regions_dir() == sim_dir()  # the simulated session uses it
    GP.set_session_mode(live=True)  # what a live FrontierSession / NearSession does at its start
    assert GP.regions_dir() == GP.REGIONS_DIR and GP.active_region("cpu_fan")["source"] == "config"


def test_a_start_turned_beyond_the_100_degree_limit_from_home_is_refused_before_astra(tmp_path):
    """A start beyond the limit would only collect refusals, so trial and explore refuse it up front."""
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "0"], [], poses=(at_yaw(G, 111.0), at_yaw(START, 111.0)))
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == [] and not (run_dir / "astra").exists()
    assert ("[TRIAL] refused, nothing moved: the start is turned 111 degrees about the vertical from HOME, beyond the 100 degree limit: "
            "joystick a new start (2) within the limit (and teach G within it).") in term.shown
    assert [(j["kind"], round(j["turn_from_home_deg"])) for j in journal(run_dir) if j["event"] == "frontier_start_beyond_home_turn"] == [("trial", 111)]
    tmp2, tmp3 = tmp_path / "second", tmp_path / "third"
    tmp2.mkdir()
    tmp3.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "2", "e", "0"], [], poses=(at_yaw(START, 111.0),))  # explore: refused before its gate
    assert code == 0 and astra.threads == [] and any(x.startswith("[EXPLORE] refused, nothing moved: the start is turned 111 degrees") for x in term.shown)
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "g", "", "", "0"], [end("DEFER")], poses=(at_yaw(G, 99.0), at_yaw(START, 99.0)))
    assert code == 0 and record(run_dir)[0]["outcome"] == "defer"  # 99 degrees: the trial runs


# ---------------------------------------------------------------------------
# L34 (donor event home_and_save) in every joystick step: go to the home, the home is the start, the session goes on; h; listed choices
# ---------------------------------------------------------------------------


def teleop_watch():
    """on_call hook recording every move_linear / move_joints issued while a donor TeleopThread is alive (there must be none)."""
    alive = []

    def hook(name, kw):
        if name in ("move_linear", "move_joints") and any(type(t).__name__ == "TeleopThread" and t.is_alive() for t in threading.enumerate()):
            alive.append(name)
    return alive, hook


def motions_after(sink, event):
    return [(n, kw) for n, kw in sink["robot"].calls[sink["joystick"].event_at[event]:] if n in ("move_linear", "move_joints", "set_gripper")]


def start_file(run_dir, start_id):
    return json.loads((run_dir / "experiment_a" / "starts" / f"{start_id}.json").read_text())


def l34_rows(run_dir):
    return [j for j in journal(run_dir) if j["event"] == "session_start_set" and j.get("source") == "L34 home_and_save"]


def test_l34_at_menu_2_lifts_then_goes_home_and_the_next_trial_runs_from_home(tmp_path):
    alive, hook = teleop_watch()
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "2", "", "", "0"], [end("DEFER")], poses=(G, START, "home_and_save"),
                                           on_call=hook, displace=True)
    rec, _ = record(run_dir)
    moves = motions_after(sink, "home_and_save")
    assert code == 0 and alive == [] and [n for n, _ in moves[:3]] == ["move_linear", "move_joints", "set_gripper"]  # the lift comes first
    assert moves[0][1]["pose"][2] == pytest.approx(START[2] + 0.10) and "asynchronous" not in moves[0][1]  # the donor's blocking lift
    assert moves[1][1]["joints"] == pytest.approx(start_file(run_dir, "start_000_home")["joints"])
    i = term.shown.index(F.L34_HOME.format(home="HOME"))
    assert term.shown[i + 1:].count("[REPOSITION] the home (HOME, start_000_home) is the session start.") == 1
    assert rec["start"]["start_id"] == "start_000_home" and rec["outcome"] == "defer"  # the next trial runs from HOME
    row, = l34_rows(run_dir)
    assert row["start"]["start_id"] == "start_000_home" and row["from_start"] == "start_001_joystick" and row["return_check"]["ok"] is True
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_000_home"
    assert sink["joystick"].maps[-1].endswith("button_mapping.json")  # experiment A restored the default map
    assert term.shown.count(F.JOYSTICK_KEYS.format(home="HOME")) == 3  # before each joystick step: teach G, its start, menu 2
    assert not any("Clear the path" in a for a in term.asked)  # the robot's HOME: no question


def test_l34_at_the_start_steps_after_teach_g_and_after_r(tmp_path):
    alive, hook = teleop_watch()
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [end("DEFER")], poses=(G, "home_and_save"), on_call=hook, displace=True)
    assert code == 0 and alive == [] and record(run_dir)[0]["start"]["start_id"] == "start_000_home" and len(l34_rows(run_dir)) == 1
    assert any(x.startswith("[TEACH G] frames at G saved") and x.endswith("The arm stays AT G. Joystick it to the trial start now.") for x in term.shown)
    assert not any("joystick new start refused" in x for x in term.shown)
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    poses = (G, START, near_G(4.0, 0.0, 2.0), near_G(0.0, -6.0, -1.0), "home_and_save")
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "r", "", "0", "0"], [], poses=poses, on_call=hook, displace=True)
    assert code == 0 and alive == [] and len(l34_rows(run_dir)) == 1 and (sim_dir() / "cpu_fan" / "r001.json").is_file()
    assert "[TEACH REGION] The arm stays at the last boundary pose. Joystick it to the trial start now." in term.shown
    assert [n for n, _ in motions_after(sink, "home_and_save")[:2]] == ["move_linear", "move_joints"]


def test_l34_during_teach_g_records_no_g_goes_home_and_an_earlier_g_stays(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "0"], [], poses=("home_and_save",), displace=True)
    assert code == 0 and "[TEACH G] L34: no G recorded." in term.shown and len(l34_rows(run_dir)) == 1
    assert not (run_dir / "golden").exists() and "no G yet" in term.asked[-1]  # back to the menu
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "g", "", "", "0"], [end("DEFER")], poses=(G, START, "home_and_save"), displace=True)
    rec, _ = record(run_dir)
    assert code == 0 and "[TEACH G] L34: no G recorded; g001_cpu_fan stays the G of cpu_fan." in term.shown
    assert rec["G_evaluator_only"]["id"] == "g001_cpu_fan" and rec["start"]["start_id"] == "start_000_home"  # the earlier G, from the home
    assert [n for n, _ in motions_after(sink, "home_and_save")[:2]] == ["move_linear", "move_joints"]


def test_l34_at_a_boundary_pose_finishes_the_region_with_the_poses_so_far_goes_home_and_skips_the_start_prompt(tmp_path):
    poses = (G, START, near_G(4.0, 0.0, 2.0), near_G(0.0, -6.0, -1.0), "home_and_save")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "r", "", "", "0"], [], poses=poses, displace=True)
    reg = json.loads((sim_dir() / "cpu_fan" / "r001.json").read_text())
    assert code == 0 and len(reg["poses"]) == 2 and term.asked.count(GP.NEXT_POSE_PROMPT) == 2  # stored as with 0
    assert not any("Joystick it to the trial start now" in x for x in term.shown if x.startswith("[TEACH REGION]"))  # the start prompt is skipped
    row, = l34_rows(run_dir)
    assert row["start"]["start_id"] == "start_000_home" and json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_000_home"
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "r", "0"], [], poses=(G, START, "home_and_save"), displace=True)
    assert code == 0 and "[TEACH REGION] a box region needs at least 2 poses; 0 recorded: nothing stored." in term.shown
    assert len(l34_rows(run_dir)) == 1 and sorted(p.name for p in (sim_dir() / "cpu_fan").iterdir()) == ["r001.json"]  # nothing new stored


@pytest.mark.parametrize("answers,poses,stops", [
    (["cpu_fan", "g", "2"], (G, START, "interrupt"), None),  # at a start step
    (["cpu_fan", "g"], ("interrupt",), None),  # while teaching G
    (["cpu_fan", "g"], (G,), [{0: "unsafe_abort"}]),  # q in the joystick step
])
def test_interrupt_and_q_still_halt(tmp_path, answers, poses, stops):
    term = Term(answers, stops=stops)
    code, sink, astra, term, run_dir = run(tmp_path, None, [], poses=poses, term=term, displace=True)
    assert code == A.EXIT_HALT and l34_rows(run_dir) == [] and not any(x.startswith("[REPOSITION] L34") for x in term.shown)
    assert sink["robot"].count("move_joints") == 1  # only the initial HOME


def test_ctrl_c_during_the_l34_home_move_hard_stops_as_in_a_reset(tmp_path):
    count = {"move_joints": 0}

    def on_call(name, kw):
        if name == "move_joints":
            count["move_joints"] += 1
            if count["move_joints"] == 2:  # 1 = the initial HOME, 2 = the L34 move
                raise KeyboardInterrupt

    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "2"], [], poses=(G, START, "home_and_save"), on_call=on_call, displace=True)
    assert code == A.EXIT_HALT and F.L34_HOME.format(home="HOME") in term.shown and l34_rows(run_dir) == []
    assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]
    assert [n for n, _ in motions_after(sink, "home_and_save")] == ["move_linear", "move_joints"]  # nothing after the interrupted joint move


def test_h_makes_the_current_start_the_home_l34_goes_there_and_the_limits_stay_at_the_robots_home(tmp_path):
    P = [START[0] + 0.01, START[1], START[2] + 0.01, *START[3:]]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "h", "2", "2", "", "", "", "0"], [end("DEFER")],  # "": confirm the h home
                                           poses=(G, START, P, "home_and_save"), displace=True)
    assert term.asked.count(F.L34_CONFIRM.format(lift="lift +Z 100 mm", home="start_001_joystick")) == 1
    rec, _ = record(run_dir)
    home = start_file(run_dir, "start_000_home")
    assert code == 0 and "[HOME] the home is now start_001_joystick: L34 goes there. The limits stay measured from the robot's HOME." in term.shown
    assert [j["home"]["start_id"] for j in journal(run_dir) if j["event"] == "frontier_home_set"] == ["start_001_joystick"]
    assert any("| home start_001_joystick |" in a for a in term.asked) and "| home HOME |" in term.asked[1]
    assert F.L34_HOME.format(home="start_001_joystick") in term.shown and F.JOYSTICK_KEYS.format(home="start_001_joystick") in term.shown
    moves = motions_after(sink, "home_and_save")
    assert [n for n, _ in moves[:2]] == ["move_linear", "move_joints"] and moves[1][1]["joints"] == pytest.approx(start_file(run_dir, "start_001_joystick")["joints"])
    assert rec["start"]["start_id"] == "start_001_joystick" and l34_rows(run_dir)[0]["from_start"] == "start_002_joystick"
    b = rec["bounds_base_m"]  # the limits are still measured from the robot's HOME, not from the h home
    assert b["home_tcp"] == pytest.approx(home["measured"]["tcp_pose"]) and b["ceiling_z"] == pytest.approx(home["measured"]["tcp_pose"][2] + 0.08)


def test_every_frontier_prompt_lists_one_choice_per_line(tmp_path):
    assert F.VERDICT_PROMPT == "Your verdict:\n  1      success\n  2      failure\n  Enter  none\nchoice: "
    assert GP.NEXT_POSE_PROMPT == "[TEACH REGION] Next:\n  Enter  another boundary pose\n  0      finish\nchoice: "
    assert F.JOYSTICK_KEYS.format(home="HOME") == ("[JOYSTICK] keys:\n  R34    record this pose\n  L34    go to the home (HOME): lift up to 0.10 m (never above the ceiling), then the joint "
                                                  "move; the home becomes the start\n  q      emergency abort")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "l", "1", "g", "", "", "", "0"], [mv([0.01, 0, 0]), end()])
    menu = term.asked[1]
    assert menu.endswith("Inspect pose, gripper and scene.\n  Enter  Astra trial from this start\n"
                         "  a      auto: level-3 or level-1 trials one after another, no approvals (asks how many first)\n"
                         "  b      board: the core reads the board and turns the tool to its direction (asks before every turn)\n"
                         "  e      explore (writes the library; Astra may descend 40 mm below this start)\n"
                         "  2      joystick new start (R34 records it; L34 goes to the home, which becomes the start)\n  3      change component\n"
                         "  g      teach G (or reuse the G saved by an earlier run)\n  r      teach the success region\n"
                         "  v      teach the explore volume of the cell (and the keep-out over the board)\n"
                         "  c      teach the clearance height (one pose clear of every part; Astra is told so)\n"
                         "  h      make the current start the home (L34 goes there)\n"
                         "  l      change level\n  0      exit\nchoice: ")
    assert term.asked[2] == ("Level:\n  1      goal only (references with --reference-dir)\n  2      goal + own library\n  3      + own lessons and the measured result after each "
                             "trial (task numbers with --task-numbers, references with --reference-dir)\nchoice: ")
    assert ("Approve this move:\n  Enter  execute\n  a      execute this and all further moves of this trial\n  n      reject (ends the trial)\n"
            "  q      abort\nchoice: ") in term.asked and F.VERDICT_PROMPT in term.asked
    gate = next(a for a in term.asked if a.startswith("[done] The arm stays where the trial ended"))
    assert gate.endswith("\n  0      stay here and halt (no reset)\nchoice: ") and "\n  Enter  return to the trial start start_001_joystick (A's reset" in gate


def test_l34_to_an_h_home_asks_every_time_and_0_moves_nothing(tmp_path):
    """A home set with h may be low and near parts, so L34 to it is confirmed first; 0 = nothing moves, the start is unchanged."""
    P = [START[0] + 0.01, START[1], START[2] + 0.01, *START[3:]]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "h", "2", "2", "0", "0"], [], poses=(G, START, P, "home_and_save"), displace=True)
    assert code == 0 and term.asked.count(F.L34_CONFIRM.format(lift="lift +Z 100 mm", home="start_001_joystick")) == 1
    assert F.L34_CONFIRM.format(lift="lift +Z 100 mm", home="start_001_joystick") == (
        "[REPOSITION] L34: lift +Z 100 mm, then a joint move to the home (start_001_joystick). Clear the path.\n  Enter  go\n  0      cancel (nothing moves)\nchoice: ")
    assert motions_after(sink, "home_and_save") == [] and l34_rows(run_dir) == [] and F.L34_HOME.format(home="start_001_joystick") not in term.shown
    assert ("[REPOSITION] L34 cancelled: nothing moved. The arm stays where the joystick left it and the session start is unchanged "
            "(start_002_joystick). Use 2 before a trial.") in term.shown
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_002_joystick"
    assert [j["home"] for j in journal(run_dir) if j["event"] == "frontier_l34_cancelled"] == ["start_001_joystick"]


# ---------------------------------------------------------------------------
# reuse the G saved by an earlier run (the component has not moved between launches)
# ---------------------------------------------------------------------------


def test_g_offers_the_g_saved_by_an_earlier_run_and_p_reuses_it_without_any_motion(tmp_path):
    code, *_ = run(tmp_path, ["cpu_fan", "g", "0"], [])  # run r1 teaches G by joystick (no earlier run: no question)
    r1, r2 = tmp_path / "out" / "run_r1", tmp_path / "out" / "run_r2"
    saved = json.loads((r1 / "experiment_a" / "golden" / "g001_cpu_fan.json").read_text())
    assert code == 0 and F.latest_saved_golden(r2, "cpu_fan", live=False)["golden"] == saved
    assert F.latest_saved_golden(r2, "cpu_fan", live=True) is None  # a simulated G is never offered to a live session
    assert F.latest_saved_golden(r2, "ram", live=False) is None and F.latest_saved_golden(r1, "cpu_fan", live=False) is None  # not its own run
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "p", "", "", "0"], [end("DEFER")], "--run-id", "r2", poses=())
    rec, _ = record(r2)
    ask = next(a for a in term.asked if a.startswith("G for cpu_fan:"))
    assert code == 0 and "  Enter  teach G by joystick\n  p      reuse g001_cpu_fan of run r1 (taught " in ask and ask.endswith("choice: ")
    assert "only if the board and the component have not moved since" in ask
    assert any(x.startswith("[TEACH G] g001_cpu_fan of run r1 is the G of cpu_fan in this session") and x.endswith("Nothing moved; the session start is unchanged.")
               for x in term.shown)
    assert not any(x.startswith("[TEACH G] cpu_fan: joystick the arm") for x in term.shown) and "joystick" not in sink and not (r2 / "golden").exists()
    assert rec["G_evaluator_only"] == {**saved, "reused_from_run": "r1"} and rec["start"]["start_id"] == "start_000_home"
    assert [j["golden"]["id"] for j in journal(r2) if j["event"] == "frontier_golden_reused"] == ["g001_cpu_fan"]
    assert any("| G g001_cpu_fan |" in a for a in term.asked)  # the menu header shows it


def test_g_lists_the_earlier_taught_g_of_the_component_and_p2_reuses_the_one_taught_before_the_last(tmp_path):
    code, *_ = run(tmp_path, ["cpu_fan", "g", "0"], [])
    G2 = near_G(3.0, 0.0, 0.0)
    code2, *_ = run(tmp_path, ["cpu_fan", "g", "", "0"], [], "--run-id", "r2", poses=(G2, START))  # a second G of the kind, taught later
    r1, r2, r3 = (tmp_path / "out" / f"run_r{i}" for i in (1, 2, 3))
    first, second = (json.loads((r / "experiment_a" / "golden" / "g001_cpu_fan.json").read_text()) for r in (r1, r2))
    assert code == code2 == 0 and first["tcp_pose"] != second["tcp_pose"]
    assert [(f["run_id"], f["golden"]) for f in F.saved_goldens(r3, "cpu_fan", live=False)] == [("r2", second), ("r1", first)]  # the last taught first
    assert F.latest_saved_golden(r3, "cpu_fan", live=False)["golden"] == second and F.saved_goldens(r3, "ram", live=False) == []
    assert F.saved_goldens(r3, "cpu_fan", live=True) == [] and [f["run_id"] for f in F.saved_goldens(r2, "cpu_fan", live=False)] == ["r1"]
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "p3", "p2", "", "", "0"], [end("DEFER")], "--run-id", "r3", poses=())
    rec, _ = record(r3)
    asks = [a for a in term.asked if a.startswith("G for cpu_fan: (reuse only if the board and the component have not moved since)\n")]
    xyz = lambda G: str([round(v, 4) for v in G["tcp_pose"][:3]])
    assert code == 0 and len(asks) == 2 and asks[0] == asks[1] and asks[0].endswith("choice: ")  # p3 names no listed G: asked again
    assert "  Enter  teach G by joystick\n  p      reuse g001_cpu_fan of run r2 (taught " in asks[0] and f", TCP xyz {xyz(second)} m)\n  p2     reuse g001_cpu_fan of run r1 (taught " in asks[0]
    assert asks[0].count("\n") == 4 and f", TCP xyz {xyz(first)} m)\nchoice: " in asks[0] and "invalid choice: press Enter or p, p2" in term.shown
    assert any(x.startswith("[TEACH G] g001_cpu_fan of run r1 is the G of cpu_fan in this session") for x in term.shown)
    assert "joystick" not in sink and not (r3 / "golden").exists()  # nothing moved, nothing taught
    assert rec["G_evaluator_only"] == {**first, "reused_from_run": "r1"}
    assert [(j["golden"]["reused_from_run"], j["from_run_dir"]) for j in journal(r3) if j["event"] == "frontier_golden_reused"] == [("r1", str(r1.resolve()))]


def test_the_g_prompt_lists_at_most_reuse_listed_of_them(tmp_path, monkeypatch):
    code, *_ = run(tmp_path, ["cpu_fan", "g", "0"], [])
    code2, *_ = run(tmp_path, ["cpu_fan", "g", "", "0"], [], "--run-id", "r2", poses=(near_G(3.0, 0.0, 0.0), START))
    monkeypatch.setattr(F, "REUSE_LISTED", 1)
    code3, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "p2", "p", "0"], [], "--run-id", "r3", poses=())
    ask = next(a for a in term.asked if a.startswith("G for cpu_fan:"))
    assert code == code2 == code3 == 0 and "run r2" in ask and "run r1" not in ask and "  p2 " not in ask and "invalid choice: press Enter or p" in term.shown
    assert [j["golden"]["reused_from_run"] for j in journal(tmp_path / "out" / "run_r3") if j["event"] == "frontier_golden_reused"] == ["r2"]


def test_enter_at_the_reuse_question_teaches_g_by_joystick_and_a_reference_from_the_same_run_refuses_the_reuse(tmp_path):
    code, *_ = run(tmp_path, ["cpu_fan", "g", "0"], [])
    r1, r3 = tmp_path / "out" / "run_r1", tmp_path / "out" / "run_r3"
    G2 = near_G(3.0, 0.0, 0.0)
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "0"], [], "--run-id", "r2", poses=(G2, START))
    taught_now = json.loads((tmp_path / "out" / "run_r2" / "experiment_a" / "golden" / "g001_cpu_fan.json").read_text())
    assert code == 0 and taught_now["tcp_pose"] == pytest.approx(G2) and "reused_from_run" not in taught_now
    assert any(x.startswith("[TEACH G] cpu_fan: joystick the arm") for x in term.shown)
    assert F.latest_saved_golden(r3, "cpu_fan", live=False)["run_id"] == "r2"  # the most recently taught one is offered
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "p", "0"], [], "--run-id", "r3", "--reference-dir",
                                     str(tmp_path / "out" / "run_r2" / "golden" / "g001_cpu_fan"), poses=())
    assert code == 0 and ("[TEACH G] reuse refused: a --reference-dir folder is in the same run as g001_cpu_fan; the reference would show Astra the "
                          "current target.") in term.shown
    assert "no G yet" in term.asked[-1] and not [j for j in journal(r3) if j["event"] == "frontier_golden_reused"]


# ---------------------------------------------------------------------------
# cpu_fan: the position is judged along / across the final gripper's own jaw axis
# ---------------------------------------------------------------------------


def test_error_vs_golden_also_gives_the_offset_along_and_across_the_final_jaw_axis():
    e = GP.error_vs_golden(G, near_G(1.0, 3.0, 0.5, yaw=90.0))  # turned 90 deg counter-clockwise: the own jaw axis is G's +y
    assert (e["dx_mm"], e["dy_mm"]) == (pytest.approx(1.0, abs=1e-6), pytest.approx(3.0, abs=1e-6))  # G's frame is unchanged
    assert (e["dx_own_mm"], e["dy_own_mm"]) == (pytest.approx(3.0, abs=1e-6), pytest.approx(-1.0, abs=1e-6)) and e["dz_mm"] == pytest.approx(0.5, abs=1e-6)
    e0 = GP.error_vs_golden(G, near_G(1.0, 3.0, 0.5))  # not turned: both frames are the same
    assert (e0["dx_own_mm"], e0["dy_own_mm"]) == (pytest.approx(e0["dx_mm"]), pytest.approx(e0["dy_mm"]))
    assert GP.OWN_JAW_FRAME == ("cpu_fan",) and GP.position_error("ram", e) is e
    assert GP.position_error("cpu_fan", e)["dx_mm"] == e["dx_own_mm"] and GP.position_error("cpu_fan", e)["dy_mm"] == e["dy_own_mm"]


def test_a_turned_cpu_fan_pose_is_judged_with_its_own_jaw_axis_and_the_other_components_keep_gs_frame(tmp_path):
    """The live case: 86 degrees turned, 3 mm off across G's jaw axis = 3 mm off ALONG the final jaw axis, where the taught room is 1 mm."""
    for comp in ("cpu_fan", "ram"):
        taught(comp, shape="box", bounds_mm={"x": [-1.0, 1.0], "y": [-5.0, 5.0], "z": [-1.0, 1.0]})
    e = GP.error_vs_golden(G, near_G(0.5, 3.0, 0.0, yaw=86.0))
    assert e["dx_own_mm"] == pytest.approx(3.03, abs=0.01) and e["dy_own_mm"] == pytest.approx(-0.29, abs=0.01)
    v = GP.verdict("cpu_fan", e)
    assert v == {"in_region": False, "rotation_ok": True, "words": "position OUTSIDE (dx +3.0 mm), rotation OK" + own_words(e)}
    assert not GP.in_region("cpu_fan", e) and GP.judge_label("cpu_fan", e) != "READY"
    assert GP.verdict("ram", e) == {"in_region": True, "rotation_ok": False, "words": "position INSIDE, rotation OUTSIDE (yaw +86.0 deg)"}  # G's frame
    straight = GP.error_vs_golden(G, near_G(0.5, 3.0, 0.0))  # the same offset, not turned: inside for both
    assert GP.in_region("cpu_fan", straight) and GP.in_region("ram", straight) and GP.judge_label("cpu_fan", straight) == "READY"
    across = GP.error_vs_golden(G, near_G(3.0, 0.5, 0.0, yaw=86.0))  # 3 mm along G's jaw axis, turned: across the final jaw axis, inside
    assert GP.in_region("cpu_fan", across) and not GP.in_region("ram", across)


def test_the_level3_texts_name_the_frame_the_position_is_judged_in():
    e = GP.error_vs_golden(G, near_G(0.5, 3.0, 0.0, yaw=86.0))
    own, goal = F.result_text("done", e, False, True, own_frame=True), F.result_text("done", e, True, True)
    assert "dx +3.0 mm, dy -0.3 mm, dz " in own and F.X_AXIS_OWN in own and F.X_AXIS_GOAL not in own
    assert "dx +0.5 mm, dy +3.0 mm, dz " in goal and F.X_AXIS_GOAL in goal and F.X_AXIS_OWN not in goal
    assert ("Sign convention: each value is final minus goal. x is the goal pose's jaw axis (its tool +x) projected onto the horizontal plane; at a "
            "small yaw error it points like your own final tool +x. y is horizontal, 90 degrees counter-clockwise from x seen from above.") in goal
    assert F.OWN_JAW_FRAME_TEXT in F.task_numbers("cpu_fan") and all(F.OWN_JAW_FRAME_TEXT not in F.task_numbers(c) for c in F.GOALS if c != "cpu_fan")
    assert F.OWN_JAW_FRAME_TEXT == "For this target, along and across the jaw axis refer to your own final jaw axis."
    assert not any("jaw direction is free" in F.task_numbers(c) + F.GOALS[c] for c in F.GOALS)  # it would contradict the alignment


# ---------------------------------------------------------------------------
# --guided-explore: GUIDE in explore (the operator moves the arm by joystick as Astra asks); off = unchanged
# ---------------------------------------------------------------------------

HOME_POSE = [-0.14, -0.43, HOME_Z, math.pi, 0.0, 0.0]  # the sim TCP at HOME after A's +0.10 m lift (straight down, vertical_sim_home)
REQ = "lower the gripper straight down until the fingertips are about 2 mm above the white table, without touching"


def gmv(t, decision="MOVE"):
    """A guided-explore decision (the guided schema adds guide_request and guide_expected_m)."""
    return {**smv(t, decision), "guide_request": None, "guide_expected_m": None}


def guide(request=REQ, expected=0.05):
    return {**smv(None, "GUIDE"), "guide_request": request, "guide_expected_m": expected}


def test_without_the_flag_explore_texts_and_schemas_are_unchanged(tmp_path):
    import hashlib
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    # the hashes of earlier versions of the text, reached by undoing the later edits one by one
    assert sha(with_the_earlier_translation_limit(F.EXPLORE_INSTRUCTIONS)) == "afd625b0b7b5eddf8e1895fdd0917071e7824241fc62ccd78ed863b0ff6ebda9"  # the one move limit
    assert sha(with_the_earlier_rotation_limits(F.EXPLORE_INSTRUCTIONS)) == "241a79c67e2654b9c653b1bb67079c4e6ef2a3ee4d2185fbfb463e0ef50616ff"
    small_moves = without_the_tilt_limit(with_the_earlier_rotation_limits(F.EXPLORE_INSTRUCTIONS)).replace("the cell with moves and", "the cell with small moves and")
    assert sha(small_moves) == "38e70134fb2fc212da7ae839194563c554181d38a817e2e36cdaed346166f07d"
    assert sha(small_moves.replace(" A longer translation, up to 0.30 m, is allowed when every point of its straight path is at or above the clearance height given at step 0; if none is set, 0.04 m holds for every move.", "").replace("more than 0.08 m above", "more than 0.05 m above")) == (
        "4a24528de478c394ff01b29ebe50c40f33a1c186d6d2e2c13b016ccac871b06d")
    # four paragraphs, then the floor sentence; one paragraph was added later, the caution for vertical moves near the board or a part
    caution_text = ("How you explore is your own decision. One caution for safety: when you judge that the gripper is close to the board or to a part, "
           "take care with vertical moves, so that it does not touch them.")
    # the first paragraph also says the board may be at a different height (nothing learned may hang on an absolute z)
    height_words = "(moved, turned, and possibly at a different height)"
    assert F.EXPLORE_TEXT.count(height_words) == 1
    assert sha(F.EXPLORE_TEXT.replace(caution_text + "\n\n", "").replace(height_words, "(moved and turned)")) == "dcbdb7fd8142022e08b5b65f9fd22a84a2e1363ef04e5b9fe0191e0ef514edd2"
    paras = F.EXPLORE_TEXT.split("\n\n")
    assert len(paras) == 6 and paras[0].startswith("EXPLORATION. Later episodes have no memory of this one; only your library carries over.")
    assert paras[2] == caution_text
    assert paras[5] == F.EXPLORE_FLOOR_SENTENCE and paras[4].endswith("no position of anything on it and no height of any specific part.")
    assert sha(json.dumps(F.EXPLORE_SCHEMA, sort_keys=True)) == "d3d462d5938185369637bc7a3a18c67f8cd35bd4005684dc883917d99a73b68e"
    assert sha(json.dumps(F.EXPLORE_SCHEMA_NO_SKILL, sort_keys=True)) == "d0725edad4c139b3fa8fccd3a0924ef22580e37461fd4f2e76d8b23282bdd716"
    assert "GUIDE" not in F.EXPLORE_INSTRUCTIONS + F.EXPLORE_TEXT and "guide_request" not in F.EXPLORE_SCHEMA["properties"]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "0"], [smv(None, "DONE"), lib_reply()])
    rec, _ = record(run_dir)
    assert code == 0 and astra.instructions == [F.EXPLORE_INSTRUCTIONS] and astra.turns[0]["schema"] is F.EXPLORE_SCHEMA_NO_SKILL
    assert astra.turns[0]["text"].startswith(F.EXPLORE_TEXT + "\n" + F.NO_CLEARANCE_HEIGHT_LINE + "\n") and "handover" not in rec and "guided_explore" not in rec and "guided_steps" not in rec["totals"]
    assert "guide_checks" not in rec["totals"] and rec["bounds_base_m"]["floor_rule"] == F.REFUSALS["explore_floor"]
    assert F.EXPLORE_GATE.format(floor_z=HOME_Z - 0.04, start_z=HOME_Z) in term.asked and "| no volume |" in term.asked[1]  # no taught volume
    assert any("e      explore (writes the library; Astra may descend 40 mm below this start)" in a for a in term.asked)
    assert "volume" not in rec["bounds_base_m"] and rec["bounds_base_m"]["max_from_home_xy"] == 0.45
    assert "floor_allows_up" not in rec["bounds_base_m"] and "guided_explore" not in K.current_library(tmp_path / "knowledge")["library"]["source"]
    assert not any("guided_explore" in j for j in journal(run_dir))


def test_guide_by_joystick_feeds_back_the_measured_displacement_and_marks_the_library(tmp_path):
    P = [HOME_POSE[0], HOME_POSE[1], HOME_Z - 0.06, *HOME_POSE[3:]]  # 60 mm down: below the explore floor (start - 40 mm)
    replies = [guide(), gmv([0.0, 0.0, 0.01]), gmv([0.0, 0.0, -0.005]), gmv(None, "DONE"), lib_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "", "0"], replies, "--guided-explore", poses=(P,))
    rec, _ = record(run_dir)
    t = astra.turns
    assert code == 0 and astra.instructions == [F.GUIDED_EXPLORE_INSTRUCTIONS] and t[0]["schema"] is F.GUIDED_EXPLORE_SCHEMA_NO_SKILL
    assert t[0]["text"].startswith(F.GUIDED_EXPLORE_TEXT + "\n") and F.GUIDE_TEXT in F.GUIDED_EXPLORE_INSTRUCTIONS
    assert F.choices(f"[GUIDE] Astra asks the operator: {REQ}", F.GUIDE_OPTIONS) in term.asked
    g = rec["steps"][0]["guide"]
    assert g["answer"] == "joystick" and g["request"] == REQ and g["measured_displacement"]["translation_m"] == pytest.approx([0.0, 0.0, -0.06], abs=1e-6)
    assert g["after"]["tcp_pose"][2] == pytest.approx(HOME_Z - 0.06) and g["before"]["tcp_pose"][2] == pytest.approx(HOME_Z)
    assert (g["expected_m"], g["measured_distance_m"], g["difference_m"]) == pytest.approx((0.05, 0.06, 0.01), abs=1e-6)
    fb = feedback_of(t[1])["previous_move"]
    assert fb == {"observation_id": "obs00", "operator_guided": True, "request": REQ, "expected_m": 0.05, "measured_displacement": g["measured_displacement"],
                  "measured_distance_m": g["measured_distance_m"]}
    assert rec["totals"]["guide_checks"] == [{"step": 0, "expected_m": 0.05, "measured_distance_m": g["measured_distance_m"], "difference_m": g["difference_m"]}]
    # the floor exception: from below the floor an upward move is executed, a downward one refused
    assert rec["steps"][1].get("executed") is True and "refused" not in rec["steps"][1]
    assert rec["steps"][2]["refused"] == F.REFUSALS["explore_floor"] and rec["bounds_base_m"]["floor_allows_up"] is True
    assert rec["guided_explore"] is True and rec["totals"]["guided_steps"] == 1 and rec["budget_used"] == 3
    src = K.current_library(tmp_path / "knowledge")["library"]["source"]
    assert (src["kind"], src["guided_explore"], src["guided_steps"]) == ("explore", True, 1)
    rows = journal(run_dir)
    assert next(j for j in rows if j["event"] == "frontier_session")["guided_explore"] is True
    assert [(j["answer"], j["request"], j["expected_m"], j["difference_m"]) for j in rows if j["event"] == "frontier_guide"] == [("joystick", REQ, 0.05, g["difference_m"])]
    assert [j["start"]["start_id"] for j in rows if j["event"] == "session_start_set"] == ["start_000_home"]  # the guided step records no start
    assert sink["robot"].count("set_gripper") >= 3  # HOME, the explore start, and again after the guided step


def test_a_declined_guide_moves_nothing_and_says_so(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "n", "", "0"], [guide(), gmv(None, "DONE"), lib_reply()], "--guided-explore", poses=())
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["guide"] == {"request": REQ, "expected_m": 0.05, "answer": "declined", "declined": True} and rec["budget_used"] == 1
    assert feedback_of(astra.turns[1])["previous_move"] == {"observation_id": "obs00", "operator_guided": True, "request": REQ, "expected_m": 0.05, "declined": True}
    assert rec["totals"]["guide_checks"] == []
    assert "joystick" not in sink and not any(j["event"] == "reposition_begin" for j in journal(run_dir))  # no joystick step at all
    assert K.current_library(tmp_path / "knowledge")["library"]["source"]["guided_steps"] == 0


def test_l34_during_a_guide_goes_home_and_ends_the_exploration_like_s(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "0"], [guide(), lib_reply()], "--guided-explore",
                                           poses=("home_and_save",), displace=True)
    rec, _ = record(run_dir)
    post = post_record(run_dir)
    assert code == 0 and rec["outcome"] == "operator_stop" and rec["steps"][0]["guide"] == {"request": REQ, "expected_m": 0.05, "answer": "L34"}
    assert len(l34_rows(run_dir)) == 1 and [x["kind"] for x in post["turns"]] == ["library"]  # the library is still asked for
    assert len(astra.turns) == 2 and astra.turns[1]["schema"] is F.LIBRARY_SCHEMA


def test_the_floor_exception_only_upward_and_only_with_the_flag():
    below = [0.0, -0.4, 0.24, *HOME_POSE[3:]]
    kw = dict(floor_z=0.26, ceiling_z=0.35, home_xy=[-0.14, -0.43], home_tcp=HOME_POSE, floor_rule=F.REFUSALS["explore_floor"])
    assert F.check_move(mv([0.0, 0.0, 0.01]), below, **kw, floor_allows_up=True)[1] is None  # up, still below the floor: allowed
    assert F.check_move(mv([0.0, 0.0, -0.005]), below, **kw, floor_allows_up=True)[1] == F.REFUSALS["explore_floor"]
    assert F.check_move(mv([0.01, 0.0, 0.0]), below, **kw, floor_allows_up=True)[1] == F.REFUSALS["explore_floor"]  # level: still refused
    assert F.check_move(mv([0.0, 0.0, 0.01]), below, **kw)[1] == F.REFUSALS["explore_floor"]  # without the flag: as today


def test_a_trial_never_offers_guide_even_with_the_flag(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [end("DEFER")], "--guided-explore")
    rec, _ = record(run_dir)
    assert code == 0 and astra.instructions == [F.INSTRUCTIONS] and astra.turns[0]["schema"] is F.SCHEMA and "GUIDE" not in astra.turns[0]["text"]
    assert "guided_explore" not in rec and "floor_allows_up" not in rec["bounds_base_m"]
    store(tmp_path)  # level 2 as well
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    store(tmp2)
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [smv(None, "DEFER"), reflect()], "--level", "2", "--guided-explore")
    assert code == 0 and astra.turns[0]["schema"] is F.SKILL_SCHEMA and "GUIDE" not in astra.instructions[0]


def test_guide_needs_a_request_and_an_expected_distance():
    schema = F.GUIDED_EXPLORE_SCHEMA
    assert schema["required"][-2:] == ["guide_request", "guide_expected_m"] and F.decision_problem(guide(), schema) is None
    assert F.decision_problem(guide(expected=None), schema) == "GUIDE needs guide_expected_m: the distance you expect, in metres"
    assert F.decision_problem(guide(expected=-0.01), schema) == "GUIDE needs guide_expected_m: the distance you expect, in metres"
    assert F.decision_problem(guide(request=" "), schema) == "GUIDE needs guide_request: one sentence"
    assert F.decision_problem(gmv([0.0, 0.0, 0.01]), schema) is None  # the other decisions leave both null


# ---------------------------------------------------------------------------
# the ceiling is HOME + 0.08 m; the taught explore volume (menu v) with its keep-out over the board
# ---------------------------------------------------------------------------

def test_the_ceiling_is_home_plus_80mm_and_the_texts_follow_it():
    home = [-0.14, -0.43, 0.3256, *HOME_POSE[3:]]
    kw = dict(floor_z=0.10, ceiling_z=home[2] + F.LIMITS["ceiling_above_home_m"], home_xy=home[:2], home_tcp=home)
    at = [home[0], home[1], 0.39, *home[3:]]
    assert F.LIMITS["ceiling_above_home_m"] == 0.08 and F.check_move(mv([0.0, 0.0, 0.014]), at, **kw)[1] is None  # 0.404: a real explore start
    assert F.check_move(mv([0.0, 0.0, 0.02]), at, **kw)[1] == F.REFUSALS["ceiling"] == "the target is more than 0.08 m above the HOME height"
    assert "more than 0.08 m above the arm's HOME height" in F.INTERFACE and "0.05 m above" not in F.INTERFACE


def vpose(x, y, z):
    return [x, y, z, *START[3:]]  # G's orientation, as START


SQUARE = [(-0.20, -0.55), (0.00, -0.55), (0.00, -0.35), (-0.20, -0.35)]  # the volume seen from above (START and HOME lie inside)
BOARD = [(-0.12, -0.50), (-0.02, -0.50), (-0.02, -0.42), (-0.12, -0.42)]  # the keep-out seen from above (START lies inside, 10 mm above its floor)
VOL_CORNERS = [vpose(x, y, 0.12) for x, y in SQUARE] + [vpose(x, y, 0.40) for x, y in SQUARE]  # 4 low, 4 high
KO_CORNERS = [vpose(x, y, z) for (x, y), z in zip(BOARD, (0.16, 0.165, 0.17, 0.165))]  # the keep-out's floor is the highest: 0.17
VOL = {"id": "v001", "outline_xy_m": [list(p) for p in SQUARE], "floor_z": 0.12, "ceiling_z": 0.40, "keep_out": {"outline_xy_m": [list(p) for p in BOARD], "floor_z": 0.17},
       "corners": [{"tcp_pose": c} for c in VOL_CORNERS]}  # the roof passes through the corners; a low and a high corner at one place count as the high one


def write_volume(live=False, **over):
    vol = {"schema": F.VOLUME_SCHEMA, "run_id": "r_earlier", "config_id": "config_002", "time": 1.0e9, **VOL, **over}
    A.write_json(F.volume_dir(live) / f"{vol['id']}.json", vol)
    return vol


def test_v_teaches_the_explore_volume_from_8_corners(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "v", *[""] * 7, "0", "0", "0"], [], poses=(*VOL_CORNERS, START))
    vol = json.loads((F.volume_dir(False) / "v001.json").read_text())
    assert code == 0 and F.VOLUME_TEACH in term.shown and F.NEXT_CORNER.format(tag="TEACH VOLUME") in term.asked and F.KEEP_OUT_PROMPT in term.asked
    assert sorted(map(tuple, vol["outline_xy_m"])) == sorted(SQUARE) and [v for c in vol["corners"] for v in c["tcp_pose"]] == pytest.approx([v for c in VOL_CORNERS for v in c])
    assert (vol["floor_z"], vol["ceiling_z"], vol["keep_out"], vol["run_id"]) == (pytest.approx(0.12), pytest.approx(0.40), None, "r1")
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(vol["time"]))
    assert vol["config_id"] == "adhoc" and F.volume_taught(vol) == f"taught {when} under adhoc"
    assert "| no volume |" in term.asked[1] and f"| volume v001 (taught {when} under adhoc) |" in term.asked[-1] and not F.VOLUME_DIR.exists()
    rows = journal(run_dir)
    assert [(j["id"], j["corners"], j["keep_out"]) for j in rows if j["event"] == "explore_volume_taught"] == [("v001", 8, None)]
    assert [j["start"]["start_id"] for j in rows if j["event"] == "session_start_set"] == ["start_000_home", "start_001_joystick"]  # then the new start


def test_v_needs_3_corners_not_on_one_line_and_l34_finishes_with_the_corners_so_far(tmp_path):
    line = [vpose(-0.20, -0.45, 0.12), vpose(-0.10, -0.45, 0.20), vpose(0.00, -0.45, 0.40)]  # one line seen from above
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "v", "", "", "0", "0"], [], poses=(*line, START))
    assert code == 0 and F.current_volume(False) is None and F.KEEP_OUT_PROMPT not in term.asked
    assert "[TEACH VOLUME] the volume needs at least 3 corners not on one line seen from above; 3 recorded: nothing stored." in term.shown
    tmp2 = tmp_path / "l34"
    tmp2.mkdir()
    three = [VOL_CORNERS[0], VOL_CORNERS[1], VOL_CORNERS[6]]
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "v", "", "", "", "0", "0"], [], poses=(*three, "home_and_save"), displace=True)
    vol = F.current_volume(False)
    assert code == 0 and len(l34_rows(run_dir)) == 1 and vol["id"] == "v001" and len(vol["corners"]) == 3 and len(vol["outline_xy_m"]) == 3
    assert (vol["floor_z"], vol["ceiling_z"]) == pytest.approx((0.12, 0.40)) and not any("Joystick it to the start now" in x for x in term.shown)


def test_v_with_a_keep_out_then_explore_inside_the_volume(tmp_path):
    answers = ["cpu_fan", "v", "", "", "", "0", "", "", "", "", "0", "e", "", "", "", "0"]
    replies = [smv([0.0, 0.0, -0.02]), smv([0.0, 0.0, 0.01]), smv(None, "DONE"), lib_reply()]
    corners = [VOL_CORNERS[i] for i in (0, 1, 6, 7)]  # 2 low, 2 high
    code, sink, astra, term, run_dir = run(tmp_path, answers, replies, poses=(*corners, *KO_CORNERS, START))
    vol = F.current_volume(False)
    ko = vol["keep_out"]
    assert code == 0 and F.KEEP_OUT_TEACH in term.shown and sorted(map(tuple, ko["outline_xy_m"])) == sorted(BOARD) and ko["floor_z"] == pytest.approx(0.17)
    assert len(ko["corners"]) == 4 and sorted(map(tuple, vol["outline_xy_m"])) == sorted(SQUARE)
    assert any("e      explore (writes the library; inside the explore volume v001)" in a for a in term.asked)
    gate = next(a for a in term.asked if a.startswith("[EXPLORE] Astra may move inside"))
    assert (f"explore volume v001 ({F.volume_taught(vol)}): z 0.1200 to 0.3500 m and sideways within its outline (start z = 0.1800 m); keep-out "
            "over the board: nothing below z 0.1700 m inside its outline.") in gate and not any(j["event"] == "frontier_explore_refused" for j in journal(run_dir))
    # two corners at 0.40 lie above HOME + 0.05 (sim HOME 0.30): explore uses 0.35, and the operator is told so
    assert F.EXPLORE_CEILING_ABOVE_HOME_M == 0.05
    assert F.VOLUME_CEILING_CAPPED.format(ceiling=HOME_Z + 0.05, above=0.05, n=2, top=0.40) in term.shown and vol["ceiling_z"] == pytest.approx(0.40)
    rec, _ = record(run_dir)
    text = astra.turns[0]["text"]
    assert F.EXPLORE_FLOOR_SENTENCE not in text and text.startswith(F.EXPLORE_TEXT.replace(F.EXPLORE_FLOOR_SENTENCE, F.VOLUME_SENTENCE.format(
        floor_z=vol["floor_z"], ceiling_z=HOME_Z + 0.05, keep_out=F.VOLUME_KEEP_OUT_WORDS)) + "\n")
    assert ("its floor is at z = 0.1200 m in the base frame; its ceiling is at most z = 0.3500 m and is lower toward the volume's sides, where the "
            "arm cannot be high; and it has sideways bounds and a higher floor over the board. The ceiling's shape and the sideways bounds are "
            "not told to you.") in text and astra.instructions == [F.EXPLORE_INSTRUCTIONS]
    sent = "\n".join([*astra.instructions, *(t["text"] for t in astra.turns)])
    assert not [v for v in (-0.20, -0.55, -0.35, -0.12, -0.02, -0.50, -0.42, 0.17) if f"{v:.4f}" in sent]  # no outline, no keep-out
    refused = F.VOLUME_REFUSAL.format(rule=F.VOLUME_RULES["keep_out"])
    assert rec["steps"][0]["refused"] == refused == "the straight path to the target goes below the allowed height over the board"
    assert feedback_of(astra.turns[1])["previous_move"]["refused"] == refused and rec["steps"][1].get("executed") is True
    b = rec["bounds_base_m"]
    assert b["volume"]["id"] == "v001" and b["floor_z"] == pytest.approx(0.12) and "max_from_home_xy" not in b and "floor_rule" not in b
    assert (b["volume"]["ceiling_z"], b["volume"]["taught_ceiling_z"]) == pytest.approx((HOME_Z + 0.05, 0.40)) and len(b["volume"]["corners"]) == 4
    assert [j["keep_out"]["floor_z"] for j in journal(run_dir) if j["event"] == "explore_volume_taught"] == [pytest.approx(0.17)]


def test_explore_is_refused_from_a_start_outside_the_volume_and_trials_never_use_it(tmp_path):
    vol = write_volume(outline_xy_m=[[-0.30, -0.40], [-0.20, -0.40], [-0.20, -0.30], [-0.30, -0.30]])  # HOME lies outside it
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "0"], [])
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(1.0e9))  # a volume from another placement shows its time and config
    assert f"| volume v001 (taught {when} under config_002) |" in term.asked[1] and F.volume_taught(vol) == f"taught {when} under config_002"
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == [] and not any(a.startswith("[EXPLORE] Astra may") for a in term.asked)
    assert ("[EXPLORE] refused, nothing moved: the start is outside the exploration volume sideways (v001). Joystick a start inside the volume (2)."
            in term.shown)
    assert [j["rule"] for j in journal(run_dir) if j["event"] == "frontier_explore_refused"] == ["outline"]
    assert F.point_problem(VOL, vpose(-0.08, -0.46, 0.16)) == "keep_out" and F.point_problem(VOL, START) is None  # the start check is the move's
    tmp2 = tmp_path / "trial"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [end("DEFER")])  # trials use the volume too
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == []
    assert ("[TRIAL] refused, nothing moved: the start is outside the exploration volume sideways (v001). Joystick a start inside the volume (2)."
            in term.shown)
    assert {(j["rule"], j["component"]) for j in journal(run_dir) if j["event"] == "frontier_trial_refused"} == {("outline", "cpu_fan")}  # each Enter


def test_each_volume_rule_is_checked_along_the_line_and_replaces_floor_ceiling_and_sideways():
    o = lambda x, y, z: down_pose([x, y, z], 0.0)  # noqa: E731
    # ceiling 0, HOME 1.4 m away: without the volume every move here would be refused. The floor is the volume's (explore); a
    # trial in the volume passes its own floor (from G), which holds on top of the volume
    kw = dict(floor_z=VOL["floor_z"], ceiling_z=0.0, home_xy=[1.0, 1.0], home_tcp=o(-0.14, -0.43, 0.30), volume=VOL)
    why = lambda tcp, t, **k: F.check_move(mv(t), tcp, **{**kw, **k})[1]  # noqa: E731
    R = lambda rule: F.VOLUME_REFUSAL.format(rule=F.VOLUME_RULES[rule])  # noqa: E731
    assert why(o(-0.10, -0.38, 0.30), [0.0, 0.0, 0.01]) is None
    assert why(o(-0.19, -0.45, 0.30), [-0.02, 0.0, 0.0]) == R("outline") == "the straight path to the target goes outside the exploration volume sideways"
    assert why(o(-0.10, -0.38, 0.39), [0.0, 0.0, 0.02]) == R("ceiling")
    assert why(o(-0.10, -0.38, 0.13), [0.0, 0.0, -0.02]) == R("floor")
    assert why(o(-0.10, -0.38, 0.30), [0.0, 0.0, -0.02], floor_z=0.29) == F.REFUSALS["floor"] and why(o(-0.10, -0.38, 0.30), [0.0, 0.0, -0.02], floor_z=0.27) is None
    # a trial's own floor speaks first, also for a target below the volume's floor (0.12) as well, whichever floor is the higher one;
    # a target below the volume's floor only is still refused in the volume's words
    assert why(o(-0.10, -0.38, 0.13), [0.0, 0.0, -0.02], floor_z=0.125) == F.REFUSALS["floor"] == why(o(-0.10, -0.38, 0.13), [0.0, 0.0, -0.02], floor_z=0.115)
    assert why(o(-0.10, -0.38, 0.13), [0.0, 0.0, -0.02], floor_z=0.10) == R("floor")
    assert why(o(-0.19, -0.45, 0.13), [-0.02, 0.0, -0.02], floor_z=0.125) == F.REFUSALS["floor"]  # also where the target leaves the outline sideways
    assert why(o(-0.08, -0.46, 0.18), [0.0, 0.0, -0.02]) == R("keep_out")
    tcp, t = o(-0.13, -0.44, 0.15), [0.025, 0.025, 0.0]  # both ends outside the keep-out's outline; the line clips its corner
    assert F.point_problem(VOL, F.move_target(tcp, t, [0.0, 0.0, 0.0])) is None and why(tcp, t) == R("keep_out")
    assert why(o(-0.10, -0.38, 0.30), [0.0, 0.0, -0.301]) == F.REFUSALS["translation"].format(mm=301.0)  # the per-move limit stays (0.30 m)
    assert "turned 102 degrees" in F.check_move(mv([0.0, 0.0, 0.0], [0.0, 0.0, math.radians(3.0)]), down_pose([-0.10, -0.38, 0.30], 99.0), **kw)[1]
    # after a GUIDE (--guided-explore: floor_allows_up): up from below a floor is allowed; the outlines still hold sideways
    assert why(o(-0.19, -0.37, 0.11), [0.0, 0.0, 0.01], floor_allows_up=True) is None
    assert why(o(-0.19, -0.37, 0.11), [0.0, 0.0, -0.005], floor_allows_up=True) == R("floor")
    assert why(o(-0.08, -0.46, 0.15), [0.0, 0.0, 0.01], floor_allows_up=True) is None  # straight up inside the keep-out's outline
    assert why(o(-0.13, -0.44, 0.15), [0.025, 0.025, 0.01], floor_allows_up=True) == R("keep_out")  # up, but sideways into it
    assert why(o(-0.19, -0.37, 0.11), [-0.02, 0.0, 0.01], floor_allows_up=True) == R("floor")  # not straight up: checked fully
    # the near-level sweep below the keep-out's floor (also with a rotation) is refused; straight up passes
    assert why(o(-0.08, -0.46, 0.15), [0.039, 0.0, 0.0005], floor_allows_up=True) == R("keep_out")
    assert F.check_move(mv([0.039, 0.0, 0.0005], [0.0, 0.0, 0.3]), o(-0.08, -0.46, 0.15), **kw, floor_allows_up=True)[1] == R("keep_out")
    assert F.check_move(mv([0.0, 0.0, 0.01], [0.0, 0.0, 0.1]), o(-0.08, -0.46, 0.15), **kw, floor_allows_up=True)[1] == R("keep_out")


def test_a_live_volume_is_never_read_by_a_simulated_session(tmp_path):
    write_volume(live=True)
    assert F.volume_dir(True) == F.VOLUME_DIR and F.volume_dir(False) == F.VOLUME_DIR.with_name("explore_volume_sim")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "0", "0"], [])
    assert code == 0 and "| no volume |" in term.asked[1] and F.EXPLORE_GATE.format(floor_z=HOME_Z - 0.04, start_z=HOME_Z) in term.asked
    assert F.current_volume(False) is None and F.current_volume(True)["id"] == "v001"



# ---------------------------------------------------------------------------
# after a GUIDE only straight up is free, the capped lift, an unfinished GUIDE; the explore text
# ---------------------------------------------------------------------------

SWEEP = '''def sweep(tcp, mm):
    return [{"translation_m": [mm / 1000.0, 0.0, 0.0005], "rotation_rotvec_rad": [0.0, 0.0, 0.0]}]
'''


def test_only_a_straight_up_move_is_exempt_from_the_floor_after_a_guide(tmp_path):
    below = [0.0, -0.4, 0.24, *HOME_POSE[3:]]
    kw = dict(floor_z=0.26, ceiling_z=0.38, home_xy=[-0.14, -0.43], home_tcp=HOME_POSE, floor_rule=F.REFUSALS["explore_floor"], floor_allows_up=True)
    assert F.check_move(mv([0.039, 0.0, 0.0005]), below, **kw)[1] == F.REFUSALS["explore_floor"]  # a near-level sweep
    assert F.check_move(mv([0.039, 0.0, 0.0005], [0.0, 0.0, 0.3]), below, **kw)[1] == F.REFUSALS["explore_floor"]
    assert F.check_move(mv([0.0, 0.0, 0.01], [0.0, 0.0, 0.05]), below, **kw)[1] == F.REFUSALS["explore_floor"]  # up, but with a rotation
    assert F.check_move(mv([0.0, 0.0, 0.01]), below, **kw)[1] is None
    # a diagonal that ends above the floor still runs sideways below it: refused, with its own text
    assert F.check_move(mv([0.034, 0.0, 0.0201]), below, **kw)[1] == F.REFUSALS["below_floor_start"]  # from 20 mm below, ends 0.1 mm above
    assert F.check_move(mv([0.0396, 0.0, 0.0055]), [*below[:2], 0.255, *below[3:]], **kw)[1] == F.REFUSALS["below_floor_start"]  # from 5 mm below
    assert F.REFUSALS["below_floor_start"] == ("the TCP is below the exploration floor; from there only a move straight up (translation [0, 0, dz] "
                                               "with dz > 0 and no rotation) is allowed")
    no_flag = {k: v for k, v in kw.items() if k != "floor_allows_up"}
    assert F.check_move(mv([0.034, 0.0, 0.0201]), below, **no_flag)[1] is None  # without the flag (trials): the target only, as before
    assert F.GUIDED_FLOOR_TEXT == ("The floor never refuses a move straight up (translation [0, 0, dz] with dz > 0 and no rotation), so you can always "
                                   "move straight up again after a GUIDE that ended below the floor.")
    # end to end: a GUIDE 60 mm down (below start - 40 mm), then the sweep as a skill call, as a MOVE, with a rotation; straight up executes
    K.write_library(tmp_path / "knowledge", "notes", [skill_def("sweep", SWEEP, ["mm"])],
                    {"kind": "explore", "run_id": None, "eval_trial_id": None, "model": None, "effort": None}, 1.0)
    P = [HOME_POSE[0], HOME_POSE[1], HOME_Z - 0.06, *HOME_POSE[3:]]
    replies = [guide(), {**call("sweep", {"mm": 39.0}), "guide_request": None, "guide_expected_m": None}, gmv([0.039, 0.0, 0.0005]),
               {**gmv([0.039, 0.0, 0.0005]), "rotation_rotvec_rad": [0.0, 0.0, 0.3]}, gmv([0.034, 0.0, 0.0201]), gmv([0.0, 0.0, 0.01]),
               gmv(None, "DONE"), lib_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "", "", "0"], replies, "--guided-explore", poses=(P,))
    rec, _ = record(run_dir)
    st = rec["steps"]
    assert code == 0 and st[0]["guide"]["answer"] == "joystick" and F.REFUSALS["explore_floor"] in st[1]["skill"]["refused"] and st[1]["skill"]["executed"] == 0
    assert st[2]["refused"] == st[3]["refused"] == F.REFUSALS["explore_floor"] and st[5].get("executed") is True
    assert st[4]["refused"] == F.REFUSALS["below_floor_start"]  # the diagonal ends above the floor but starts below it
    assert rec["bounds_base_m"]["floor_allows_up"] is True and all(p[2] >= HOME_Z - 0.06 - 1e-9 for p in moves_in_trial(sink["robot"]))


def test_a_guide_the_operator_did_not_finish_reaches_astra_as_not_completed(tmp_path):
    # the home is an h home; during the GUIDE the operator presses L34 and cancels the move to it (0): the joystick step did not finish
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "h", "e", "", "", "0", "", "0"], [guide(), gmv(None, "DONE"), lib_reply()],
                                           "--guided-explore", poses=(START, "home_and_save"))
    rec, _ = record(run_dir)
    g = rec["steps"][0]["guide"]
    assert code == 0 and g["answer"] == "not completed" and g["completed"] is False and "measured_distance_m" not in g and "pose_change" in g
    assert feedback_of(astra.turns[1])["previous_move"] == {"observation_id": "obs00", "operator_guided": True, "request": REQ, "expected_m": 0.05,
                                                             "completed": False, "pose_change": g["pose_change"]}
    assert rec["totals"]["guided_steps"] == 0 and rec["totals"]["guide_checks"] == []
    assert K.current_library(tmp_path / "knowledge")["library"]["source"]["guided_steps"] == 0


def lift_z(sink):
    """The z of every moveL target: the donor's pre-return lifts, and an episode's own moves."""
    return [kw["pose"][2] for n, kw in sink["robot"].calls if n == "move_linear"]


def test_every_automatic_return_caps_the_donor_lift_at_the_ceiling(tmp_path, monkeypatch):
    assert F.capped_lift(0.39, 0.4056, 0.10) == pytest.approx(0.0146) and 0.39 + F.capped_lift(0.39, 0.4056, 0.10) <= 0.4056 - 0.001 + 1e-12
    assert F.capped_lift(0.09, 0.4056, 0.10) == 0.10 and F.capped_lift(0.41, 0.4056, 0.10) == 0.0
    # L34 (to the robot's HOME): the sim ceiling is HOME 0.30 + 0.08 = 0.38, the lift aims 1 mm below it. From 0.35: 29 mm; from
    # 0.39: none; from 0.09: the full 100 mm
    poses = (vpose(-0.10, -0.40, 0.35), "home_and_save", vpose(-0.10, -0.40, 0.39), "home_and_save", vpose(-0.10, -0.40, 0.09), "home_and_save")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", *["2"] * 6, "0"], [], poses=poses, displace=True)
    assert code == 0 and lift_z(sink) == pytest.approx([HOME_Z, 0.379, 0.39, 0.19])  # [0] = the launch move to HOME
    assert [j["lift_m"] for j in journal(run_dir) if j["event"] == "frontier_return_lift"] == pytest.approx([0.10, 0.029, 0.0, 0.10])
    assert ("[RETURN] to start_000_home: lift +Z 29 mm (not 100: the ceiling is z 0.3800 m), then the joint move (nothing moves if the arm is "
            "already there).") in term.shown
    assert any("no lift (the TCP is at or above the ceiling z 0.3800 m)" in x for x in term.shown)
    donor = next(m for n, m in sys.modules.items() if n.endswith("run_stage_b_pre_collection"))
    assert donor.POST_TRIAL_LIFT_Z_M == 0.10  # restored after every return


def test_the_reset_after_an_episode_and_the_launch_move_are_capped_too(tmp_path, monkeypatch):
    orig = A.SimRobot.move_linear

    def joints_follow(self, pose, speed=0.1, accel=0.5, asynchronous=False):  # the episode's moves leave the start's joints, as on the arm
        orig(self, pose, speed, accel, asynchronous)
        if asynchronous:
            self.q = self.q + 0.05
    monkeypatch.setattr(A.SimRobot, "move_linear", joints_follow)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "", "0"], [smv([0.0, 0.0, 0.01]), smv(None, "DONE"), lib_reply()])
    gate = next(a for a in term.asked if a.startswith("[done] The arm stays where the trial ended"))
    assert code == 0 and "(A's reset: lift +Z 69 mm (not 100: the ceiling is z 0.3800 m), then the joint move)" in gate  # from 0.31 to 1 mm below
    assert lift_z(sink) == pytest.approx([HOME_Z, HOME_Z + 0.01, 0.379])  # the launch lift, the episode's move (A's sim logs no async flag), the reset lift
    # the launch move: HOME is not measured yet, so the cap is the measured cable limit (the sim arm starts at z 0.20)
    monkeypatch.setattr(F, "CABLE_LIMIT_Z_M", 0.25)
    tmp2 = tmp_path / "launch"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "0"], [])
    assert code == 0 and lift_z(sink) == pytest.approx([0.249])
    assert [(j["ceiling_z"], j["lift_m"]) for j in journal(run_dir) if j["event"] == "frontier_return_lift"] == [pytest.approx((0.25, 0.049))]


def test_trial_instructions_are_pinned_and_the_rejected_explore_frame_is_not_installed(tmp_path):
    """An earlier frame of the explore text must not come back. The level 2 / 3 instructions are pinned: undoing the later edits one by one
    gives the earlier versions back."""
    import hashlib
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    old = ("explore", "reflect", "manual")  # the origin "result" came later; the texts of these origins are unchanged by it
    assert tuple(sorted(F.LIBRARY_ORIGIN)) == ("explore", "manual", "reflect", "result")
    assert F.skill_instructions("result") == F.skill_instructions("reflect").replace(F.LIBRARY_ORIGIN["reflect"], F.LIBRARY_ORIGIN["result"])
    assert F.LIBRARY_ORIGIN["result"] == ("You wrote this library yourself in an earlier exploration of this cell and revised it after trials, "
                                          "including trials after which you were told the measured error.")
    assert all(F.skill_instructions(k).count(DEFER_EDIT[0]) == 1 for k in (*old, "manual_revised", "result"))
    assert {k: sha(with_the_earlier_defer_sentences(F.skill_instructions(k))) for k in (*old, "manual_revised")} == {
        "explore": "f0ecf73b6061a4a9508b3f63de33d67231587194e638880c15f859e1108bfcbc",
        "reflect": "b85ce0ab63374fb82dc1e62eb851012a22d85670b44d85dbf1c6bf711c6c2def",
        "manual": "ea2ab9b97f06632575fe09a7b1b32058406c73548b21b4fc08815f2ba7a6ff8a",
        "manual_revised": "b0a7f7f4b1a454935b202a4a85707c1eaeb29b57711a696778d67ae33812029b"}
    assert {k: sha(with_the_earlier_rotation_limits(F.skill_instructions(k))) for k in (*old, "manual_revised")} == {  # without the one rotation limit
        "explore": "b271d61a72d735f0c680a75aaccee0a04b496571cd1b23cfcf88c3b6805a7755",
        "reflect": "9639a562e546d934332b229c26deba8ae2691c3f3a70b424e07def32980c0f52",
        "manual": "c097736e5fdb3a340b45c255736f75c641a16d2b46f36adb737dc6e511d4a65a",
        "manual_revised": "fa081d5fdf858ba22c1051d1ff0d3b6fad4b83a294e93808969893a538aadddd"}
    assert {k: sha(without_the_decision_sentences(with_the_earlier_rotation_limits(F.skill_instructions(k)))) for k in (*old, "manual_revised")} == {  # without the decisions sentences too
        "explore": "2961f1f0c58d7095bbd441983c0ca6908730c9f9bf1b9a1213239e46fa4edf62",
        "reflect": "e886f0b3292f0d402018729dbd8d5055c1cd85373872774901a7648857e32cac",
        "manual": "6be9cc6fc676b0c4cfd4a98f61b60b5ff7e5416538ee4ce205dd88de4c1dcab7",
        "manual_revised": "c779785f0af393000b67cd972c5697bd832ec4d5ddfaca5af50c31380181b7ff"}
    assert {k: sha(without_the_tilt_limit(without_the_decision_sentences(with_the_earlier_rotation_limits(F.skill_instructions(k))))) for k in old} == {  # without the tilt limit and "without rotation" too
        "explore": "5f6d6115496fbc8de8814c82ee51103ba0dadd67f204363e5cab355a51339137",
        "reflect": "683e4be7d03fde37e8339db34897857e673c005e9e943cf999d542393490f1b3",
        "manual": "f5c8359db2130c2ed33fd002545eb0c7a97e6eac9b9c3f3a026909615c106578"}
    assert {k: sha(without_the_tilt_limit(without_the_decision_sentences(with_the_earlier_rotation_limits(F.skill_instructions(k)))).replace(" A longer translation, up to 0.30 m, is allowed when every point of its straight path is at or above the clearance height given at step 0; if none is set, 0.04 m holds for every move.", "")) for k in old} == {  # without the long-move sentence too
        "explore": "ae6402111a7832c0a58b495b8d16c6e1d68ace5224193d4184d67cf02cf09647",
        "reflect": "221a35d76d1545e3f9f65cd9c79427f9f6aae045d7836444b0d5767dc8dfd192",
        "manual": "3cd9ca79c27717c27ef116db728a310c4bbb6d493eb274354e9bb53d6f440819"}
    sent_to_explore = F.EXPLORE_TEXT + F.GUIDE_TEXT + F.LIBRARY_TO_IMPROVE + F.GUIDED_EXPLORE_INSTRUCTIONS
    assert not [w for w in ("measuring instrument", "REFERENCES", "held-out", "First test it as it is", "reference block") if w in sent_to_explore]
    assert not hasattr(F, "REFERENCES_TEXT") and F.DEFAULT_EXPLORE_BUDGET == 30
    assert "--explore-reference" not in F.build_parser().format_help()


# ---------------------------------------------------------------------------
# a joystick start after an L34 must not halt the session
# ---------------------------------------------------------------------------

AFTER_L34 = ["start_000_home", "start_001_joystick", "start_000_home", "start_002_joystick"]  # the L34 makes the home the start again


def starts_agree(run_dir, expected):
    """The journal's session starts, the start files and session_start.json all name the same starts."""
    adir = run_dir / "experiment_a"
    assert [j["start"]["start_id"] for j in journal(run_dir) if j["event"] == "session_start_set"] == expected
    assert sorted(p.stem for p in (adir / "starts").iterdir()) == sorted(set(expected))
    assert json.loads((adir / "session_start.json").read_text())["start_id"] == expected[-1]
    assert json.loads((adir / "starts" / f"{expected[-1]}.json").read_text())["start_id"] == expected[-1]


def test_a_joystick_start_after_l34_takes_the_next_free_number(tmp_path):
    """Menu 2 after an L34: A numbers the new start after the current one (the home, 000), so 001 again, whose exclusive write halted
    the session (exit 3, no reset)."""
    P1, P2 = vpose(-0.10, -0.40, 0.20), vpose(-0.10, -0.40, 0.22)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "2", "2", "0"], [], poses=(P1, "home_and_save", P2), displace=True)
    assert code == 0
    starts_agree(run_dir, AFTER_L34)


def test_after_l34_the_start_prompt_after_teach_g_takes_the_next_free_number(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "2", "g", "0"], [], poses=(vpose(-0.10, -0.40, 0.20), "home_and_save", G, START),
                                           displace=True)
    assert code == 0 and any(x.startswith("[TEACH G] g001_cpu_fan recorded") for x in term.shown)
    starts_agree(run_dir, AFTER_L34)


def test_after_l34_the_start_prompt_after_r_takes_the_next_free_number(tmp_path):
    B = [G[0] + 0.002, G[1], G[2] + 0.001, *G[3:]]  # one boundary pose (a box needs 2: nothing stored), then the start prompt
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "2", "r", "0", "0"], [], poses=(G, START, "home_and_save", B, vpose(-0.10, -0.40, 0.22)),
                                           displace=True)
    assert code == 0 and "[TEACH REGION] The arm stays at the last boundary pose. Joystick it to the trial start now." in term.shown
    starts_agree(run_dir, AFTER_L34)


def test_after_l34_a_g_reuse_takes_no_start_and_the_next_one_takes_the_next_free_number(tmp_path):
    """A reuse moves nothing and records no start, so it is not a trigger by itself; the next joystick start after it still collided."""
    code, *_ = run(tmp_path, ["cpu_fan", "g", "0"], [])  # run r1 saves a G
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "2", "2", "g", "p", "2", "0"], [], "--run-id", "r2",
                                     poses=(vpose(-0.10, -0.40, 0.20), "home_and_save", vpose(-0.10, -0.40, 0.22)), displace=True)
    r2 = tmp_path / "out" / "run_r2"
    assert code == 0 and [j["golden"]["id"] for j in journal(r2) if j["event"] == "frontier_golden_reused"] == ["g001_cpu_fan"]
    starts_agree(r2, AFTER_L34)


def test_a_volume_file_without_config_id_shows_an_unknown_config(tmp_path):
    """A volume without config_id (written by hand) must not stop the menu."""
    vol = {k: v for k, v in write_volume().items() if k != "config_id"}
    A.write_json(F.volume_dir(False) / "v001.json", vol)  # rewritten without the key
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "0", "0"], [])
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(vol["time"]))
    gate = next(a for a in term.asked if a.startswith("[EXPLORE] Astra may move inside"))
    assert code == 0 and f"| volume v001 (taught {when} under an unknown config) |" in term.asked[1]
    assert f"explore volume v001 (taught {when} under an unknown config):" in gate


# ---------------------------------------------------------------------------
# the handover record, moves above a taught clearance height, guidance = level 3, align first, the explore text
# ---------------------------------------------------------------------------

def write_clearance(z, live=False, n=1):
    c = {"schema": F.CLEARANCE_SCHEMA, "id": f"c{n:03d}", "run_id": "r_earlier", "config_id": "config_002", "time": 1.0e9, "z": z}
    A.write_json(F.clearance_dir(live) / f"{c['id']}.json", c)
    return c


def sent_texts(astra):
    return "\n".join([*astra.instructions, *(t["text"] for t in astra.turns)])


def test_the_handover_record_follows_the_vla_start_range_and_is_never_sent(tmp_path):
    START2 = [G[0] + 0.05, G[1], G[2] + 0.03, *G[3:]]  # 50 mm sideways from G: outside the range (40 mm)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "0"], [mv([-0.02, 0, 0]), mv([0, 0, -0.034]), end()], poses=(G, START2))
    rec, _ = record(run_dir)
    h = rec["handover"]
    assert code == 0 and [s["handover_inside"] for s in rec["steps"]] == [False, True, False]  # 30 mm sideways and 30 mm above, then 4 mm below G
    f = h["first_inside"]
    assert (f["at"], f["moves_used"], f["model_calls"]) == ("obs01", 1, 1) and f["model_time_s"] == pytest.approx(0.01) and f["vs_G"]["dz_mm"] == pytest.approx(30.0)
    assert h["left_after_entering"] is True and h["final_inside"] is False and h["range"] == F.HANDOVER
    line = next(x for x in term.shown if x.startswith("[RESULT]"))
    assert ("VLA start range (<= 40 mm sideways from G, 0 to 50 mm above, |yaw| <= 10, tilt <= 5 deg): first inside at obs01 after 1 moves, 1 Astra "
            "calls, 0 s model") in line and "left it afterwards: yes; final pose inside: no" in line
    assert next(j for j in journal(run_dir) if j["event"] == "frontier_trial_end")["handover"] == h
    sent = sent_texts(astra)
    assert not [w for w in ("handover", "VLA", "start range", "40 mm sideways") if w in sent]
    # entered by the last move of the budget: no observation after it, so the final pose is the first point inside
    tmp2 = tmp_path / "final"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "", "0"], [mv([-0.02, 0, 0])], "--budget", "1", poses=(G, START2))
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "budget_exhausted" and rec["handover"]["first_inside"]["at"] == "final"
    assert (rec["handover"]["first_inside"]["moves_used"], rec["handover"]["final_inside"], rec["handover"]["left_after_entering"]) == (1, True, False)


def test_the_trial_records_its_total_turn_and_the_turn_after_the_first_rotation_free_move(tmp_path):
    replies = [mv([0, 0, 0], [0, 0, 0.1]), mv([0.005, 0, 0]), mv([0, 0, 0], [0, 0, 0.05]), end()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "", "0"], replies)
    rec, _ = record(run_dir)
    t = rec["totals"]
    assert code == 0 and t["turn_total_deg"] == pytest.approx(math.degrees(0.15), abs=0.01)
    assert t["turn_after_first_rotation_free_move_deg"] == pytest.approx(math.degrees(0.05), abs=0.01)


def test_c_teaches_the_clearance_height_and_l34_stores_nothing(tmp_path):
    C = vpose(-0.10, -0.40, 0.35)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "c", "0"], [], poses=(C, START))
    c = json.loads((F.clearance_dir(False) / "c001.json").read_text())
    assert code == 0 and c["z"] == pytest.approx(0.35) and c["config_id"] == "adhoc" and c["pose"]["tcp_pose"] == pytest.approx(C)
    assert F.CLEARANCE_TEACH in term.shown and "| no clearance height |" in term.asked[1]
    assert f"| clearance c001 z 0.3500 m ({F.volume_taught(c)}) |" in term.asked[-1] and F.volume_taught(c).endswith(" under adhoc")
    assert not F.CLEARANCE_DIR.exists() and [j["z"] for j in journal(run_dir) if j["event"] == "clearance_height_taught"] == [pytest.approx(0.35)]
    starts_agree(run_dir, ["start_000_home", "start_001_joystick"])  # then the new start, as after r
    tmp2 = tmp_path / "l34"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "c", "0"], [], poses=("home_and_save",), displace=True)
    assert code == 0 and F.current_clearance(False)["id"] == "c001" and len(l34_rows(run_dir)) == 1  # the c001 above stays the only one
    assert "[TEACH CLEARANCE] L34: nothing stored; the arm is at the home, which is the start." in term.shown


def test_one_translation_limit_at_every_height_and_no_rule_uses_the_clearance_height():
    """A move may be 0.30 m long wherever it is, level, vertical or slanted, also below the clearance height."""
    home = down_pose([-0.14, -0.43, 0.30], 0.0)
    kw = dict(floor_z=0.10, ceiling_z=0.40, home_xy=[-0.14, -0.43], home_tcp=home)
    at = lambda z: down_pose([-0.14, -0.43, z], 0.0)  # noqa: E731
    assert F.check_move(mv([0.2, 0, 0]), at(0.32), **kw)[1] is None and F.check_move(mv([0.2, 0, -0.15]), at(0.32), **kw)[1] is None  # slanted, down low
    assert F.check_move(mv([0.0, 0, -0.15]), at(0.26), **kw)[1] is None and F.check_move(mv([0.1, 0, 0.05]), at(0.12), **kw)[1] is None
    assert F.check_move(mv([0.31, 0, 0]), at(0.32), **kw)[1] == "translation 310.0 mm exceeds the 300 mm per-move limit"
    assert F.LIMITS["max_translation_m"] == 0.30 and "max_long_translation_m" not in F.LIMITS
    assert not [n for n in ("long_translation", "below_clearance") if n in F.REFUSALS]
    with pytest.raises(TypeError):
        F.check_move(mv([0.2, 0, 0]), at(0.32), **kw, clearance_z=0.30)  # the check no longer takes the clearance height
    assert "0.04 m" not in F.INTERFACE and "clearance height" not in F.INTERFACE and "|translation_m| <= 0.30 m" in F.INTERFACE
    # every other check stays: the floor, the sideways bound, the ceiling, the rotation; and the volume
    assert F.check_move(mv([0.0, 0, -0.25]), at(0.32), **kw)[1] == F.REFUSALS["floor"]
    assert F.check_move(mv([0.1, 0, 0]), down_pose([0.25, -0.43, 0.32], 0.0), **kw)[1] == F.REFUSALS["sideways"]  # ends 0.49 m out
    assert F.check_move(mv([0.2, 0, 0.09]), at(0.32), **kw)[1] == F.REFUSALS["ceiling"]
    assert F.check_move(mv([0.2, 0, 0], [0, 0, 1.6]), at(0.32), **kw)[1] == F.REFUSALS["rotation"].format(rad=1.6)
    vol = {**VOL, "ceiling_z": 0.40}
    assert F.check_move(mv([-0.1, 0, 0]), down_pose([-0.12, -0.45, 0.32], 0.0), **kw, volume=vol)[1] == F.VOLUME_REFUSAL.format(rule=F.VOLUME_RULES["outline"])


def test_the_clearance_height_reaches_step_0_of_trials_and_explore_and_a_long_move_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SimRobot", InterpolatingSimRobot)
    write_clearance(0.17)  # START is at 0.18
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "0"], [mv([0.1, 0, 0]), end()])  # "": the clearance question
    rec, _ = record(run_dir)
    line = F.CLEARANCE_HEIGHT_LINE.format(z=0.17)
    assert code == 0 and astra.turns[0]["text"].split("\n")[1] == line == (  # the same line in trials and explore
        "CLEARANCE HEIGHT: z = 0.1700 m in the base frame. The operator taught this height with the open gripper clear of every part of the board, "
        "with a margin, anywhere over it. A move whose whole straight path stays at or above it, level or slanted, therefore passes over every "
        "part: down to this height you may travel sideways and descend in the same move.")
    assert term.asked.count(F.CLEARANCE_CONFIRM.format(id="c001", z=0.17, taught=F.volume_taught(write_clearance(0.17)))) == 1
    a = rec["steps"][0]["arrival"]
    assert rec["steps"][0].get("executed") is True and a["ended"] == "arrived" and a["duration_s"] >= 2.0  # 100 mm at 0.05 m/s: no timeout
    assert rec["bounds_base_m"]["clearance_z"] == 0.17 and rec["steps"][0]["measured_displacement"]["translation_m"][0] == pytest.approx(0.1, abs=F.ARRIVAL_POS_M)
    tmp2 = tmp_path / "explore"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "e", "", "", "", "0"], [smv(None, "DONE"), lib_reply()])  # a new launch: asked again
    assert code == 0 and astra.turns[0]["text"].split("\n")[F.EXPLORE_TEXT.count("\n") + 1] == line


@pytest.mark.parametrize("key,outcome,code_want", [("s", "operator_stop", 0), ("q", "operator_emergency_stop", A.EXIT_HALT)])
def test_s_or_q_stops_a_long_move(tmp_path, monkeypatch, key, outcome, code_want):
    monkeypatch.setattr(A, "SimRobot", InterpolatingSimRobot)
    write_clearance(0.17)
    box = {}
    term = box["term"] = Term(["cpu_fan", "g", "", "", "", "", "0"])  # "": the clearance question
    code, sink, astra, term, run_dir = run(tmp_path, None, [mv([0.2, 0, 0]), end()], on_call=key_during_moves(box, key), term=term)
    rec, _ = record(run_dir)
    s0 = rec["steps"][0]
    names = [n for n, _ in sink["robot"].calls]
    assert code == code_want and rec["outcome"] == outcome and s0["stop_key"] == key and "stop_linear" in names
    assert s0["target_tcp_base"][0] == pytest.approx(START[0] + 0.2)  # the long move was sent, not refused
    if key == "s":  # stopped well before 200 mm, then measured
        assert s0["arrival"]["ended"] == "key" and abs(s0["measured_displacement"]["translation_m"][0]) < 0.1
    else:  # q: the donor full stop stack right after the stopL, no reset
        i = len(names) - 1 - names[::-1].index("speed_stop")
        assert names[i - 1:i + 3] == ["stop_linear", "speed_stop", "stop_linear", "stop_joints"]


def test_a_library_written_with_guidance_is_level_3_only_and_keeps_the_mark(tmp_path):
    assert "neutral surfaces" not in F.GUIDE_TEXT and "stops before any contact" in F.GUIDE_TEXT and "never to find where a component is" not in F.GUIDE_TEXT
    P = [HOME_POSE[0], HOME_POSE[1], HOME_Z - 0.03, *HOME_POSE[3:]]
    code, *_ = run(tmp_path, ["cpu_fan", "e", "", "", "", "0"], [guide(), gmv(None, "DONE"), lib_reply()], "--guided-explore", poses=(P,))
    src = K.current_library(tmp_path / "knowledge")["library"]["source"]
    assert code == 0 and (src["guided_steps"], src["operator_guidance"]) == (1, True)
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "0"], [], "--run-id", "r2", "--level", "2")  # level 2 refuses it
    assert code == 0 and "[TRIAL] refused, nothing moved: library v001 was written with operator guidance: level 3 only." in term.shown
    assert astra.threads == [] and moves_in_trial(sink["robot"]) == [] and not (tmp_path / "out" / "run_r2" / "astra").exists()
    code, *_ = run(tmp_path, ["cpu_fan", "e", "", "", "0"], [smv(None, "DONE"), lib_reply("revised notes")], "--run-id", "r3")  # unguided revision
    lib = K.current_library(tmp_path / "knowledge")
    assert code == 0 and lib["version"] == 2 and lib["library"]["source"]["operator_guidance"] is True and "guided_explore" not in lib["library"]["source"]
    ref = saved_g_folder(tmp_path)
    # "g": run r2 saved a G, so the reuse question comes first (Enter = teach by joystick)
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv(None, "DEFER"), result_reply()], "--run-id", "r4", "--level", "3",
                                     "--reference-dir", str(ref))
    rec, _ = record(tmp_path / "out" / "run_r4")
    assert code == 0 and rec["level"] == 3 and rec["information"]["library_version"] == 2 and len(astra.threads) == 1  # level 3 accepts it
    assert "first_inside" in rec["handover"] and not [w for w in ("handover", "VLA", "start range") if w in sent_texts(astra)]  # nor in RESULT
    # an unguided library is not marked, and a declined or unfinished GUIDE does not mark one
    tmp2 = tmp_path / "plain"
    tmp2.mkdir()
    code, *_ = run(tmp2, ["cpu_fan", "e", "", "n", "", "0"], [guide(), gmv(None, "DONE"), lib_reply()], "--guided-explore", poses=())
    assert code == 0 and "operator_guidance" not in K.current_library(tmp2 / "knowledge")["library"]["source"]


def test_every_trial_goal_asks_to_align_with_the_board_first_and_explore_does_not(tmp_path):
    # aligning with the board is the core's job, done once at the beginning; a trial's goal says the start is
    # already turned and names no other component as a direction reference;
    # roughly right, and a small correction by the target's own edges is allowed
    assert F._START == (" The start pose already has the tool turned roughly the right way for this target, with the wrist camera on the correct "
                        "side; this was set before the episode. Do not turn the tool to another side; you may correct a small error of direction "
                        "by the target's own edges.")
    for comp, goal in F.GOALS.items():
        assert goal.endswith(F._START + F._DEFER) and "Two long parts show its direction" not in goal and "turn the tool the shorter way" not in goal
        assert "nearest the gripper" not in goal and " mm" not in goal
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "", "0"], [smv(None, "DONE"), lib_reply()])
    assert code == 0 and "turn the tool the shorter way" not in sent_texts(astra)


def test_an_unreadable_volume_or_clearance_file_is_shown_and_fails_closed(tmp_path):
    """A taught file that is not valid JSON does not halt the menu and fails closed: an unreadable newest volume refuses
    explore and trials, an unreadable clearance height is not told; each names the file."""
    vfile, cfile = F.volume_dir(False) / "v001.json", F.clearance_dir(False) / "c001.json"
    for path in (vfile, cfile):
        path.parent.mkdir(parents=True)
        path.write_text('{"id": "v001", "outline_xy_m": [')  # cut off mid-write
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "0"], [])
    menu = term.asked[1]
    assert code == 0 and f"| v001 UNREADABLE (not used: {vfile}) |" in menu and f"c001 UNREADABLE (not used: {cfile})" in menu
    assert ("[EXPLORE] refused, nothing moved: the newest explore volume file {vfile} is unreadable. Teach the volume again (v) or move "
            "that file away.").format(vfile=vfile) in term.shown
    assert astra.threads == [] and moves_in_trial(sink["robot"]) == []
    tmp3 = tmp_path / "trial_refused"  # trials use the volume, so an unreadable one refuses a trial as well
    tmp3.mkdir()
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "g", "", "", "0"], [])
    assert code == 0 and astra.threads == [] and ("[TRIAL] refused, nothing moved: the newest explore volume file {vfile} is unreadable. Teach the "
                                                  "volume again (v) or move that file away.").format(vfile=vfile) in term.shown
    vfile.unlink()  # without a volume: the unreadable clearance height is not told (no rule depends on it)
    tmp2 = tmp_path / "trial"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [mv([0.31, 0, 0]), end("DEFER")])
    rec, _ = record(run_dir)
    assert code == 0 and f"[CLEARANCE] c001 not used: {cfile} is unreadable. Astra is told that none has been taught in this trial." in term.shown
    assert F.NO_CLEARANCE_HEIGHT_LINE == "CLEARANCE HEIGHT: none has been taught." and F.NO_CLEARANCE_HEIGHT_LINE in astra.turns[0]["text"]
    assert rec["steps"][0]["refused"] == "translation 310.0 mm exceeds the 300 mm per-move limit" and rec["bounds_base_m"]["clearance_z"] is None
    assert "unreadable. Teach the volume again" not in "\n".join(term.shown) and "volume" not in rec["bounds_base_m"]

# ---------------------------------------------------------------------------
# the safety envelope, leaks, structure
# ---------------------------------------------------------------------------

TILT = '''def tilt(tcp, rad):
    return [{"translation_m": [0.0, 0.0, 0.0], "rotation_rotvec_rad": [rad, 0.0, 0.0]}]
'''


def envelope(**kw):
    """check_move's bounds as in a trial: HOME straight down at (-0.14, -0.43, 0.30), a floor well below, ceiling 0.40."""
    return dict(floor_z=0.10, ceiling_z=0.40, home_xy=[-0.14, -0.43], home_tcp=down_pose([-0.14, -0.43, 0.30], 0.0)) | kw


def test_the_tool_may_tilt_at_most_10_degrees_from_its_direction_at_home(tmp_path):
    at = down_pose([-0.10, -0.40, 0.25], 0.0)
    assert F.check_move(mv([0, 0, 0], [0.15, 0, 0]), at, **envelope())[1] is None  # 8.6 degrees
    tilted = F.move_target(at, [0, 0, 0], [0.15, 0, 0])
    assert F.check_move(mv([0, 0, 0], [0.15, 0, 0]), tilted, **envelope())[1] == F.REFUSALS["tilt_from_home"].format(deg=math.degrees(0.3), limit=10)
    assert F.check_move(mv([0, 0, 0], [0.3, 0, 0]), at, **envelope())[1] == "the target would tilt the tool's z axis 17 degrees from its direction at HOME; the limit is 10"
    assert F.check_move(mv([0, 0, 0], [0, 0, 0.3]), at, **envelope())[1] is None  # a turn about the vertical is no tilt
    assert F.check_move(mv([0.01, 0, 0]), tilted, **envelope())[1] is None  # back from 8.6 degrees: allowed
    assert "or tilt the tool's z axis more than 10 degrees from its direction at HOME" in F.INTERFACE
    # end to end: a MOVE and a skill move (level 2) that tilt too far are refused and fed back
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [mv([0, 0, 0], [0.3, 0, 0]), end("DEFER")])
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"].startswith("the target would tilt the tool's z axis 17 degrees")
    tmp2 = tmp_path / "skill"
    tmp2.mkdir()
    K.write_library(tmp2 / "knowledge", "notes", [skill_def("tilt", TILT, ["rad"])], {"kind": "manual", "run_id": None, "eval_trial_id": None,
                                                                                     "model": None, "effort": None}, 1.0)
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "", "0"], [call("tilt", {"rad": 0.2}), smv(None, "DEFER"), reflect()], "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and "would tilt the tool's z axis 11 degrees" in rec["steps"][0]["skill"]["refused"] and rec["steps"][0]["skill"]["executed"] == 0


def test_the_clearance_height_is_confirmed_once_per_launch_and_never_below_the_keep_out(tmp_path):
    c = write_clearance(0.17)
    confirm = F.CLEARANCE_CONFIRM.format(id="c001", z=0.17, taught=F.volume_taught(c))
    assert confirm.startswith(f"[CLEARANCE] c001: z = 0.1700 m, taught {time.strftime('%Y-%m-%d %H:%M', time.localtime(1.0e9))} under config_002. "
                              "Still valid for this board and gripper?")
    answers = ["cpu_fan", "g", "", "0", "", "", "", "", "", "0"]  # trial: 0 at the question; trial: Enter, reset; trial (not asked), reset
    code, sink, astra, term, run_dir = run(tmp_path, answers, [end("DEFER"), end("DEFER")])
    rows = [j["event"] for j in journal(run_dir)]
    assert code == 0 and term.asked.count(confirm) == 2 and rows.count("frontier_clearance_rejected") == 1 and rows.count("frontier_clearance_confirmed") == 1
    assert "[TRIAL] cancelled, nothing moved. Teach a new clearance height with c." in term.shown and len(astra.threads) == 2
    # a clearance height below the active keep-out's floor: refused when taught, not used when stored earlier
    tmp2 = tmp_path / "keep_out"
    tmp2.mkdir()
    write_volume()  # its keep-out floor is z 0.17
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "c", "0"], [], poses=(vpose(-0.10, -0.40, 0.15), START))
    assert code == 0 and ("[TEACH CLEARANCE] refused, nothing stored: its z 0.1500 m is below the keep-out floor z 0.1700 m of volume v001. "
                          "The arm stays at this pose. Joystick it to the start now.") in term.shown and F.current_clearance(False)["id"] == "c001"
    write_clearance(0.16, n=2)
    tmp3 = tmp_path / "stored_below"
    tmp3.mkdir()
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "g", "", "", "0"], [end("DEFER")])
    assert code == 0 and ("[CLEARANCE] c002 not used: its z 0.1600 m is below the keep-out floor z 0.1700 m of volume v001. Astra is told "
                          "that none has been taught in this trial.") in term.shown and F.NO_CLEARANCE_HEIGHT_LINE in astra.turns[0]["text"]


def test_a_clearance_height_taught_in_this_launch_needs_no_question(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "c", "g", "", "", "0"], [end("DEFER")], poses=(vpose(-0.10, -0.40, 0.25), START, G, START))
    assert code == 0 and not any(a.startswith("[CLEARANCE]") for a in term.asked) and F.CLEARANCE_HEIGHT_LINE.format(z=0.25) in astra.turns[0]["text"]


def test_the_trial_sideways_bound_is_the_disc_and_the_reach_and_trials_ignore_the_volume(tmp_path):
    """Without a taught volume a trial is bounded by the disc around HOME and the reach. With one, a trial uses the volume's outline and roof,
    keeps its own floor, ignores the keep-out, and is refused before anything moves when the start or G lies outside the volume (one that
    does not contain G would refuse every trial)."""
    square = [[-0.095, -0.48], [-0.06, -0.48], [-0.06, -0.44], [-0.095, -0.44]]  # around START (-0.08, -0.46); G (-0.10, -0.45) is 5 mm outside it
    far = dict(home_xy=[0.5, -0.5], home_tcp=down_pose([0.5, -0.5, 0.30], 0.0))  # inside the disc, beyond the reach
    assert F.check_move(mv([0.03, -0.02, 0]), down_pose([0.55, -0.55, 0.25], 0.0), **envelope(**far))[1] == F.REFUSALS["reach"]  # 0.813 m
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([0.03, 0, 0]), end("DEFER")])
    rec, _ = record(run_dir)
    b = rec["bounds_base_m"]
    assert code == 0 and rec["steps"][0].get("executed") is True and "outline_xy" not in b and b["max_from_home_xy"] == 0.45
    assert b["max_from_base_m"] == 0.80 and "volume" not in b and b["floor_z"] == pytest.approx(G[2] - 0.005)  # G's floor, the disc, the reach
    assert "TAUGHT VOLUME" not in astra.turns[0]["text"]
    write_volume(outline_xy_m=square)  # the start is inside it, G is not
    tmp2 = tmp_path / "g_outside"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "", "0"], [])
    assert code == 0 and astra.threads == [] and F.GOAL_OUTSIDE_VOLUME.format(component="cpu_fan", rule=F.VOLUME_RULES["outline"], vid="v001") in term.shown
    assert {(j["rule"], j.get("golden_id") is not None) for j in journal(run_dir) if j["event"] == "frontier_trial_refused"} == {("outline", True)}  # each Enter
    write_volume()  # the square that contains HOME, the start and G; it has a keep-out over the board (floor 0.17), which a trial ignores
    tmp3 = tmp_path / "inside"
    tmp3.mkdir()
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "g", "", "", "", "0"], [mv([0.0, 0.0, -0.02]), end("DEFER")])
    rec, _ = record(run_dir)
    b = rec["bounds_base_m"]
    assert code == 0 and rec["steps"][0].get("executed") is True  # 0.18 -> 0.16: below the keep-out's floor, above G's floor
    assert b["volume"]["id"] == "v001" and b["volume"]["keep_out"] is None and "max_from_home_xy" not in b
    assert b["floor_z"] == pytest.approx(G[2] - 0.005) and b["floor_rule"] == F.REFUSALS["floor"] and b["ceiling_z"] == pytest.approx(HOME_Z + 0.05)
    assert F.TRIAL_VOLUME_LINE.format(ceiling_z=HOME_Z + 0.05) in astra.turns[0]["text"] and "its ceiling is at most z = 0.3500 m" in astra.turns[0]["text"]


def test_the_return_lift_rises_to_the_clearance_height(tmp_path):
    assert F.capped_lift(0.10, 0.4056, 0.10, 0.35) == pytest.approx(0.25) and F.capped_lift(0.30, 0.4056, 0.10, 0.35) == 0.10
    assert F.capped_lift(0.10, 0.4056, 0.10, 0.45) == pytest.approx(0.3046) and F.capped_lift(0.10, 0.4056, 0.10) == 0.10
    write_clearance(0.30)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "2", "0"], [], poses=(vpose(-0.10, -0.40, 0.10), "home_and_save"), displace=True)
    assert code == 0 and lift_z(sink) == pytest.approx([HOME_Z, 0.30])  # the launch move, then L34 from 0.10 up to the clearance height
    assert [j["lift_m"] for j in journal(run_dir) if j["event"] == "frontier_return_lift"] == pytest.approx([0.10, 0.20])
    assert ("[RETURN] to start_000_home: lift +Z 200 mm (up to the clearance height z 0.3000 m, at most to the ceiling z 0.3800 m), then the joint "
            "move (nothing moves if the arm is already there).") in term.shown


def test_level3_lessons_are_not_stored_after_a_floor_refusal(tmp_path):
    ref = saved_g_folder(tmp_path)
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv([0, 0, -0.04]), smv(None, "DEFER"), result_reply()],
                                           "--level", "3", "--reference-dir", str(ref))
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"] == F.REFUSALS["floor"]
    assert post_record(run_dir)["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)"
    assert K.latest_lessons(tmp_path / "knowledge", "cpu_fan") in (None, [])


def test_a_library_first_written_by_hand_keeps_that_origin_through_revisions(tmp_path):
    store(tmp_path, kind="manual")
    code, *_ = run(tmp_path, ["cpu_fan", "e", "", "", "0"], [smv(None, "DONE"), lib_reply("revised notes")])  # explore revises it: v002
    src = K.current_library(tmp_path / "knowledge")["library"]["source"]
    assert code == 0 and (src["kind"], src["manual_origin"]) == ("explore", True)
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DEFER"), reflect(revise=True), lib_reply("third")],
                                     "--run-id", "r2", "--level", "2")
    lib = K.current_library(tmp_path / "knowledge")
    assert code == 0 and astra.instructions == [F.skill_instructions("manual_revised")] and F.MANUAL_REVISED_ORIGIN in astra.instructions[0]
    assert "You wrote this library yourself" not in astra.instructions[0]
    assert lib["version"] == 3 and (lib["library"]["source"]["kind"], lib["library"]["source"]["manual_origin"]) == ("reflect", True)  # kept again
    assert F.library_origin({"kind": "explore"}) == "explore" and F.library_origin({"kind": "reflect", "manual_origin": True}) == "manual_revised"


def test_the_library_request_no_longer_asks_for_unmeasurable_numbers():
    for text in (F.LIBRARY_REQUEST, F.LIBRARY_FORCED, F.LIBRARY_REVISE):
        assert "offset from the reported TCP" not in text and "jaw gap" not in text and "the image scale at known heights" in text
    assert "You probe the cell with moves and write" in F.EXPLORE_INSTRUCTIONS and "small moves" not in F.EXPLORE_INSTRUCTIONS


def test_a_text_built_from_another_needs_its_anchor_exactly_once():
    assert F.replace_once("a b c", "b", "x") == "a x c"
    for text in ("a b a", "a c"):
        with pytest.raises(ValueError, match="not once"):
            F.replace_once(text, "a" if "b" in text else "b", "x")
    assert F.GUIDE_ANSWER in F.ANSWER_EXPLORE_GUIDED and F.GUIDE_TEXT in F.GUIDED_EXPLORE_INSTRUCTIONS


class Rows:
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append((event, kw))


def test_the_robot_guard_halts_a_commanded_rise_above_the_cable_height():
    session = types.SimpleNamespace(home_tcp=[-0.16, -0.58, 0.3256, math.pi, 0.0, 0.0], journal=Rows())
    robot = A.SimRobot([0.0] * 6)
    robot.tcp[2] = 0.39
    guard = F.RobotGuard(robot, session)
    assert guard.limit_z() == pytest.approx(0.4056)  # the ceiling, 1.6 mm above the measured cable limit on the real arm
    with pytest.raises(A.Halt, match="robot guard"):
        guard.move_linear([*robot.tcp[:2], 0.49, *robot.tcp[3:]])
    assert robot.count("move_linear") == 0 and guard.fired[0]["target_z"] == pytest.approx(0.49) and session.journal.rows[0][0] == "frontier_robot_guard"
    guard.move_linear([*robot.tcp[:2], 0.40, *robot.tcp[3:]])  # below it: sent
    robot.tcp[2] = 0.45  # the operator's joystick left the arm above it: a move that does not rise further is sent (the donor's zero lift)
    guard.move_linear(list(robot.tcp))
    with pytest.raises(A.Halt):
        guard.move_linear([*robot.tcp[:2], 0.46, *robot.tcp[3:]])
    assert robot.count("move_linear") == 2 and guard.get_tcp_pose_raw()[2] == pytest.approx(0.45)  # everything else is delegated
    session.home_tcp = None  # before HOME is measured (the launch move): the measured cable limit
    assert guard.limit_z() == F.CABLE_LIMIT_Z_M


def test_the_guard_would_have_caught_the_uncapped_lift(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "capped_lift", lambda z, ceiling, full, clearance_z=None: full)  # as without a cap: always +0.10 m
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "2", "0"], [], poses=(vpose(-0.10, -0.40, 0.35), "home_and_save"), displace=True)
    assert code == A.EXIT_HALT and max(lift_z(sink)) < 0.40  # the lift to 0.45 was never sent
    assert [j["target_z"] for j in journal(run_dir) if j["event"] == "frontier_robot_guard"] == [pytest.approx(0.45)]


class FuzzTerm(Term):
    """Answers by prompt: the menu from a script, Enter / a at every gate and approval, so random sessions run without a fixed answer list."""

    def __init__(self, menu):
        super().__init__([])
        self.menu, self.count = list(menu), 0

    def ask(self, prompt):
        if prompt == F.VERDICT_PROMPT:
            return super().ask(prompt)
        self.asked.append(prompt)
        self.count += 1
        if self.count > 400:
            return None
        if prompt.startswith("Component"):
            return "cpu_fan"
        if "Inspect pose, gripper and scene." in prompt:
            return self.menu.pop(0) if self.menu else "0"
        if prompt.startswith("Approve"):
            return "a"
        if "Next:" in prompt or prompt.startswith("[TEACH VOLUME] Keep-out"):
            return "0"
        return ""  # the explore gate, the clearance question, the reset gate, an L34 confirmation, "G for ...": go


class FuzzAstra(FakeAstra):
    """Random decisions on whatever schema it is given: short and long moves (some rotate or tilt), DONE after a few steps."""

    def __init__(self, rng):
        super().__init__([])
        self.rng = rng

    def turn(self, thread, text, images, schema=F.SCHEMA):
        self.turns.append({"thread": thread, "text": text, "images": [str(p) for p in images], "schema": schema})
        rng, props = self.rng, schema.get("properties", {})
        if "decision" not in props:
            reply = lib_reply() if "skills" in props else result_reply() if "lessons" in props else reflect()  # RESULT has revise_library too
        elif rng.random() < 0.15:
            reply = {k: None for k in schema["required"]} | {"decision": "DONE", "reason": "fuzz"}
        else:
            kind = rng.choice(["climb", "long", "long", "short"])  # climb above the clearance height, then long transits
            t = ([0.0, 0.0, 0.04] if kind == "climb" else [rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(0.0, 0.02)] if kind == "long"
                 else [rng.uniform(-0.03, 0.03) for _ in range(3)])
            r = rng.choice([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, rng.uniform(-0.3, 0.3)], [rng.uniform(-0.3, 0.3), 0.0, 0.0]])
            reply = {k: None for k in schema["required"]} | {"decision": "MOVE", "translation_m": t, "rotation_rotvec_rad": r, "reason": "fuzz"}
        return {"raw": json.dumps(reply), "elapsed_s": 0.01, "turn_id": f"turn-{len(self.turns)}", "context_compactions": 0}


@pytest.mark.parametrize("seed", range(6))
def test_random_sessions_never_fire_the_robot_guard(tmp_path, seed):
    """Random menu sequences (trial, explore, a clearance height and long moves, joystick starts, L34, h, resets): the guard never fires and
    no moveL target is ever above the cable height (the sim ceiling is HOME 0.30 + 0.08 = 0.38, below CABLE_LIMIT_Z_M)."""
    import random
    rng = random.Random(seed)
    menu, poses = ["g", "c"], [G, START, vpose(-0.10, -0.42, rng.uniform(0.22, 0.30)), START]  # G and a start; a clearance height and a start
    for _ in range(8):
        choice = rng.choice(["", "", "e", "2", "2", "h"])
        menu.append(choice)
        if choice == "2":
            poses.append(rng.choice([vpose(rng.uniform(-0.2, 0.0), rng.uniform(-0.55, -0.35), rng.uniform(0.12, 0.40)), "home_and_save"]))
    term = FuzzTerm(menu)
    code, sink, astra, term, run_dir = run(tmp_path, None, [], "--budget", "8", "--explore-budget", "8", poses=poses, displace=True, term=term,
                                           astra=FuzzAstra(rng))
    rows = journal(run_dir)
    assert not [j for j in rows if j["event"] == "frontier_robot_guard"] and max(lift_z(sink)) <= F.CABLE_LIMIT_Z_M
    assert code in (0, A.EXIT_HALT) and not [j for j in rows if j["event"] == "halt" and "robot guard" in str(j)]
    assert sum(1 for j in rows if j["event"] == "menu_choice") >= 3  # the session got through several menu choices


# ---------------------------------------------------------------------------
# scored trials, a pinned library version
# ---------------------------------------------------------------------------

def test_scored_trials_need_the_pinned_texts_and_allow_trials_and_g_only(tmp_path, monkeypatch):
    code, sink, astra, term, _ = run(tmp_path, [], [], "--pin-texts")
    pin = json.loads(F.SCORED_PIN_PATH.read_text())
    assert code == A.EXIT_OK and sink == {} and {k: pin[k] for k in F.scored_texts()} == F.scored_texts()  # nothing moved
    assert isinstance(pin["goals"], str) and "manual_revised" in pin["skill_instructions"]
    code, *_ = run(tmp_path / "x", [], [], "--scored")
    assert code == A.EXIT_REFUSED  # no --placement-id
    answers = ["cpu_fan", "e", "r", "v", "c", "g", "", "", "0"]
    code, sink, astra, term, run_dir = run(tmp_path, answers, [end("DEFER")], "--scored", "--placement-id", "P07")
    rec, _ = record(run_dir)
    assert code == 0 and (rec["scored"], rec["placement_id"]) == (True, "P07") and "| SCORED P07" in term.asked[1] and "(frozen)" in term.asked[1]
    for key in ("e", "r", "v", "c"):
        assert f"[SCORED] refused: {key} is not allowed in a scored launch (--scored): trials, g, 2, 3, h and l only." in term.shown
    session = next(j for j in journal(run_dir) if j["event"] == "frontier_session")
    assert (session["scored"], session["placement_id"], session["frozen"]) == (True, "P07", True)
    import hashlib
    pin_sha = hashlib.sha256(F.SCORED_PIN_PATH.read_bytes()).hexdigest()  # a later re-pin is visible in old records
    assert rec["scored_pin_sha256"] == session["scored_pin_sha256"] == pin_sha
    assert rec["scored_code_sha256"] == session["scored_code_sha256"] == F.code_hashes() and set(F.code_hashes()) == {
        "frontier_approach.py", "frontier_knowledge.py", "codex_astra.py", "golden_pose.py"}
    monkeypatch.setitem(F.GOALS, "cpu_fan", "a different text")  # any text change: the launch is refused
    code, sink, *_ = run(tmp_path / "y", [], [], "--scored", "--placement-id", "P07")
    assert code == A.EXIT_REFUSED and sink == {}
    F.SCORED_PIN_PATH.unlink()
    code, *_ = run(tmp_path / "z", [], [], "--scored", "--placement-id", "P07")
    assert code == A.EXIT_REFUSED


def test_library_version_pins_a_version_for_trials_read_only(tmp_path):
    store(tmp_path, notes="version one")
    K.write_library(tmp_path / "knowledge", "version two", lib_reply()["skills"], {"kind": "manual", "run_id": None, "eval_trial_id": None,
                                                                                  "model": None, "effort": None}, 2.0)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "g", "", "", "0"], [smv(None, "DEFER"), reflect(revise=True), lib_reply("v3?")],
                                           "--level", "2", "--library-version", "1")
    rec, _ = record(run_dir)
    assert code == 0 and "[EXPLORE] refused, nothing moved: --library-version 1 pins the library for trials (read-only)." in term.shown
    assert (rec["information"]["library_version"], rec["library_version_pinned"]) == (1, 1) and "LIBRARY (version v001)" in astra.turns[0]["text"]
    assert '"notes": "version one"' in astra.turns[0]["text"] and K.current_library(tmp_path / "knowledge")["version"] == 2  # nothing written
    assert "library v001 (pinned) (frozen)" in term.asked[1] and post_record(run_dir)["stored"] == "not stored: the knowledge directory is frozen"
    code, *_ = run(tmp_path / "x", [], [], "--library-version", "5")
    assert code == A.EXIT_REFUSED


# ---------------------------------------------------------------------------
# the climb to the ceiling, the drift of settled reads, a tilt that is reduced, a volume of another placement
# ---------------------------------------------------------------------------

def test_a_volume_taught_above_the_session_ceiling_is_capped_and_the_guard_never_fires(tmp_path):
    """A volume ceiling of 0.42, Astra climbs +0.04, +0.005, +0.03 from HOME (the volume is used up to HOME + 0.05
    = 0.35 in sim; guard height 0.404)."""
    write_volume(ceiling_z=0.42)
    replies = [smv([0.0, 0.0, 0.04]), smv([0.0, 0.0, 0.005]), smv([0.0, 0.0, 0.03]), smv(None, "DONE"), lib_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "e", "", "a", "", "0"], replies)
    rec, _ = record(run_dir)
    assert code == 0 and "its ceiling is at most z = 0.3500 m and is lower toward the volume's sides" in astra.turns[0]["text"] and "0.4200" not in sent_texts(astra)
    assert [s.get("executed") for s in rec["steps"][:2]] == [True, True] and rec["steps"][2]["refused"] == F.VOLUME_REFUSAL.format(rule=F.VOLUME_RULES["ceiling"])
    assert not [j for j in journal(run_dir) if j["event"] == "frontier_robot_guard"] and max(lift_z(sink)) <= HOME_Z + 0.08 + 1e-9
    assert F.capped_volume({"ceiling_z": 0.39}, 0.38) == {"ceiling_z": 0.38, "taught_ceiling_z": 0.39} and F.capped_volume({"ceiling_z": 0.3}, 0.38) == {"ceiling_z": 0.3}


def test_a_return_lift_with_read_drift_does_not_fire_the_guard(tmp_path, monkeypatch):
    """Settled TCP reads that drift 20 micrometres per read, the session ceiling above the cable height (as on the arm, 0.4056
    against 0.404; here 0.38 against 0.37), L34 from 0.35. A lift that aimed at the ceiling and a guard without a tolerance would fire."""
    monkeypatch.setattr(F, "CABLE_LIMIT_Z_M", 0.37)
    orig = A.SimRobot.get_tcp_pose_raw

    def drifting(self):
        self.reads = getattr(self, "reads", 0) + 1
        p = np.array(orig(self), dtype=float)
        p[2] += 20e-6 * self.reads
        return p
    monkeypatch.setattr(A.SimRobot, "get_tcp_pose_raw", drifting)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "2", "2", "0"], [], poses=(vpose(-0.10, -0.40, 0.35), "home_and_save"), displace=True)
    assert code == 0 and not [j for j in journal(run_dir) if j["event"] == "frontier_robot_guard"] and len(l34_rows(run_dir)) == 1
    assert lift_z(sink)[-1] == pytest.approx(0.379, abs=0.0005)  # 1 mm below the ceiling, plus the drift
    assert F.GUARD_TOLERANCE_M == 0.002 and F.LIFT_MARGIN_M == 0.001


def test_a_tilted_start_is_refused_and_the_tilt_rule_never_traps_the_arm(tmp_path):
    tilted = F.move_target(START, [0, 0, 0], [0.25, 0, 0])  # 14 degrees
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "0"], [], poses=(G, tilted))
    assert code == 0 and astra.threads == [] and ("[TRIAL] refused, nothing moved: the start's tool is tilted 14 degrees from its direction at HOME, "
                                                  "beyond the 10 degree limit: joystick a new start (2) with the tool vertical.") in term.shown
    tmp2 = tmp_path / "explore"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "2", "e", "0"], [], poses=(tilted,))
    assert code == 0 and astra.threads == [] and any(x.startswith("[EXPLORE] refused, nothing moved: the start's tool is tilted 14 degrees") for x in term.shown)
    # the rule: a target beyond 10 degrees is refused only when it is more tilted than the pose now
    at = F.move_target(down_pose([-0.10, -0.40, 0.25], 0.0), [0, 0, 0], [0.26, 0, 0])  # 15 degrees
    assert F.check_move(mv([0.01, 0, 0]), at, **envelope())[1] is None  # keeps the tilt
    assert F.check_move(mv([0, 0, 0], [-0.1, 0, 0]), at, **envelope())[1] is None  # reduces it
    assert F.check_move(mv([0, 0, 0], [0.05, 0, 0]), at, **envelope())[1].startswith("the target would tilt the tool's z axis 18 degrees")
    # the stuck case: below the explore floor (after a GUIDE) and tilted 15 degrees: straight up passes, so the arm is never trapped
    below = F.move_target(down_pose([0.0, -0.4, 0.24], 0.0), [0, 0, 0], [0.26, 0, 0])
    kw = dict(floor_z=0.26, ceiling_z=0.38, home_xy=[-0.14, -0.43], home_tcp=HOME_POSE, floor_rule=F.REFUSALS["explore_floor"], floor_allows_up=True)
    assert F.check_move(mv([0.0, 0.0, 0.01]), below, **kw)[1] is None
    # end to end: a GUIDE leaves the tool tilted 15 degrees below the floor; Astra's straight-up moves are executed
    P = F.move_target(HOME_POSE, [0.0, 0.0, -0.06], [0.26, 0.0, 0.0])
    tmp3 = tmp_path / "guided"
    tmp3.mkdir()
    replies = [guide(), gmv([0.0, 0.0, 0.01]), gmv([0.0, 0.0, 0.02]), gmv(None, "DONE"), lib_reply()]
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "e", "", "", "a", "", "0"], replies, "--guided-explore", poses=(P,))
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["guide"]["answer"] == "joystick" and [s.get("executed") for s in rec["steps"][1:3]] == [True, True]


# ---------------------------------------------------------------------------
# the scored pin covers every text that can be sent
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# a level-3 revision sends only what it changes; every other paragraph and skill of
# the library the episode was given is carried over as it is
# ---------------------------------------------------------------------------

def test_changes_replace_delete_and_add_paragraphs_and_skills_and_everything_else_is_carried_over():
    a, b, c = skill_def("steps", STEPS, ["mm", "n"]), skill_def("down", DOWN, ["mm"]), skill_def("up", DOWN.replace("down", "up").replace("-mm", "mm"), ["mm"])
    lib = {"notes": "one\n\ntwo, first line\nsecond line\n \nthree\n\n\nfour", "skills": [a, b], "source": {"kind": "result"}, "version": 7}
    assert F.note_paragraphs(lib["notes"]) == ["one", "two, first line\nsecond line", "three", "four"]
    assert F.numbered_paragraphs(lib["notes"]) == "[1] one\n[2] two, first line\nsecond line\n[3] three\n[4] four"
    new_b = {**b, "description": "down, rewritten"}
    out, problems = F.apply_library_changes(lib, changes(notes=[(2, "TWO\n\ntwo and a half"), (3, ""), (0, "five")], skills=[new_b, c]))
    assert problems == [] and out == {"notes": "one\n\nTWO\n\ntwo and a half\n\nfour\n\nfive", "skills": [a, new_b, c]}
    assert out["skills"][0] is a  # an unnamed skill is the same object: nothing of it is typed again
    out, problems = F.apply_library_changes(lib, changes(remove=["steps"]))
    assert problems == [] and out == {"notes": "one\n\ntwo, first line\nsecond line\n\nthree\n\nfour", "skills": [b]}
    out, problems = F.apply_library_changes(lib, changes())  # nothing changed: the same library (then "equal to the current version")
    assert problems == [] and out["skills"] == [a, b] and K.same_library({**lib, **out}, {**lib, "notes": out["notes"]})
    out, problems = F.apply_library_changes(lib, changes(notes=[(5, "x"), (2, "y"), (2, "z"), (-1, "w")], skills=[c, c], remove=["nope", "up"]))
    assert out is None and problems == ["notes: there is no paragraph -1 (the notes have 4 paragraphs)", "notes: there is no paragraph 5 (the notes have 4 paragraphs)",
                                        "notes: paragraph 2 is changed more than once", "skills: up is sent more than once",
                                        "remove_skills: there is no skill nope", "remove_skills: there is no skill up",
                                        "remove_skills: up is also sent as a changed skill"]
    assert F.apply_library_changes(lib, changes(skills=[new_b], remove=["down"]))[1] == ["remove_skills: down is also sent as a changed skill"]
    assert F.LIBRARY_CHANGES_SCHEMA["required"] == ["notes", "skills", "remove_skills"] and F.LIBRARY_CHANGES_SCHEMA["properties"]["skills"] is F.LIBRARY_SCHEMA["properties"]["skills"]
    assert F.schema_problem(changes(notes=[(1, "x")], skills=[c], remove=["down"]), F.LIBRARY_CHANGES_SCHEMA) is None
    assert F.schema_problem(lib_reply(), F.LIBRARY_CHANGES_SCHEMA) is not None  # a whole library is not a revision any more


def test_a_revision_adds_a_skill_and_a_paragraph_and_the_rest_of_the_library_is_byte_identical(tmp_path):
    store(tmp_path, kind="explore", notes="first paragraph\n\nsecond paragraph")
    up = skill_def("up", DOWN.replace("down", "up").replace("-mm", "mm"), ["mm"])
    replies = [smv(None, "DONE"), result_reply(revise=True), changes(notes=[(2, "second paragraph, corrected"), (0, "a third paragraph")], skills=[up])]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "3")
    v1, v2 = (json.loads((tmp_path / "knowledge" / "library" / f"v00{n}.json").read_text()) for n in (1, 2))
    assert code == 0 and astra.turns[2]["text"] == F.LIBRARY_CHANGES_RESULT.format(paragraphs="[1] first paragraph\n[2] second paragraph")
    assert v2["notes"] == "first paragraph\n\nsecond paragraph, corrected\n\na third paragraph"
    assert v2["skills"][:2] == v1["skills"] and v2["skills"][2] == up and v2["source"]["kind"] == "result" and v2["parent_version"] == 1
    assert post_record(run_dir)["revision"] == {"notes": v2["notes"], "skills": v2["skills"]}
    shown = next(x for x in term.shown if x.startswith("[LIBRARY] stored as v002"))
    assert "  notes, paragraph 2: second paragraph, corrected\n  notes, added at the end: a third paragraph\n  skill up(mm): " in shown
    assert "skill steps(" not in shown and "(2 note changes, 1 skills sent). The library now: 3 paragraphs of notes, 3 skills, " in shown  # the unchanged skills are not printed
    assert shown.endswith(f"{len(F.library_text(v2))} characters.") and ("Keep the notes free of repetition and contradiction: when what you learned corrects, sharpens or "
                                                                          "replaces something a paragraph already says, send that paragraph rewritten") in astra.turns[2]["text"]


def test_a_revision_with_a_problem_is_told_and_sent_again_and_three_bad_ones_store_nothing(tmp_path):
    store(tmp_path, kind="explore")
    bad_skill = skill_def("broken", "def broken(pose, mm):\n    return 1 / 0", ["mm"])
    replies = [smv(None, "DONE"), result_reply(revise=True), changes(notes=[(4, "x")]), changes(skills=[bad_skill]), changes(notes=[(1, "third time right")])]
    code, sink, astra, term, run_dir = run(tmp_path / "ok", ["cpu_fan", "g", "", "", "0"], replies, "--level", "3", "--knowledge-dir", str(tmp_path / "knowledge"))
    post, lib = post_record(run_dir), K.current_library(tmp_path / "knowledge")
    assert code == 0 and [x.get("attempt") for x in post["turns"]] == [None, 1, 2, 3] and lib["version"] == 2 and lib["library"]["notes"] == "third time right"
    assert astra.turns[3]["text"] == ("The revision was rejected: notes: there is no paragraph 4 (the notes have 1 paragraphs). Send all your changes again, corrected, "
                                      "against the library as it was given and numbered above (attempt 2 of 3).")
    assert astra.turns[4]["text"].startswith("The revision was rejected: ") and "broken" in astra.turns[4]["text"] and astra.turns[4]["text"].endswith("(attempt 3 of 3).")
    assert all(t["schema"] is F.LIBRARY_CHANGES_SCHEMA for t in astra.turns[2:])
    replies = [smv(None, "DONE"), result_reply(revise=True), lib_reply("a whole library"), changes(notes=[(9, "x")]), changes(remove=["nope"])]
    code, sink, astra, term, run_dir = run(tmp_path / "bad", ["cpu_fan", "g", "", "", "0"], replies, "--level", "3", "--knowledge-dir", str(tmp_path / "knowledge"))
    post = post_record(run_dir)
    assert code == 0 and post["stored"]["library"] == "not stored: no valid revision" and "revision" not in post and K.current_library(tmp_path / "knowledge")["version"] == 2
    assert "fields" in post["turns"][1]["problems"][0]  # the whole library does not fit the changes schema


def test_level_2_still_sends_the_whole_library(tmp_path):
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), reflect(revise=True), lib_reply("revised")], "--level", "2")
    assert code == 0 and astra.turns[2]["text"] == F.LIBRARY_REVISE and astra.turns[2]["schema"] is F.LIBRARY_SCHEMA
    assert "you will then be asked for the whole revised library." in F.REFLECT_TEXT and "you will then be asked for your changes to it." in F.RESULT_TEXT
    assert K.current_library(tmp_path / "knowledge")["library"]["notes"] == "revised" and not hasattr(F, "LIBRARY_REVISE_RESULT")


# ---------------------------------------------------------------------------
# menu b, the core instance at the beginning of a board: it reads the board (counts, the list in the given
# order, the turn the tool needs), the controller turns the tool at HOME, the core confirms; the measured turn is the board's direction and
# the trials of the launch carry the two memory items
# ---------------------------------------------------------------------------

def board_reply(turn=0.0, quarter=-90, kinds=F.CORE_ORDER):
    return {"counts": {k: list(kinds).count(k) for k in F.CORE_ORDER},
            "items": [{"kind": k, "which": f"the {k} of the test board", "covered_now": k == "cpu", "quarter_turn": False} for k in kinds],
            "direction": {"graphics_card_long_edge_seen": "level in WRIST", "ram_long_edge_seen": "upright in WRIST", "jaw_axis_seen": "level in WRIST", "turn_deg": turn},
            "graphic_card_quarter_deg": quarter, "reason": "test"}


def align(aligned=True, turn=0.0):
    return {"aligned": aligned, "turn_deg": turn, "reason": "test"}


def board_record(run_dir, bid="b001"):
    return json.loads((run_dir / "astra" / "board" / bid / F.BOARD_RECORD_NAME).read_text())


def core_starts(run_dir):
    return [json.loads(f.read_text()) for f in sorted((run_dir / "experiment_a" / "starts").glob("start_*_core.json"))]


def test_the_core_reads_the_board_the_tool_is_turned_and_a_trial_carries_the_memory(tmp_path):
    replies = [board_reply(turn=30.0), align(True), end()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "g", "", "", "0"], replies)  # b: read, approve the turn; g; a level-1 trial
    assert code == 0 and not astra.replies and len(astra.turns) == 3
    # the core's own conversation: its instructions, the board turn with the three views, the check after the turn
    assert astra.instructions[0] == F.CORE_INSTRUCTIONS and astra.instructions[1] == F.INSTRUCTIONS and astra.turns[0]["thread"] != astra.turns[2]["thread"]
    assert astra.turns[0]["text"].startswith("BOARD TURN. The arm is at HOME. Measured TCP pose [") and "is +0.0 degrees from its turn at HOME" in astra.turns[0]["text"]
    assert astra.turns[0]["schema"] == F.BOARD_SCHEMA and [Path(i).name for i in astra.turns[0]["images"]] == ["board_side.png", "board_wrist_marked.png", "board_wrist_crop.png"]
    assert astra.turns[1]["text"].startswith("ALIGN CHECK 1 of 2. The tool was turned as you asked (+30.0 degrees; measured +30.0). Measured TCP pose [")
    assert astra.turns[1]["text"].endswith("]; the tool's turn about the vertical is now +30.0 degrees from its turn at HOME. The images are, in this order: SIDE, WRIST, "
                                           "WRIST CROP.")
    assert astra.turns[1]["schema"] == F.ALIGN_SCHEMA and [Path(i).name for i in astra.turns[1]["images"]] == ["check1_side.png", "check1_wrist_marked.png", "check1_wrist_crop.png"]
    # the turn: about the vertical in place, counter-clockwise seen from above positive; the turned pose is the session start
    b, (start,) = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    turned = start["measured"]["tcp_pose"]
    assert np.allclose(turned[:3], home[:3], atol=1e-6) and abs(F.yaw_turn_deg(turned, home) - 30.0) < 0.01
    R0, R1 = pose6_to_matrix(home)[:3, :3], pose6_to_matrix(turned)[:3, :3]
    c, s_ = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    assert np.allclose(R1, np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R0, atol=1e-6)  # Rot_z(+30) * R: counter-clockwise from above
    assert start["start_id"] == "start_001_core" and start["source"].startswith("core b001: the tool at +30.0 deg from HOME")
    assert b["outcome"] == "aligned" and abs(b["board"]["direction_deg"] - 30.0) < 0.01 and b["board"]["quarter_deg"] == -90.0 and b["totals"]["model_calls"] == 2
    assert [it["kind"] for it in b["board"]["items"]] == list(F.CORE_ORDER) and b["instructions"] == F.CORE_INSTRUCTIONS and len(b["moves"]) == 1
    assert sum(a.startswith("[BOARD] The core asks to turn the tool by +30.0 deg about the vertical at HOME, to +30.0 deg from HOME.\n  Enter  turn\n") for a in term.asked) == 1
    assert any("| board b001 direction +30.0 deg, 5 items] Inspect pose, gripper and scene." in a for a in term.asked)
    j = journal(run_dir)
    assert [(e["board"], e["outcome"]) for e in j if e["event"] == "frontier_board_end"] == [("b001", "aligned")]
    # the trial after it: the two memory items and the item, after the goal lines; nothing else changes
    rec, _ = record(run_dir)
    pre = rec["preamble"]
    assert pre[0].startswith("GOAL (cpu_fan)") and pre[1].startswith("CLEARANCE HEIGHT") and len(pre) == 5
    assert pre[2] == ("BOARD MEMORY 1, fixed at the beginning by the core instance that keeps this board. The board's direction: a tool turn of +30.0 degrees "
                      "about the vertical from HOME puts the jaw axis parallel to the long edge of the graphics card; a graphics card is approached at -60.0 "
                      "degrees, a quarter turn from it. The board's list, in the order of work: 1. cpu_fan: the cpu_fan of the test board; 2. ram: the ram of the "
                      "test board; 3. connector: the connector of the test board; 4. graphic_card: the graphic_card of the test board; 5. cpu: the cpu of the "
                      "test board (covered by another part when the board was read).")
    assert pre[3] == "BOARD MEMORY 2, what has been done so far: nothing yet." and pre[4] == "YOUR ITEM is number 1 of the list, the cpu_fan: the cpu_fan of the test board"
    assert all(line in astra.turns[2]["text"] for line in pre[2:]) and rec["information"]["board"]["id"] == "b001" and rec["information"]["board"]["item"] == 1


def test_without_a_board_a_trial_has_no_memory_lines(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [end()])
    rec, _ = record(run_dir)
    assert code == 0 and "board" not in rec["information"] and not any(line.startswith(("BOARD MEMORY", "YOUR ITEM")) for line in rec["preamble"])
    assert not (run_dir / "astra" / "board").exists() and not any("| board " in a for a in term.asked)


def test_a_turn_beyond_the_limit_is_refused_and_told_and_the_next_turn_is_checked(tmp_path):
    replies = [board_reply(turn=150.0), align(False, 40.0), align(True)]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "0"], replies)
    b = board_record(run_dir)
    assert code == 0 and not astra.replies and b["outcome"] == "aligned" and abs(b["board"]["direction_deg"] - 40.0) < 0.01 and len(b["moves"]) == 1
    assert astra.turns[1]["images"] == [] and astra.turns[1]["text"] == (
        "ALIGN CHECK 1 of 2. Your turn of +150.0 degrees was refused and nothing moved: it would put the tool at +150.0 degrees from its turn at HOME, and "
        "the limit is 100 degrees. The tool's turn is still +0.0 degrees. Reply with aligned false and another turn_deg.")
    assert astra.turns[2]["text"].startswith("ALIGN CHECK 2 of 2. The tool was turned as you asked (+40.0 degrees; measured +40.0). ") and len(astra.turns[2]["images"]) == 3
    assert sum(a.startswith("[BOARD] The core asks to turn the tool by") for a in term.asked) == 1  # the refused turn was never offered to the operator


def test_a_turn_of_more_than_a_quarter_is_made_in_two_moves(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "0"], [board_reply(turn=-92.0), align(True)])
    b = board_record(run_dir)
    assert code == 0 and b["outcome"] == "aligned" and abs(b["board"]["direction_deg"] + 92.0) < 0.01 and len(b["moves"]) == 2
    assert all(abs(math.degrees(m["measured_displacement"]["rotation_rotvec_rad"][2]) + 46.0) < 0.01 for m in b["moves"])
    assert "(-92.0 degrees; measured -92.0). Measured TCP pose [" in astra.turns[1]["text"] and "the tool's turn about the vertical is now -92.0 degrees" in astra.turns[1]["text"]


def test_no_direction_is_stored_when_the_core_does_not_confirm_and_the_start_is_where_the_arm_is(tmp_path):
    replies = [board_reply(turn=20.0), align(False, 10.0), align(False, 5.0)]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "", "0"], replies)
    b, (start,) = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and not astra.replies and b["outcome"] == "not_aligned" and "board" not in b and len(b["moves"]) == 2
    assert abs(F.yaw_turn_deg(start["measured"]["tcp_pose"], home) - 30.0) < 0.01  # 20 + 10; the last 5 was never made
    assert "[BOARD] the core did not confirm the direction within 2 checks: nothing stored." in term.shown and not any("| board b001" in a for a in term.asked)


def test_aligned_as_it_is_needs_no_turn_and_b_then_turns_to_the_stored_turn_of_the_component(tmp_path):
    answers = ["graphic_card", "b", "", "b", "", "b", "", "b", "0", "0"]  # read; turn for the graphics card; already there; cancel
    code, sink, astra, term, run_dir = run(tmp_path, answers, [board_reply(turn=0.2, quarter=-90)])
    b, (start,) = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and len(astra.turns) == 1 and b["outcome"] == "aligned" and b["moves"] == [] and abs(b["board"]["direction_deg"]) < 0.01
    assert abs(F.yaw_turn_deg(start["measured"]["tcp_pose"], home) + 90.0) < 0.01 and start["source"] == "core: the tool at -90.0 deg from HOME for graphic_card"
    prompt = next(a for a in term.asked if a.startswith("[BOARD] b001 is read"))
    assert prompt == ("[BOARD] b001 is read: direction +0.0 deg from HOME, 5 items. The tool is at +0.0 deg; for graphic_card it belongs at -90.0 deg.\n"
                      "  Enter  turn the tool to -90.0 deg (no Astra call)\n  r      read the board again (a new core conversation)\n  0      cancel (nothing moves)\nchoice: ")
    assert "[BOARD] the tool is already at -90.0 deg: nothing moved." in term.shown and "[BOARD] cancelled, nothing moved." in term.shown
    assert [e["arrived"] for e in journal(run_dir) if e["event"] == "frontier_board_turn"] == [True]


def test_cancel_and_a_refused_gate_move_nothing_and_store_nothing(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path / "gate", ["cpu_fan", "b", "0", "0"], [])
    assert code == 0 and not astra.turns and not (run_dir / "astra" / "board").exists() and "[BOARD] cancelled, nothing moved." in term.shown
    code, sink, astra, term, run_dir = run(tmp_path / "turn", ["cpu_fan", "b", "", "0", "0"], [board_reply(turn=30.0)])
    b = board_record(run_dir)
    assert code == 0 and len(astra.turns) == 1 and b["outcome"] == "operator_cancelled" and b["moves"] == [] and not core_starts(run_dir)
    assert moves_in_trial(sink["robot"]) == []  # no moveL after the initial HOME lift
    code, sink, astra, term, run_dir = run(tmp_path / "bad", ["cpu_fan", "b", "", "0"], [{"counts": {}}])
    assert code == 0 and board_record(run_dir)["outcome"] == "bad_reply" and any(s_.startswith("[BOARD] the reply was not usable") for s_ in term.shown)
    assert moves_in_trial(sink["robot"]) == [] and "board" not in board_record(run_dir) and not any("| board b001" in a for a in term.asked)


def test_away_from_home_the_board_is_not_read_and_a_kind_missing_from_the_list_refuses_the_trial(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path / "away", ["cpu_fan", "g", "b", "0"], [])  # after g the arm is at the joystick start, not at HOME
    assert code == 0 and not astra.turns and any(s_.startswith("[BOARD] refused, nothing moved: the board is read and the tool is turned at the HOME position") for s_ in term.shown)
    code, sink, astra, term, run_dir = run(tmp_path / "kind", ["cpu_fan", "b", "", "g", "", "0"], [board_reply(turn=0.0, kinds=("graphic_card",))])
    assert code == 0 and len(astra.turns) == 1 and "[TRIAL] refused, nothing moved: the list of board b001 has no cpu_fan (b, then r = read the board again)." in term.shown
    assert not (run_dir / "astra" / "adhoc").exists()


# stops, stale answers and refused turns while the core reads the board

def test_after_a_refused_turn_only_a_new_turn_counts_and_a_direction_needs_the_cores_own_aligned(tmp_path):
    for name, second in (("zero", align(False, 0.0)), ("true", align(True, 0.0))):  # the reply to the refusal says no turn, or even aligned
        code, sink, astra, term, run_dir = run(tmp_path / name, ["cpu_fan", "b", "", "0"], [board_reply(turn=150.0), second])
        b = board_record(run_dir)
        assert code == 0 and not astra.replies and b["outcome"] == "not_aligned" and "board" not in b and b["moves"] == [] and moves_in_trial(sink["robot"]) == []
        assert not any("| board b001" in a for a in term.asked) and not core_starts(run_dir)
    # an ordinary check that says "not aligned" with a turn too small to make stores nothing either
    code, sink, astra, term, run_dir = run(tmp_path / "small", ["cpu_fan", "b", "", "", "0"], [board_reply(turn=20.0), align(False, 0.4)])
    b = board_record(run_dir)
    assert code == 0 and b["outcome"] == "not_aligned" and "board" not in b and len(b["moves"]) == 1 and len(core_starts(run_dir)) == 1


def test_a_turn_refused_at_the_last_check_is_not_asked_about_again_and_nothing_is_stored(tmp_path):
    replies = [board_reply(turn=60.0), align(False, 50.0)]  # +60 is made; +50 more would be at +110
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "0"], replies)
    b, (start,) = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and not astra.replies and len(astra.turns) == 2 and b["outcome"] == "not_aligned" and "board" not in b and len(b["moves"]) == 1
    assert abs(F.yaw_turn_deg(start["measured"]["tcp_pose"], home) - 60.0) < 0.01  # the start is where the arm is
    assert any(s_.startswith("[BOARD] the turn of +50.0 deg was refused, nothing moved: ") and "asked again" not in s_ for s_ in term.shown)
    assert not any("Your turn of" in t["text"] for t in astra.turns)  # no request for a turn that could never be made


def test_a_turn_is_made_whole_or_not_at_all(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "0"], [board_reply(turn=-100.0), align(False, 30.0), align(True)])
    b = board_record(run_dir)
    turns = [math.degrees(m["measured_displacement"]["rotation_rotvec_rad"][2]) for m in b["moves"]]
    assert code == 0 and b["outcome"] in ("aligned", "not_aligned")
    if "Your turn of -100.0 degrees was refused and nothing moved" in astra.turns[1]["text"]:  # the limit itself, refused before anything moved
        assert astra.turns[1]["images"] == [] and turns == pytest.approx([30.0], abs=0.01) and abs(b["board"]["direction_deg"] - 30.0) < 0.01
    else:  # or made in full: never the first half alone
        assert turns[:2] == pytest.approx([-50.0, -50.0], abs=0.01)
    assert not any("refused" in m for m in b["moves"])  # no move of a turn is refused after another of it has run


def test_the_measured_turn_keeps_its_sign_beyond_half_a_turn_and_r_reads_the_board_again(tmp_path):
    replies = [board_reply(turn=95.0), align(True), board_reply(turn=-190.0), align(True)]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "b", "r", "", "", "0"], replies)
    b1, b2 = board_record(run_dir), board_record(run_dir, "b002")
    assert code == 0 and not astra.replies and (b1["outcome"], b2["outcome"]) == ("aligned", "aligned") and len(b2["moves"]) == 3
    assert abs(b1["board"]["direction_deg"] - 95.0) < 0.01 and abs(b2["board"]["direction_deg"] + 95.0) < 0.01 and b2["start_turn_deg"] == pytest.approx(95.0, abs=0.01)
    assert "The tool was turned as you asked (-190.0 degrees; measured -190.0). " in astra.turns[3]["text"] and astra.instructions == [F.CORE_INSTRUCTIONS] * 2
    assert any("| board b002 direction -95.0 deg" in a for a in term.asked) and [c["start_id"] for c in core_starts(run_dir)] == ["start_001_core", "start_002_core"]


def test_only_the_exactly_empty_answer_turns_the_tool_at_the_stored_turn_prompt(tmp_path):
    answers = ["graphic_card", "b", "", "b", " ", "0", "0"]  # read (aligned as it is); then a space and Enter at the prompt, then cancel
    code, sink, astra, term, run_dir = run(tmp_path, answers, [board_reply(turn=0.0, quarter=-90)])
    assert code == 0 and "invalid choice: press Enter, r or 0" in term.shown and "[BOARD] cancelled, nothing moved." in term.shown
    assert moves_in_trial(sink["robot"]) == [] and not core_starts(run_dir)


def test_with_a_board_a_trial_starts_at_the_stored_turn_or_is_refused(tmp_path):
    # the taught start is 30 degrees from HOME (G's yaw): the board's direction is +60, so the trial is refused; with +30 it runs
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "b", "", "", "g", "", "0"], [board_reply(turn=60.0), align(True)])
    assert code == 0 and len(astra.turns) == 2 and not (run_dir / "astra" / "adhoc").exists()
    assert ("[TRIAL] refused, nothing moved: board b001 has a cpu_fan start at +60.0 deg from HOME; this start is at +30.0 deg (go to HOME, then b = turn the tool)."
            in term.shown)
    assert "An item starts with the tool at its stored turn" in F.CORE_INSTRUCTIONS and "the controller refuses a start with another turn" in F.CORE_INSTRUCTIONS
    assert "puts the tool at HOME" not in F.CORE_INSTRUCTIONS and F.CORE_START_TURN_TOL_DEG == 5.0
    # the card's quarter turn is told by what the camera looks at and by the bracket's end in the aligned view (the core gave +90 once in 16
    # readings; "puts the wrist camera on that side" also read as the camera standing beyond the bracket)
    assert "puts the wrist camera on that side" not in F.CORE_INSTRUCTIONS and "facing the connector openings" not in F.CORE_INSTRUCTIONS
    assert ("a bracket end toward the right of WRIST needs -90 (clockwise seen from above), toward the left +90" in F.CORE_INSTRUCTIONS
            and "the whole board and the card may lie behind the camera, out of WRIST" in F.CORE_INSTRUCTIONS)
    # the core is told what a connector is, between the order and the board turn (without it a small plug beside the CPU
    # socket was listed once in five readings of the same views); what the kind is, never where it is on a board
    assert f"graphic_card, cpu.\n\n{F.CORE_CONNECTOR}\n\nBOARD TURN (your first reply)" in F.CORE_INSTRUCTIONS
    assert F.CORE_CONNECTOR.startswith("What a connector is on these boards: a cable plug seated in a socket of the board")
    assert F.CORE_CONNECTOR.endswith("A socket or header with nothing plugged into it is not a connector.") and "CPU" not in F.CORE_CONNECTOR


def test_a_quarter_turn_beyond_the_limit_is_not_told_to_the_trials_and_b_refuses_it(tmp_path):
    answers = ["graphic_card", "b", "", "", "b", "", "0"]  # read and turn +30; then b, Enter: the graphics card's turn would be +120
    code, sink, astra, term, run_dir = run(tmp_path, answers, [board_reply(turn=30.0, quarter=90), align(True)])
    b = board_record(run_dir)
    assert code == 0 and b["outcome"] == "aligned" and b["board"]["quarter_reachable"] is False and len(b["moves"]) == 1 and len(core_starts(run_dir)) == 1
    assert any("The graphics card's quarter turn would be at +120.0 deg, beyond the limit from HOME" in s_ for s_ in term.shown)
    assert any(s_.startswith("[BOARD] refused, nothing moved: the turn to +120.0 deg: ") for s_ in term.shown)
    lines = F.board_memory(b["board"], 1)
    assert "quarter turn" not in lines[0] and "long edge of the graphics card. The board's list, in the order of work: 1. cpu_fan" in lines[0]
    assert F.board_turn_deg(b["board"], "graphic_card") == pytest.approx(120.0, abs=0.01) and F.board_turn_deg(b["board"], "ram") == pytest.approx(30.0, abs=0.01)


# --core: the board is read and the tool turned by the program, at the beginning and after every change of component


def test_core_reads_the_board_and_turns_without_the_operator_and_turns_again_for_every_component(tmp_path):
    # launch: cpu_fan. No b, no approval: the board is read and the tool turned +30. Then 3 -> graphic_card: the quarter turn; 3 -> ram: back.
    answers = ["cpu_fan", "3", "graphic_card", "3", "ram", "0"]
    code, sink, astra, term, run_dir = run(tmp_path, answers, [board_reply(turn=30.0), align(True)], "--core")
    b, starts = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and not astra.replies and len(astra.turns) == 2  # one reading and one check: the turns for the components make no model call
    assert b["outcome"] == "aligned" and abs(b["board"]["direction_deg"] - 30.0) < 0.01 and b["turns_approved_by"] == "nobody (--core)" and len(b["moves"]) == 1
    assert not any(a.startswith("[BOARD]") for a in term.asked)  # nothing was asked: no "read the board", no "turn", no stored-turn prompt
    assert [round(F.yaw_turn_deg(s_["measured"]["tcp_pose"], home), 1) for s_ in starts] == [30.0, -60.0, 30.0]  # the board; the card's quarter turn; back for ram
    assert all(np.allclose(s_["measured"]["tcp_pose"][:3], home[:3], atol=1e-6) for s_ in starts)  # every turn in place at HOME
    said = [x for x in term.shown if x.startswith("[BOARD] --core:")]
    assert said[0] == "[BOARD] --core: the core asks to turn the tool by +30.0 deg about the vertical at HOME, to +30.0 deg from HOME; it turns now (no approval; s stops the turn)."
    assert said[1] == "[BOARD] --core: b001 stores -60.0 deg from HOME for graphic_card; the tool is at +30.0 deg and turns now (no approval; s stops the turn)."
    assert said[2] == "[BOARD] --core: b001 stores +30.0 deg from HOME for ram; the tool is at -60.0 deg and turns now (no approval; s stops the turn)." and len(said) == 3
    j = journal(run_dir)
    assert [e["auto"] for e in j if e["event"] == "frontier_board_begin"] == [True] and next(e for e in j if e["event"] == "frontier_session")["auto_core"] is True
    assert [(e["component"], e["auto"], e["arrived"]) for e in j if e["event"] == "frontier_board_turn"] == [("graphic_card", True, True), ("ram", True, True)]
    assert not any("the tool is already at" in x for x in term.shown)  # nothing is said when a component needs no turn


def test_core_follows_the_boards_list_item_by_item_and_tells_the_next_item_what_was_removed(tmp_path, monkeypatch):
    # the list the core read is the order of work. Two RAM sticks and a connector, no fan:
    # the kind named at the launch (cpu_fan) gives way to item 1. n goes on: Enter = the item is off the board, k = it stays.
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    reply = board_reply(turn=30.0, kinds=("ram", "ram", "connector"))
    reply["items"][0]["which"], reply["items"][1]["which"] = "the stick nearer the socket", "the stick nearer the edge"
    answers = ["cpu_fan", "g", "", "", "n", "", "", "g", "", "", "n", "k", "n", "3", "ram", "0"]  # after the first n a trial is asked for before g: refused, no G
    code, sink, astra, term, run_dir = run(tmp_path, answers, [reply, align(True), end(), end()], "--core", poses=(G, "home_and_save", G, "home_and_save"), displace=True)
    assert code == 0 and not astra.replies, term.shown[-6:]
    said = [x for x in term.shown if x.startswith("[BOARD] ITEM") or x.startswith("[BOARD] n:")]
    assert said == ["[BOARD] ITEM 1 of 3, the ram: the stick nearer the socket", "[BOARD] ITEM 2 of 3, the ram: the stick nearer the edge",
                    "[BOARD] ITEM 3 of 3, the connector: the connector of the test board", "[BOARD] n: item 3 is the last of the list of b001."]
    first, second = record(run_dir, 0, "ram")[0], record(run_dir, 1, "ram")[0]
    assert first["information"]["board"] == {"id": "b001", "direction_deg": first["information"]["board"]["direction_deg"], "item": 1, "removed": []}
    assert second["information"]["board"]["item"] == 2 and second["information"]["board"]["removed"] == [1]
    assert F.MEMORY_DONE_NONE in first["preamble"] and "YOUR ITEM is number 1 of the list, the ram: the stick nearer the socket" in first["preamble"]
    assert "BOARD MEMORY 2, what has been done so far: these items of the list have been removed from the board: 1 (ram)." in second["preamble"]
    assert "YOUR ITEM is number 2 of the list, the ram: the stick nearer the edge" in second["preamble"] and F.MEMORY_DONE_NONE not in second["preamble"]
    assert [x for x in term.shown if x.startswith("[BOARD] item 2 is another")] == ["[BOARD] item 2 is another ram: the G taught on item 1 is dropped. Teach G on item 2 (g) before its trials."]
    assert sum(x.startswith("[TRIAL] refused, nothing moved: no G for ram yet") for x in term.shown) == 1 and second["G_evaluator_only"]["id"] == "g002_ram"
    j = journal(run_dir)
    assert [(e["item"], e["kind"], e["removed"]) for e in j if e["event"] == "frontier_board_item"] == [(1, "ram", []), (2, "ram", [1]), (3, "connector", [1])]  # k: item 2 stays
    asked = [a for a in term.asked if a.startswith("[BOARD] n:")]
    assert len(asked) == 2 and asked[0].startswith("[BOARD] n: the next is item 2, the ram. Is item 1, the ram, off the board now?")
    menus = [a for a in term.asked if a.startswith("\n[")]
    assert ", item 3]" in menus[-2] and menus[-1].startswith("\n[ram |") and ", item 2]" in menus[-1]  # 3 -> ram by hand: its first item still on the board
    assert all("next item of the board's list" in m for m in menus[1:])  # offered once a list is followed


class HomingSimRobot(A.SimRobot):
    """As on the real arm, a joint move to HOME's joints brings the TCP back to HOME's pose (A's sim arm leaves the TCP where it was)."""

    def move_joints(self, joints, speed=0.5, accel=0.3):
        super().move_joints(joints, speed, accel)
        j = np.asarray(joints, dtype=float)[:6]
        if not hasattr(self, "home_pair"):  # the launch's own move to HOME
            self.home_pair = (j.copy(), self.tcp.copy())
        elif np.allclose(j, self.home_pair[0]):
            self.tcp = self.home_pair[1].copy()


# A connector may lie a quarter turn from the others. The core marks such a connector and it starts at the graphics card's quarter turn.


def test_a_connector_the_core_marked_has_the_cards_turn_and_the_core_is_told_the_rule():
    board = {"direction_deg": 30.0, "quarter_deg": -90.0, "quarter_reachable": True,
             "items": [{"kind": "ram", "which": "a", "covered_now": False, "quarter_turn": True},  # the mark is read for connectors only
                       {"kind": "connector", "which": "b", "covered_now": False, "quarter_turn": False},
                       {"kind": "connector", "which": "c", "covered_now": False, "quarter_turn": True},
                       {"kind": "connector", "which": "d", "covered_now": False}]}  # a reading stored before the mark existed
    assert [F.board_turn_deg(board, it["kind"], i) for i, it in enumerate(board["items"], 1)] == [30.0, 30.0, -60.0, 30.0]
    assert F.board_turn_deg(board, "connector") == 30.0 and F.board_turn_deg(board, "graphic_card") == -60.0 and F.board_turn_deg(board, "graphic_card", 2) == -60.0
    line = F.board_memory(board, 3)[0]
    assert "order of work: 1. ram: a; 2. connector: b; 3. connector: c (approached at the quarter turn, like a graphics card); 4. connector: d." in line
    assert "quarter turn" not in F.board_memory({**board, "quarter_reachable": False}, 3)[0]  # beyond the limit from HOME: not told, as for the card
    item = F.BOARD_SCHEMA["properties"]["items"]["items"]
    assert item["required"] == ["kind", "which", "covered_now", "quarter_turn"] and item["properties"]["quarter_turn"] == {"type": "boolean"}
    assert "to choose the other quarter turn.\n5. A connector's plug is gripped across its narrow width: the jaw axis lies across the long side" in F.CORE_INSTRUCTIONS
    assert ("a plug whose long side lies along that jaw axis (parallel to the long edge of the graphics card) is approached at the same quarter turn as "
            "the graphics card. For every item give quarter_turn: true for a connector that is approached at the quarter turn, false for a connector "
            "approached at the aligned direction (a plug body that is about square included) and for every item of another kind.\n\nALIGN CHECK.") in F.CORE_INSTRUCTIONS
    assert "(the board's direction; for a graphics card, and for a connector with quarter_turn true, the quarter turn from it)" in F.CORE_INSTRUCTIONS
    assert "MEMORY_QUARTER_ITEM" in F.SENT_TEXTS


def test_core_starts_a_connector_it_marked_at_the_cards_quarter_turn_and_its_trial_runs_from_there(tmp_path, monkeypatch):
    # ram, a plug at the aligned direction, a marked plug, the card. The direction is +30 and the quarter turn -90: the marked plug starts at -60.
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    reply = board_reply(turn=30.0, kinds=("ram", "connector", "connector", "graphic_card"))
    reply["items"][2]["quarter_turn"] = True
    taught = down_pose([-0.10, -0.45, 0.15], -60.0)  # G is taught with the tool at the item's turn
    answers = ["cpu_fan", "n", "", "n", "", "g", "", "", "n", "", "0"]  # to item 2 (nothing turns), to item 3 (the turn), g with L34, a trial, to the card
    code, sink, astra, term, run_dir = run(tmp_path, answers, [reply, align(True), end()], "--core", poses=(taught, "home_and_save"), displace=True)
    assert code == 0 and not astra.replies, term.shown[-8:]
    assert any("    2. connector: the connector of the test board\n    3. connector (QUARTER TURN): the connector of the test board\n" in x for x in term.shown)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    # the board; item 3; after the L34 of g; the card (the sim arm goes to HOME again before it): the same turn as the marked plug's
    assert [round(F.yaw_turn_deg(s_["measured"]["tcp_pose"], home), 1) for s_ in core_starts(run_dir)] == [30.0, -60.0, -60.0, -60.0]
    said = [x for x in term.shown if x.startswith("[BOARD] --core: b001 stores")]
    assert said == ["[BOARD] --core: b001 stores -60.0 deg from HOME for connector; the tool is at +30.0 deg and turns now (no approval; s stops the turn).",
                    "[BOARD] --core: b001 stores -60.0 deg from HOME for connector; the tool is at +0.0 deg and turns now (no approval; s stops the turn).",
                    "[BOARD] --core: b001 stores -60.0 deg from HOME for graphic_card; the tool is at +0.0 deg and turns now (no approval; s stops the turn)."]
    j = journal(run_dir)
    turns = [(e["component"], e["arrived"]) for e in j if e["event"] == "frontier_board_turn"]
    assert turns == [("connector", True), ("connector", True), ("graphic_card", True)]  # none for item 2: a plug at the aligned direction stays at +30
    assert [(e["item"], e["kind"]) for e in j if e["event"] == "frontier_board_item"] == [(1, "ram"), (2, "connector"), (3, "connector"), (4, "graphic_card")]
    assert not any(x.startswith("[TRIAL] refused") for x in term.shown)
    rec = record(run_dir, 0, "connector")[0]
    assert rec["outcome"] == "done" and rec["information"]["board"]["item"] == 3 and rec["G_evaluator_only"]["id"] == "g001_connector"
    assert abs(F.yaw_turn_deg(rec["start"]["measured"]["tcp_pose"], home) + 60.0) < 0.01
    assert any("2. connector: the connector of the test board; 3. connector: the connector of the test board (approached at the quarter turn, like a graphics "
               "card); 4. graphic_card:" in line for line in rec["preamble"])
    assert "YOUR ITEM is number 3 of the list, the connector: the connector of the test board" in rec["preamble"]


def test_core_goes_to_home_first_when_the_start_is_elsewhere_and_a_trial_runs_from_the_turned_start(tmp_path, monkeypatch):
    # the board's direction is +30, as the taught G's yaw. g teaches G and a joystick start away from HOME. 3, Enter (the kind kept): nothing moves.
    # 3 -> ram: HOME, then the turn. 3 -> cpu_fan: the tool is there already. Then a cpu_fan trial from the turned start.
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    answers = ["cpu_fan", "g", "3", "", "3", "ram", "3", "cpu_fan", "", "", "0"]
    code, sink, astra, term, run_dir = run(tmp_path, answers, [board_reply(turn=30.0), align(True), end()], "--core", displace=True)  # the joints leave HOME too
    assert code == 0 and not astra.replies and len(astra.turns) == 3, term.shown[-8:]
    starts, shown, j = core_starts(run_dir), term.shown, journal(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert len(starts) == 2 and all(abs(F.yaw_turn_deg(s_["measured"]["tcp_pose"], home) - 30.0) < 0.01 and np.allclose(s_["measured"]["tcp_pose"][:3], home[:3], atol=1e-6) for s_ in starts)
    kept = next(i for i, e in enumerate(j) if e["event"] == "menu_choice" and e["choice"] == "3")
    second = next(i for i, e in enumerate(j) if e["event"] == "menu_choice" and e["choice"] == "3" and i > kept)
    assert not any(e["event"] in ("session_start_set", "frontier_board_turn", "frontier_return_lift") for e in j[kept:second])  # the kind was kept: nothing moved
    going = next(i for i, x in enumerate(shown) if x.startswith("[BOARD] --core: the arm goes to HOME by itself now, then the tool turns for ram"))
    back = next(i for i, x in enumerate(shown) if x.startswith("[RETURN] to start_000_home") and i > going)
    turn = next(i for i, x in enumerate(shown) if x.startswith("[BOARD] --core: b001 stores +30.0 deg from HOME for ram; the tool is at +0.0 deg and turns now"))
    assert going < back < turn and sum(x.startswith("[BOARD] --core: the arm goes to HOME") for x in shown) == 1  # HOME by itself, then the turn; cpu_fan needed neither
    assert [e["source"] for e in j if e["event"] == "session_start_set" and str(e.get("source", "")).startswith("--core")] == ["--core: HOME before the turn"]
    rec, _ = record(run_dir)
    assert rec["outcome"] == "done" and rec["start"]["start_id"] == starts[-1]["start_id"] and rec["information"]["board"]["id"] == "b001"


def test_core_stores_nothing_when_the_board_cannot_be_read_and_reads_again_at_the_next_component(tmp_path):
    answers = ["cpu_fan", "3", "ram", "0"]  # the first reading is not confirmed within the checks; after 3 the board is read again
    replies = [board_reply(turn=20.0), align(False, 10.0), align(False, 5.0), board_reply(turn=0.0)]
    code, sink, astra, term, run_dir = run(tmp_path, answers, replies, "--core")
    assert code == 0 and not astra.replies
    assert board_record(run_dir, "b001")["outcome"] == "not_aligned" and "board" not in board_record(run_dir, "b001")
    assert any("the core did not confirm the direction within 2 checks: nothing stored" in x for x in term.shown)
    second = board_record(run_dir, "b002")
    assert second["outcome"] == "aligned" and abs(second["board"]["direction_deg"] - 30.0) < 0.01  # read at HOME's position, where the first reading left the tool


def test_core_s_stops_an_automatic_turn_and_the_next_component_turns_from_where_the_tool_is(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SimRobot", TurningSimRobot)
    box = {}
    # the list begins with the fan (item 1, whatever kind the launch names); then the card's quarter turn is stopped by s; ram; the card again
    term = box["term"] = Term(["graphic_card", "3", "graphic_card", "3", "ram", "3", "graphic_card", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [board_reply(turn=0.2, quarter=-90)], "--core", on_call=key_during_moves(box, "s"), term=term)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    turns = [(e["component"], e["arrived"]) for e in journal(run_dir) if e["event"] == "frontier_board_turn"]
    assert code == 0 and turns[0] == ("graphic_card", False) and turns[-1] == ("graphic_card", True) and all(arrived for _, arrived in turns[1:])
    assert abs(F.yaw_turn_deg(core_starts(run_dir)[-1]["measured"]["tcp_pose"], home) + 90.0) < math.degrees(F.ARRIVAL_ROT_RAD) and not any(a.startswith("[BOARD]") for a in term.asked)


def test_core_ctrl_c_in_an_automatic_turn_or_home_move_sends_the_hard_stop_and_halts(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SimRobot", TurningSimRobot)
    box, seen = {}, []

    def ctrl_c(name, kw):  # Ctrl+C while the first automatic turn's moveL is being sent, before the first menu
        if name == "move_linear" and box["term"]._phase is not None:
            seen.append(1)
            raise KeyboardInterrupt
    term = box["term"] = Term(["cpu_fan", "0"])
    code, sink, astra, term, run_dir = run(tmp_path / "turn", None, [board_reply(turn=80.0)], "--core", on_call=ctrl_c, term=term)
    assert code == A.EXIT_HALT and seen and board_record(run_dir)["outcome"] == "operator_ctrl_c" and not core_starts(run_dir)
    assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]
    assert not any("Inspect pose" in a for a in term.asked)  # halted before the first menu
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    armed, seen = [], []

    def ctrl_c_home(name, kw):  # Ctrl+C in the joint move of the automatic return to HOME, after 3 selected another kind
        if armed and name == "move_joints":
            seen.append(1)
            raise KeyboardInterrupt
    term = Term(["cpu_fan", "g", "3", "ram", "0"], on_ask=lambda prompt: prompt.startswith("Component (number or name") and "Enter = keep" in prompt and armed.append(1))
    code, sink, astra, term, run_dir = run(tmp_path / "home", None, [board_reply(turn=30.0), align(True)], "--core", on_call=ctrl_c_home, term=term, displace=True)
    assert code == A.EXIT_HALT and seen and len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]


def test_core_refuses_an_unreachable_quarter_turn_whole_and_an_h_home(tmp_path):
    answers = ["cpu_fan", "3", "graphic_card", "3", "ram", "3", "graphic_card", "0"]  # direction +30, quarter +90: the card's turn would be +120
    code, sink, astra, term, run_dir = run(tmp_path / "quarter", answers, [board_reply(turn=30.0, quarter=90), align(True)], "--core")
    assert code == 0 and len(core_starts(run_dir)) == 1 and sum(x.startswith("[BOARD] refused, nothing moved: the turn to +120.0 deg") for x in term.shown) == 2
    code, sink, astra, term, run_dir = run(tmp_path / "h", ["cpu_fan", "h", "3", "graphic_card", "0"], [board_reply(turn=30.0), align(True)], "--core")
    assert code == 0 and len(core_starts(run_dir)) == 1 and sum(x.startswith("[BOARD] --core: nothing moved. The board is read and the tool is turned at the robot's HOME") for x in term.shown) == 1


def test_core_turns_the_tool_again_when_a_joystick_step_ended_with_l34_at_home(tmp_path, monkeypatch):
    # g: G is taught, then L34 instead of a start: the arm is at HOME with the tool at HOME's turn. --core turns it to +30 by itself, and the trial runs
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    code, sink, astra, term, run_dir = run(tmp_path / "core", ["cpu_fan", "g", "", "", "0"], [board_reply(turn=30.0), align(True), end()], "--core",
                                           poses=(G, "home_and_save"), displace=True)
    starts, shown = core_starts(run_dir), term.shown
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and not astra.replies and len(starts) == 2 and all(abs(F.yaw_turn_deg(s_["measured"]["tcp_pose"], home) - 30.0) < 0.01 for s_ in starts)
    l34 = next(i for i, x in enumerate(shown) if x == "[REPOSITION] the home (HOME, start_000_home) is the session start.")
    turn = next(i for i, x in enumerate(shown) if x.startswith("[BOARD] --core: b001 stores +30.0 deg from HOME for cpu_fan; the tool is at +0.0 deg and turns now"))
    assert l34 < turn and not any(x.startswith("[TRIAL] refused") for x in shown) and not any(a.startswith("[BOARD]") for a in term.asked)
    rec, _ = record(run_dir)
    assert rec["outcome"] == "done" and rec["start"]["start_id"] == starts[-1]["start_id"]
    # an R34 start away from HOME is left where the operator put it
    code, sink, astra, term, run_dir = run(tmp_path / "r34", ["cpu_fan", "g", "0"], [board_reply(turn=30.0), align(True)], "--core", displace=True)
    assert code == 0 and len(core_starts(run_dir)) == 1 and json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"].endswith("_joystick")


def test_core_is_refused_in_a_scored_launch_and_without_it_nothing_is_read(tmp_path, capsys):
    code, sink, *_ = run(tmp_path / "scored", [], [], "--core", "--scored", "--placement-id", "P07")
    assert code == A.EXIT_REFUSED and sink == {} and "REFUSED: --scored does not read the board" in capsys.readouterr().err
    code, sink, astra, term, run_dir = run(tmp_path / "plain", ["cpu_fan", "3", "ram", "0"], [])
    assert code == 0 and astra.turns == [] and not (run_dir / "astra" / "board").exists() and not any(x.startswith("[BOARD]") for x in term.shown)


def test_s_stops_the_turn_and_ctrl_c_stops_the_arm_before_the_record_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SimRobot", TurningSimRobot)
    box = {}
    term = box["term"] = Term(["cpu_fan", "b", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path / "s", None, [board_reply(turn=80.0)], on_call=key_during_moves(box, "s"), term=term)
    b, (start,) = board_record(run_dir), core_starts(run_dir)
    home = json.loads((run_dir / "experiment_a" / "starts" / "start_000_home.json").read_text())["measured"]["tcp_pose"]
    assert code == 0 and len(astra.turns) == 1 and b["outcome"] == "turn_stopped" and "board" not in b and b["moves"][0]["arrival"]["ended"] == "key"
    assert 0.0 < F.yaw_turn_deg(start["measured"]["tcp_pose"], home) < 80.0 and "[BOARD] the turn did not arrive: nothing stored." in term.shown
    seen = []

    def ctrl_c(name, kw):  # Ctrl+C while the turn's moveL is being sent
        if name == "move_linear" and box["term"]._phase is not None:
            seen.append(1)
            raise KeyboardInterrupt
    term = box["term"] = Term(["cpu_fan", "b", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path / "c", None, [board_reply(turn=80.0)], on_call=ctrl_c, term=term)
    b, events = board_record(run_dir), [e["event"] for e in journal(run_dir)]
    assert code == A.EXIT_HALT and seen and b["outcome"] == "operator_ctrl_c" and "board" not in b and not core_starts(run_dir)
    assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]  # the hard stop was sent
    stop = next(i for i, e in enumerate(events) if "stop" in e)
    assert stop < events.index("frontier_board_end")  # the stop first, then the record


def test_a_library_turn_gets_the_longer_timeout_and_every_other_turn_the_usual_one(tmp_path):
    """The whole library is typed again in one reply, about 270 s; one such turn was lost to the 300 s."""
    store(tmp_path)
    seen = []
    astra = FakeAstra([smv(None, "DONE"), reflect(revise=True), lib_reply("revised"), smv(None, "DONE"), reflect()], lambda n: seen.append(astra.timeout))
    astra.timeout = F.TURN_TIMEOUT_S  # as open_astra sets it
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "", "0"], None, "--level", "2", astra=astra)
    assert code == 0 and not astra.replies and (F.TURN_TIMEOUT_S, F.LIBRARY_TURN_TIMEOUT_S) == (300.0, 600.0)
    assert seen == [300.0, 300.0, 600.0, 300.0, 300.0] and astra.timeout == 300.0  # decision, REFLECT, LIBRARY; then the next trial's turns
    assert post_record(run_dir)["revision"]["notes"] == "revised" and K.current_library(tmp_path / "knowledge")["version"] == 2


NOT_SENT = {  # module-level constants that never reach Astra: operator texts, paths, file and schema ids, configuration, numbers
    "ACCEL_MPS2", "ALLOWED_ITEMS", "APPROVE_OPTIONS", "AUTO_COUNT_PROMPT", "AUTO_ASKED_WORDS", "AUTO_NOT_ASKED_WORDS", "AUTO_STREAK_SENTENCE", "AUTO_FAR_SENTENCE", "AUTO_FIXED_SENTENCE", "AUTO_VERDICT_LINE",
    "AUTO_FAR_MIN_XY_M", "AUTO_FAR_ABOVE_CLEARANCE_M", "AUTO_FAR_TRIES", "AUTO_FAR_REFUSED", "BOARD_ITEM", "NEXT_NO_LIST", "NEXT_LIST_DONE", "NEXT_REMOVED", "NEXT_SAME_KIND", "BOARD_RECORD_NAME", "BOARD_RECORD_SCHEMA", "CORE_AT_HOME_M", "CORE_TURN_MIN_DEG",
    "CORE_START_TURN_TOL_DEG", "AUTO_OUTCOMES", "AUTO_SHIFT_AFTER", "AUTO_SHIFT_DOWN_M", "AUTO_SHIFT_TRIES",
    "AUTO_SHIFT_XY_M", "ARRIVAL_POS_M", "ARRIVAL_ROT_RAD", "CABLE_LIMIT_Z_M", "CATALOG_EDITS", "CLEARANCE_CONFIRM",
    "CLEARANCE_DIR", "CLEARANCE_SCHEMA", "CLEARANCE_TEACH", "CODEX_HOME", "DECISIONS", "DEFAULT_BUDGET", "DEFAULT_EFFORT", "DEFAULT_EXPLORE_BUDGET",
    "DEFAULT_KNOWLEDGE_DIR", "DEFAULT_MODEL", "DISABLED_FEATURES", "END_WITH_FORCED_LIBRARY", "EXPLORE_CEILING_ABOVE_HOME_M", "ROOF_MERGE_M",
    "EXPLORE_FLOOR_BELOW_START_M", "EXPLORE_GATE",
    "EXPLORE_GATE_VOLUME", "EXPLORE_TOO_LOW", "FAST_TIER", "FRAME_WAIT_S", "GATE_KEEP_OUT", "GATE_NO_KEEP_OUT", 
    "GOLDEN_FRAMES_SCHEMA", "GUARD_TOLERANCE_M", "GUIDE_OPTIONS", "HANDOVER", "INPUT_CHECK_WAIT_S", "INPUT_UNVERIFIED", "INPUT_VERIFIED",
    "INPUT_VIOLATED", "ISOLATION_CONFIG", "JOYSTICK_KEYS", "KEEP_OUT_PROMPT", "KEEP_OUT_TEACH", "L34_CANCELLED", "L34_CONFIRM", "L34_HOME",
    "LIBRARY_ATTEMPTS", "LIBRARY_TURN_TIMEOUT_S", "LIFT_MARGIN_M", "MOVE_POLL_S", "MOVE_TIMEOUT_MARGIN_S", "MUST_BE_OFF", "NEEDS_LIBRARY", "NEXT_CORNER", "NO_POLICY",
    "OUTPUT_ROOT", "POST_RECORD_NAME", "POST_SCHEMA", "RECORD_NAME", "REUSE_LISTED", "ROI_COLOUR", "SCORED_PIN_PATH", "SENT_TEXTS", "SENT_VIEWS",
    "SKILL_STATUSES", "SPEED_MPS", "START_BEYOND_HOME", "START_OUTSIDE_VOLUME", "GOAL_OUTSIDE_VOLUME", "NO_G_NEEDS_VOLUME", "NO_G_VERDICT", "NO_G_VERDICT_LOOP", "NO_G_LOOP_ENDS", "NO_G_NO_REGION", "MOTION_FAULT", "START_TILTED", "START_TURNED",
    "START_TURN_FROM_G_MAX_DEG", "TRIAL_SCHEMA", "TURN_TIMEOUT_S", "VERDICT_NAME", "VERDICT_PROMPT", "VERDICT_SCHEMA",
    "VOLUME_CEILING_CAPPED", "VOLUME_DIR", "VOLUME_SCHEMA", "VOLUME_STEP_M", "VOLUME_TAUGHT", "VOLUME_TEACH", "WARN_POS_M", "WARN_ROT_RAD",
    "WRIST_ROI_BBOX_XYXY"}


def test_every_module_constant_is_pinned_or_classified_as_not_sent():
    """A new text constant cannot slip past the scored pin: it must be added to SENT_TEXTS (pinned) or to NOT_SENT here (with a reason)."""
    import pathlib
    names = {k for k, v in vars(F).items() if k.isupper() and not k.startswith("_") and isinstance(v, (str, dict, list, tuple, int, float, pathlib.Path))}
    assert not set(F.SENT_TEXTS) & NOT_SENT and len(set(F.SENT_TEXTS)) == len(F.SENT_TEXTS)
    assert names - set(F.SENT_TEXTS) - NOT_SENT == set() and set(F.SENT_TEXTS) <= names
    assert {"REFLECT_TEXT", "RESULT_TEXT", "REFUSALS", "OBSERVATION_LINE", "CLEARANCE_HEIGHT_LINE", "LIBRARY_REQUEST", "GOAL_LINE"} <= set(F.SENT_TEXTS)
    assert set(F.scored_texts()["task_numbers"]) == set(F.GOALS)


def test_a_scored_launch_names_every_text_that_changed_since_the_pin(tmp_path, monkeypatch, capsys):
    code, *_ = run(tmp_path, [], [], "--pin-texts")
    assert code == A.EXIT_OK
    for change, key in [(lambda m: m.setattr(F, "REFLECT_TEXT", F.REFLECT_TEXT + " "), "texts.REFLECT_TEXT"),
                        (lambda m: m.setitem(F.REFUSALS, "floor", "changed"), "texts.REFUSALS"),
                        (lambda m: m.setattr(F, "OBSERVATION_LINE", F.OBSERVATION_LINE + " "), "texts.OBSERVATION_LINE"),
                        (lambda m: m.setitem(GP.ROTATION_LIMITS_DEG["cpu_fan"], "yaw", 45.0), "task_numbers.cpu_fan"),
                        (lambda m: m.setitem(F.LIMITS, "max_tilt_from_home_deg", 12.0), "texts.LIMITS")]:  # LIMITS is pinned
        with monkeypatch.context() as m:
            change(m)
            capsys.readouterr()
            code, sink, *_ = run(tmp_path / key, [], [], "--scored", "--placement-id", "P07")
            err = capsys.readouterr().err
            assert code == A.EXIT_REFUSED and sink == {} and f": {key}; pin them with --pin-texts only when the change is intended" in err
    code, sink, *_ = run(tmp_path / "same", ["cpu_fan", "0"], [], "--scored", "--placement-id", "P07")  # unchanged: it starts
    assert code == 0 and "robot" in sink


def test_a_scored_launch_refuses_when_a_pinned_module_changed_naming_the_file(tmp_path, capsys):
    """--pin-texts also stores the sha256 of the four modules; a scored launch refuses when any differs (here the pin was written
    by a golden_pose.py that differs from the one running now), naming the file."""
    import hashlib
    code, *_ = run(tmp_path, [], [], "--pin-texts")
    pin = json.loads(F.SCORED_PIN_PATH.read_text())
    assert code == A.EXIT_OK and pin["schema"] == "frontier_scored_texts.v3" and pin["code"] == F.code_hashes()
    assert pin["code"]["golden_pose.py"] == hashlib.sha256(Path(GP.__file__).read_bytes()).hexdigest()
    pin["code"]["golden_pose.py"] = "0" * 64
    F.SCORED_PIN_PATH.write_text(json.dumps(pin))
    capsys.readouterr()
    code, sink, *_ = run(tmp_path / "x", [], [], "--scored", "--placement-id", "P07")
    assert code == A.EXIT_REFUSED and sink == {} and ": code.golden_pose.py; pin them with --pin-texts" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# decisions counted and told; the last move may carry DONE; level 3 is feedback
# ---------------------------------------------------------------------------

def test_the_stand_off_goal_mode_is_gone(tmp_path):
    assert not [n for n in ("GOALS_STANDOFF", "GOAL_MODES", "STANDOFF_MM", "STANDOFF_TEXT", "SUCCESS_CRITERION") if hasattr(F, n)]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "m", "0"], [])
    assert code == 0 and "  m      " not in term.asked[1] and "invalid choice: press Enter, a, b, e, 2, 3, g, r, v, c, h, l or 0" in term.shown


def test_decisions_are_told_shown_counted_and_recorded(tmp_path):
    for text in (F.INSTRUCTIONS, *(F.skill_instructions(k) for k in (*F.LIBRARY_ORIGIN, "manual_revised"))):
        assert "arm is; compare them with what you asked.\n\n" + F.DECISIONS_SENTENCE + "\n\nMove sideways only" in text
    assert F.DECISIONS_SENTENCE not in F.EXPLORE_INSTRUCTIONS + F.GUIDED_EXPLORE_INSTRUCTIONS  # explore has no goal pose
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], [mv([0.01, 0, 0]), mv([0, 0.01, 0]), end()])
    rec, _ = record(run_dir)
    obs = [t["text"].split("\n")[-2] for t in astra.turns]
    assert code == 0 and [o.split(";")[1].strip() for o in obs] == ["decisions used so far 0", "decisions used so far 1", "decisions used so far 2"]
    assert obs[2].startswith("OBSERVATION obs02 (step 2; decisions used so far 2; moves used 2 of 25, 23 left).")
    assert rec["totals"]["decisions"] == 3 and any(x.startswith("[RESULT]") and "(3 decisions, 2 moves" in x for x in term.shown)
    assert next(j for j in journal(run_dir) if j["event"] == "frontier_trial_end")["decisions"] == 3
    tmp2 = tmp_path / "level2"  # the post-trial turn is not a decision
    tmp2.mkdir()
    store(tmp2)
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [smv(None, "DEFER"), reflect()], "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and len(astra.turns) == 2 and rec["totals"]["decisions"] == 1


def test_then_done_ends_the_trial_without_another_decision_only_when_every_move_ran(tmp_path):
    assert "then_done" in F.SCHEMA["required"] and "then_done" in F.SKILL_SCHEMA["required"]
    assert not [x for x in (F.EXPLORE_SCHEMA, F.EXPLORE_SCHEMA_NO_SKILL, F.GUIDED_EXPLORE_SCHEMA) if "then_done" in x["properties"]]  # not in explore
    assert ("- MOVE: translation_m [3] and rotation_rotvec_rad [3]. Set then_done to true if the gripper will be at the goal pose after this move; "
            "the episode then ends as DONE without another decision.") in F.ANSWER_L1
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([0.01, 0, 0]) | {"then_done": True}])
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "done" and rec["ended_by_then_done"] is True and rec["steps"][0]["then_done"] is True
    assert len(astra.turns) == 1 and rec["totals"]["decisions"] == 1 and "final_vs_G" in rec
    # a refused move: then_done is ignored and the trial goes on with the usual feedback
    tmp2 = tmp_path / "refused"
    tmp2.mkdir()
    code, sink, astra, term, run_dir = run(tmp2, ["cpu_fan", "g", "", "", "0"], [mv([0.31, 0, 0]) | {"then_done": True}, end()])  # 310 mm is refused
    rec, _ = record(run_dir)
    assert code == 0 and "ended_by_then_done" not in rec and len(astra.turns) == 2 and feedback_of(astra.turns[1])["previous_move"]["refused"]
    # a skill call: every move of the call ran (k = 1 of 3) -> DONE; the budget cut the call short -> ignored
    tmp3 = tmp_path / "skill"
    tmp3.mkdir()
    store(tmp3)
    code, sink, astra, term, run_dir = run(tmp3, ["cpu_fan", "g", "", "", "", "0"], [call("steps", {"mm": 2.0, "n": 3}, k=1) | {"then_done": True}, reflect()],
                                           "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "done" and rec["ended_by_then_done"] is True and rec["steps"][0]["skill"]["executed"] == 1
    tmp4 = tmp_path / "skill_cut"
    tmp4.mkdir()
    store(tmp4)
    code, sink, astra, term, run_dir = run(tmp4, ["cpu_fan", "g", "", "", "", "0"], [call("steps", {"mm": 2.0, "n": 3}) | {"then_done": True}, reflect()],
                                           "--level", "2", "--budget", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "budget_exhausted" and "ended_by_then_done" not in rec and rec["steps"][0]["skill"]["executed"] == 2


def test_level3_is_feedback_by_default(tmp_path):
    store(tmp_path)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DEFER"), result_reply()], "--level", "3")
    rec, _ = record(run_dir)
    first, post = astra.turns[0], astra.turns[1]
    assert code == 0 and rec["level"] == 3 and "TASK NUMBERS" not in first["text"] and F.REFERENCE_NOTE not in first["text"] and len(first["images"]) == 3
    assert F.NO_LESSONS in first["text"] and "LIBRARY (version v001)" in first["text"] and rec["information"]["task_numbers"] is None
    assert post["schema"] is F.RESULT_SCHEMA and "You used 1 decisions; fewer is better." in post["text"]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "l", "3", "0"], [], "--run-id", "r2")  # l -> 3 no longer needs --reference-dir
    assert code == 0 and "level 3" in term.shown


# ---------------------------------------------------------------------------
# alignment by the card and the RAM stick; one rotation limit of 90 degrees
# ---------------------------------------------------------------------------

def test_one_rotation_limit_of_90_degrees_for_every_move():
    """As with moving, a turn in one go has few restrictions: |rotation| <= pi/2 for every move, whatever the translation
    and the height; a long move may rotate. The tilt limit and the 100 degree yaw limit from HOME stay."""
    home = down_pose([-0.14, -0.43, 0.30], 0.0)
    kw = dict(floor_z=0.10, ceiling_z=0.40, home_xy=[-0.14, -0.43], home_tcp=home)
    at = down_pose([-0.14, -0.43, 0.25], 0.0)
    assert F.check_move(mv([0, 0, 0], [0, 0, 1.5]), at, **kw)[1] is None and F.check_move(mv([0.03, 0, 0.0], [0, 0, 1.5]), at, **kw)[1] is None
    assert F.check_move(mv([0, 0, 0], [0, 0, 1.6]), at, **kw)[1] == F.REFUSALS["rotation"].format(rad=1.6) == "rotation 1.600 rad exceeds the 1.571 rad (90 degree) per-move limit"
    assert F.check_move(mv([0.1, 0, 0], [0, 0, 0.5]), down_pose([-0.14, -0.43, 0.32], 0.0), **kw)[1] is None  # a long move may rotate
    assert F.check_move(mv([0, 0, 0], [1.0, 0, 0]), at, **kw)[1].startswith("the target would tilt the tool's z axis 57 degrees")  # the tilt stays
    assert "turned 115 degrees" in F.check_move(mv([0, 0, 0], [0, 0, 1.5]), down_pose([-0.14, -0.43, 0.25], 29.0), **kw)[1]  # 100 deg from HOME
    assert "|rotation_rotvec_rad| <= 1.57 rad (90 degrees)" in F.INTERFACE and "without rotation" not in F.INTERFACE + F.CLEARANCE_HEIGHT_LINE
    assert not [n for n in ("long_rotation", "turn_rotation", "sideways_below_clearance", "outside_area") if n in F.REFUSALS]
    # the timeout covers it: 0.3 rad took about 2.1 s on the arm, so 90 degrees about 11 s; the timeout is the profile at 0.05 rad/s plus 3 s
    assert F.move_time_s(0.0, 0.3) + F.MOVE_TIMEOUT_MARGIN_S == pytest.approx(9.5) and F.move_time_s(0.0, math.pi / 2) + F.MOVE_TIMEOUT_MARGIN_S > 34.0


class TurningSimRobot(InterpolatingSimRobot):
    """InterpolatingSimRobot that also times a turn in place (at the moveL speed in rad/s), so a key can stop it midway."""

    def _advance(self):
        if self.motion is None or np.linalg.norm(self.motion[1][:3] - self.motion[0][:3]) > 0:
            return super()._advance()
        p0, p1, t0, v, acc = self.motion
        ang = float(np.linalg.norm((Rotation.from_rotvec(p1[3:]) * Rotation.from_rotvec(p0[3:]).inv()).as_rotvec()))
        s = 1.0 if ang == 0 else min(1.0, travelled(ang, v, acc, time.time() - t0) / ang)
        pose = p0.copy()
        pose[3:] = Slerp([0.0, 1.0], Rotation.from_rotvec([p0[3:], p1[3:]]))(s).as_rotvec()
        self.tcp = p1.copy() if s >= 1.0 else pose
        if s >= 1.0:
            self.motion = None


def test_one_move_turns_90_degrees_and_s_or_q_stop_it(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([0, 0, 0], [0, 0, -1.5]), end()])  # G's yaw: 30 from HOME
    rec, _ = record(run_dir)
    s0 = rec["steps"][0]
    assert code == 0 and s0.get("executed") is True and rec["totals"]["decisions"] == 2
    assert F.yaw_turn_deg(s0["measured_after"]["tcp_pose"], s0["measured"]["tcp_pose"]) == pytest.approx(-math.degrees(1.5), abs=0.1)
    monkeypatch.setattr(A, "SimRobot", TurningSimRobot)
    for key, outcome, code_want in (("s", "operator_stop", 0), ("q", "operator_emergency_stop", A.EXIT_HALT)):
        box = {}
        term = box["term"] = Term(["cpu_fan", "g", "", "", "", "0"])
        code, sink, astra, term, run_dir = run(tmp_path / key, None, [mv([0, 0, 0], [0, 0, -1.5]), end()], on_call=key_during_moves(box, key), term=term)
        rec, _ = record(run_dir)
        s0, names = rec["steps"][0], [n for n, _ in sink["robot"].calls]
        assert code == code_want and rec["outcome"] == outcome and s0["stop_key"] == key and "stop_linear" in names
        if key == "s":  # stopped well before the 86 degrees
            assert s0["arrival"]["ended"] == "key" and abs(F.yaw_turn_deg(s0["measured_after"]["tcp_pose"], s0["measured"]["tcp_pose"])) < 45.0


# ---------------------------------------------------------------------------
# the level-3 feedback improves the library; a revision is stored with source.kind result and the versions
# before it (the self-built library) stay as they are
# ---------------------------------------------------------------------------

def test_level3_may_revise_the_library_after_the_result_and_the_version_before_stays(tmp_path):
    store(tmp_path, kind="explore")
    replies = [smv(None, "DONE"), result_reply("rule one", revise=True), changes(notes=[(1, "the fingertips are lower than they look")])]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "3")
    rec, _ = record(run_dir)
    post, lib, t = post_record(run_dir), K.current_library(tmp_path / "knowledge"), astra.turns
    assert code == 0 and t[1]["schema"] is F.RESULT_SCHEMA and F.RESULT_SCHEMA["required"] == ["skills_used", "lessons", "revise_library"]
    assert t[1]["text"].endswith(  # also how the gripper has to sit on each kind of component
        "revise_library: true if the library should be revised now with what this result taught you; you will then be asked for your "
        "changes to it. The library is what a fresh episode carries to other placements and other boards, so it holds what belongs to the "
        "robot, the gripper and the cameras (for example where your fingertips really are relative to what you see) and how the gripper has to "
        "sit on each kind of component to be at its goal pose (stated relative to what you see of the part, for example how far the fingertips "
        "must go below its top), never where anything in this scene is. The purpose of a revision, in this order: first that a fresh episode "
        "ends closer to the goal pose, then that it needs fewer decisions; the aim is three.")
    # the request asks only for the changes and shows the notes paragraph by paragraph
    assert t[2] == {"thread": "thread-1", "text": F.LIBRARY_CHANGES_RESULT.format(paragraphs="[1] hand-written notes"), "images": [], "schema": F.LIBRARY_CHANGES_SCHEMA}
    assert F.LIBRARY_REVISE == "REVISION: " + F.LIBRARY_REQUEST and "so record only what belongs to the robot and the cameras, never where" in F.LIBRARY_REVISE
    assert F.LIBRARY_CHANGES_RESULT.startswith(
        "REVISION: send only what you change. The library you were given at the start of this episode stays exactly as it is, character for "
        "character, except for what you send now. The library is used on other boards and placements, so record what belongs to the robot, "
        "the gripper and the cameras, and how the gripper has to sit on each kind of component to be at its goal pose (stated relative to what "
        "you see of the part, for example how far the fingertips must go below its top), never where anything in this scene is (no positions or "
        "heights of components, the board or the floor).")
    v1_skills = json.loads((tmp_path / "knowledge" / "library" / "v001.json").read_text())["skills"]
    assert lib["library"]["skills"] == v1_skills and post["turns"][1]["reply"] == changes(notes=[(1, "the fingertips are lower than they look")])  # the skills carried over as they were
    src = lib["library"]["source"]
    assert lib["version"] == 2 and lib["library"]["parent_version"] == 1 and lib["library"]["notes"] == "the fingertips are lower than they look"
    assert src["kind"] == "result" and src["eval_trial_id"] == rec["eval_trial_id"] and "feedback_origin" not in src
    v1 = json.loads((tmp_path / "knowledge" / "library" / "v001.json").read_text())
    assert (v1["source"]["kind"], v1["notes"]) == ("explore", "hand-written notes")  # the self-built version is untouched
    assert post["kind"] == "result" and [x["kind"] for x in post["turns"]] == ["result", "library"] and post["revision"]["notes"] == lib["library"]["notes"]
    assert sorted(post["stored"]) == ["experience", "library"] and post["stored"]["experience"].endswith("experience.jsonl")
    assert (post["stored"]["library"]["version"], post["stored"]["library"]["sha256"]) == (2, lib["sha256"])
    assert [les["rule"] for les in K.latest_lessons(tmp_path / "knowledge", "cpu_fan")] == ["rule one"]  # the lesson list as before
    shown = next(x for x in term.shown if x.startswith("[LIBRARY] stored as v002"))
    assert "\n  notes, paragraph 1: the fingertips are lower than they look\n" in shown and "unchanged: every other paragraph and skill (1 note changes, 0 skills sent). The library now: 1 paragraphs of notes, 2 skills, " in shown
    assert [(j["what"], j.get("source")) for j in journal(run_dir) if j["event"] == "frontier_knowledge_write"] == [("experience", None), ("library", "result")]


def test_level3_without_revise_library_stores_only_the_lessons(tmp_path):
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), result_reply("rule one")], "--level", "3")
    post = post_record(run_dir)
    assert code == 0 and len(astra.turns) == 2 and list(post["stored"]) == ["experience"] and "revision" not in post
    assert K.current_library(tmp_path / "knowledge")["version"] == 1
    assert [les["rule"] for les in K.latest_lessons(tmp_path / "knowledge", "cpu_fan")] == ["rule one"]


def test_frozen_level3_asks_for_no_revision_and_writes_nothing(tmp_path):
    store(tmp_path, kind="explore")
    before = sorted(p.relative_to(tmp_path) for p in (tmp_path / "knowledge").rglob("*"))
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), result_reply(revise=True)],
                                           "--level", "3", "--freeze-knowledge")
    post = post_record(run_dir)
    assert code == 0 and len(astra.turns) == 2 and post["stored"] == "not stored: the knowledge directory is frozen" and "revision" not in post
    assert sorted(p.relative_to(tmp_path) for p in (tmp_path / "knowledge").rglob("*")) == before


def test_after_a_floor_refusal_level3_stores_neither_the_lessons_nor_a_revision(tmp_path):
    store(tmp_path, kind="explore")
    replies = [smv([0, 0, -0.04]), smv(None, "DEFER"), result_reply(revise=True)]  # 30 mm above G: below G - 5 mm
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "3")
    rec, _ = record(run_dir)
    post = post_record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"] == F.REFUSALS["floor"] and len(astra.turns) == 3  # no library turn
    assert post["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)" and "revision" not in post
    assert K.current_library(tmp_path / "knowledge")["version"] == 1 and K.latest_lessons(tmp_path / "knowledge", "cpu_fan") in (None, [])


def test_a_library_revised_with_feedback_keeps_the_mark_and_the_origin_through_later_revisions(tmp_path):
    store(tmp_path, kind="explore")
    code, *_ = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), result_reply(revise=True), changes(notes=[(1, "after feedback")])], "--level", "3")
    assert code == 0 and K.current_library(tmp_path / "knowledge")["library"]["source"]["kind"] == "result"
    # "g": the run before saved a G, so the reuse question comes first (Enter = teach by joystick). Level 2 is given the library (no refusal),
    # is told the result origin, and its REFLECT revision carries the mark
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv(None, "DEFER"), reflect(revise=True), lib_reply("third")],
                                     "--run-id", "r2", "--level", "2")
    lib = K.current_library(tmp_path / "knowledge")
    assert code == 0 and astra.instructions == [F.skill_instructions("result")] and F.LIBRARY_ORIGIN["result"] in astra.instructions[0]
    assert not any("refused, nothing moved" in x for x in term.shown)
    assert lib["version"] == 3 and (lib["library"]["source"]["kind"], lib["library"]["source"]["feedback_origin"]) == ("reflect", True)
    # a trial given the marked reflect revision is told the same origin; an unrevised trial writes nothing more
    code, sink, astra, term, _ = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv(None, "DEFER"), reflect()], "--run-id", "r3", "--level", "2")
    assert code == 0 and astra.instructions == [F.skill_instructions("result")] and K.current_library(tmp_path / "knowledge")["version"] == 3
    assert "including trials after which you were told the measured error" in astra.instructions[0]
    assert F.library_origin({"kind": "result"}) == "result" and F.library_origin({"kind": "reflect", "feedback_origin": True}) == "result"
    assert F.library_origin({"kind": "reflect"}) == "reflect" and F.library_origin({"kind": "result", "manual_origin": True}) == "manual_revised"


def test_a_stored_library_of_kind_result_loads(tmp_path):
    store(tmp_path, kind="result")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DEFER"), reflect()], "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and astra.instructions == [F.skill_instructions("result")] and rec["information"]["library_version"] == 1
    assert not any("malformed" in x for x in term.shown)


# ---------------------------------------------------------------------------
# the cpu_fan goal is the description Astra wrote itself from the views at the taught G, without its sizes in
# millimetres and with the fingertip height not specified; the shared sentences (camera side, alignment, DEFER) follow unchanged
# ---------------------------------------------------------------------------

def test_the_cpu_fan_goal_is_astras_own_description_without_millimetres_or_a_height():
    g = F.GOALS["cpu_fan"]
    own = ("Find the CPU fan by its circular wire guard. Target the screw standing at the centre of the guard, not a corner mounting screw. "
           "With the fingers open and pointing down, centre the gap over the screw and lower straight toward the fan. Stop with one pad on each "
           "side, about equal gaps to the screw, the fingertips below the top of the screw and clear of the wire guard; how far below is not "
           "specified. Leave the fingers open.")
    assert g == own + F._START + F._DEFER and " mm" not in own


# ---------------------------------------------------------------------------
# every taught corner limits the explore volume. Corners far out are taught low (the arm reaches a singularity when
# it is high there), so the volume has a roof through all of them, and it is used up to HOME + 0.05 m
# ---------------------------------------------------------------------------

def test_the_volume_has_a_roof_through_every_taught_corner():
    # 14 taught corners (x, y, z): 4 low ones far out, 2 at mid height, 8 high ones nearer the middle
    pts = [(-0.3903, -0.7011, 0.0088), (-0.3453, -0.2539, 0.0088), (0.3137, -0.1933, 0.0079), (0.2620, -0.7552, 0.0084), (-0.3565, -0.7050, 0.2429),
           (-0.3115, -0.2270, 0.2429), (-0.3488, -0.5670, 0.3997), (-0.2972, -0.3009, 0.4534), (0.2126, -0.2629, 0.4534), (0.1484, -0.6150, 0.3997),
           (-0.1429, -0.6684, 0.3919), (-0.1222, -0.5337, 0.4246), (-0.1062, -0.2046, 0.4527), (-0.3213, -0.6011, 0.3455)]
    corners = [{"tcp_pose": vpose(*p)} for p in pts]
    vol = {"id": "v001", "corners": corners, "outline_xy_m": F.outline_of(corners), "floor_z": min(p[2] for p in pts), "ceiling_z": max(p[2] for p in pts), "keep_out": None}
    assert len(vol["outline_xy_m"]) == 7
    for x, y, z in pts:  # the roof passes through every corner: the corner itself is allowed, 1 mm above it is not
        assert F.roof_z(vol, (x, y)) == pytest.approx(z, abs=1e-9)
        assert F.point_problem(vol, vpose(x, y, z)) is None and F.point_problem(vol, vpose(x, y, z + 0.001)) == "ceiling"
    capped = F.capped_volume(vol, 0.3257 + F.EXPLORE_CEILING_ABOVE_HOME_M)  # HOME + the explore ceiling
    assert capped["ceiling_z"] == pytest.approx(0.3757) and capped["taught_ceiling_z"] == pytest.approx(0.4534)
    for x, y in ((-0.1625, -0.5769), (-0.1044, -0.4225), (0.0176, -0.4891), (-0.2308, -0.5564), (-0.0622, -0.4384)):  # HOME and the taught goals
        assert F.roof_z(capped, (x, y)) == pytest.approx(0.3757) and F.point_problem(capped, vpose(x, y, 0.3257)) is None
    assert F.roof_z(capped, (-0.3213, -0.6011)) == pytest.approx(0.3455)  # corner 14 lies inside the convex hull of the others: it still limits
    assert F.roof_z(capped, (0.20, -0.45)) < 0.3257 and F.point_problem(capped, vpose(0.20, -0.45, 0.3257)) == "ceiling"  # far out: lower than HOME
    assert F.point_problem(capped, vpose(0.20, -0.45, 0.1232)) is None and F.point_problem(capped, vpose(0.20, -0.45, 0.005)) == "floor"
    # a straight move at HOME height toward the far side is refused where the roof comes down; the same move at the clearance height passes
    home = vpose(-0.1625, -0.5769, 0.3257)
    assert F.path_problem(capped, home, vpose(0.1375, -0.5769, 0.3257)) is None and F.path_problem(capped, home, vpose(0.22, -0.45, 0.3257)) == "ceiling"
    assert F.path_problem(capped, vpose(-0.1625, -0.5769, 0.1232), vpose(0.22, -0.45, 0.1232)) is None


def test_a_low_and_a_high_corner_at_one_place_are_one_roof_point():
    assert F.roof_z(VOL, (-0.10, -0.45)) == pytest.approx(0.40) and F.roof_z({**VOL, "ceiling_z": 0.35}, (-0.10, -0.45)) == pytest.approx(0.35)
    wedge = {**VOL, "corners": [{"tcp_pose": VOL_CORNERS[i]} for i in (0, 1, 6, 7)]}  # 2 low at y -0.55, 2 high at y -0.35: the roof slopes
    assert F.roof_z(wedge, (-0.10, -0.45)) == pytest.approx(0.26) and F.point_problem(wedge, vpose(-0.10, -0.45, 0.27)) == "ceiling"
    assert F.point_problem(wedge, vpose(-0.10, -0.45, 0.25)) is None


# ---------------------------------------------------------------------------
# a move that ends by its timeout is a motion fault: the arm did not carry it out, so the episode ends as motion_fault, no
# verdict is asked and Astra gets no turn after it (it would revise the library from moves that never happened)
# ---------------------------------------------------------------------------

def test_a_move_that_times_out_ends_the_trial_as_motion_fault_without_a_post_trial_turn(tmp_path, monkeypatch):
    store(tmp_path, kind="explore")
    real = A.SimRobot.move_linear

    def stuck(self, *args, **kw):  # the trial's own moves are sent asynchronously: the arm does not carry them out
        return None if kw.get("asynchronous") else real(self, *args, **kw)
    monkeypatch.setattr(A.SimRobot, "move_linear", stuck)
    monkeypatch.setattr(F, "MOVE_TIMEOUT_MARGIN_S", 0.05)
    # teach G, start the trial, approve the move, then 0 at the gate (stay; a reset would send blocking moves, which this fake still executes)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [smv([0.0, 0.0, -0.02]), reflect(revise=True), lib_reply("from a fault")],
                                           "--level", "2")
    rec, _ = record(run_dir)
    a = rec["steps"][0]["arrival"]
    assert code == 0 and rec["outcome"] == "motion_fault" and a["ended"] == "timeout" and a["pos_err_m"] == pytest.approx(0.02, abs=1e-6)
    assert F.MOTION_FAULT.format(mm=20.0) in term.shown and len(astra.turns) == 1  # the decision only: no REFLECT, no library turn
    assert not (run_dir / "astra" / "adhoc" / "cpu_fan" / "trial_000" / F.POST_RECORD_NAME).exists()
    assert not any(a.startswith("Your verdict") for a in term.asked) and K.current_library(tmp_path / "knowledge")["version"] == 1
    assert [j["pos_err_m"] for j in journal(run_dir) if j["event"] == "frontier_motion_fault"] == [pytest.approx(0.02, abs=1e-6)]


# ---------------------------------------------------------------------------
# menu a, the auto loop: level-3 trials one after another, no move approved by the operator; after two
# successes in a row the start moves to the home plus a random offset. The operator's verdict is asked after
# every trial and it is the loop's success
# ---------------------------------------------------------------------------

TO_G = [-0.02, 0.01, -0.03]  # START -> G


def trial_dirs(run_dir, comp="cpu_fan"):
    return sorted(p.name for p in (run_dir / "astra" / "adhoc" / comp).glob("trial_*"))


def test_the_auto_loop_runs_trials_without_prompts_and_shifts_the_start_after_two_successes(tmp_path):
    store(tmp_path, kind="explore")
    write_clearance(START[2] - 0.035)  # the loop's first start is 35 mm above the clearance height: the start may be shifted
    at_goal = [smv(TO_G), smv(None, "DONE"), result_reply()]
    replies = [*at_goal, *at_goal, smv(None, "DONE"), result_reply(), smv(None, "DONE"), result_reply()]
    term = Term(["cpu_fan", "g", "a", "4", "", "0"], verdicts=["1", "1", "2", "2"])  # "" = the clearance height is still valid (once per launch)
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "3", term=term)
    recs = [record(run_dir, i)[0] for i in range(4)]
    assert code == 0 and trial_dirs(run_dir) == [f"trial_{i:03d}" for i in range(4)] and len(astra.turns) == 10 and not astra.replies
    assert [r["outcome"] for r in recs] == ["done"] * 4 and [r["auto_success"] for r in recs] == [True, True, False, False]
    assert [(r["auto_loop"]["index"], r["auto_loop"]["of"], r["auto_loop"]["streak"]) for r in recs] == [(1, 4, 0), (2, 4, 1), (3, 4, 0), (4, 4, 0)]
    assert recs[0]["steps"][0]["operator"] == "auto" and [post_record(run_dir, i)["kind"] for i in range(4)] == ["result"] * 4  # the feedback as after every level-3 trial
    # no approval, no question before the return; one question at the loop's start; the operator's verdict after every trial
    assert sum(a.startswith("[AUTO] level-3 trials of cpu_fan one after another") for a in term.asked) == 1
    assert next(a for a in term.asked if a.startswith("[AUTO]")).endswith(  # one choice per line, as every operator prompt
        "How many trials at most?\n  number run at most that many trials\n  0      cancel (nothing moves)\nchoice: ")
    assert not any(a.startswith("Approve") or "The arm stays where the trial ended" in a for a in term.asked)
    assert term.asked.count(F.VERDICT_PROMPT) == 4
    assert [json.loads((record(run_dir, i)[1] / F.VERDICT_NAME).read_text())["verdict"] for i in range(4)] == ["success", "success", "failure", "failure"]
    assert "verdict" not in recs[1]["auto_loop"]  # the counters of the loop only
    # the start of trials 3 and 4: the loop's first start plus an offset, 20 to 50 mm sideways, 0 to 30 mm down, the same orientation
    starts = run_dir / "experiment_a" / "starts"
    home = recs[0]["start_measured"]["tcp_pose"]
    assert np.allclose(home, START, atol=1e-9) and recs[0]["auto_loop"]["first_start"] == recs[0]["start"]["start_id"]
    sid = recs[2]["start"]["start_id"]
    assert sid.endswith("_shifted") and recs[3]["start"]["start_id"] == sid and recs[1]["start"]["start_id"] == recs[0]["start"]["start_id"] != sid
    p = recs[2]["start_measured"]["tcp_pose"]
    assert 0.02 - 1e-6 <= math.dist(p[:2], home[:2]) <= 0.05 + 1e-6 and -0.03 - 1e-6 <= p[2] - home[2] <= 1e-6
    assert np.allclose(pose6_to_matrix(p)[:3, :3], pose6_to_matrix(home)[:3, :3], atol=1e-9)
    assert json.loads((starts / f"{sid}.json").read_text())["source"].startswith("auto loop: dx ")
    j = journal(run_dir)
    shift = [e for e in j if e["event"] == "frontier_auto_start_shift"]
    assert len(shift) == 1 and shift[0]["start_id"] == sid and shift[0]["arrived"] is True and shift[0]["arrival"]["ended"] == "arrived"
    assert [e["of"] for e in j if e["event"] == "frontier_auto_begin"] == [4]
    end_row = next(e for e in j if e["event"] == "frontier_auto_end")
    assert (end_row["end"], end_row["index"], end_row["successes"], end_row["shifts"], end_row["start_id"]) == ("the number of trials was reached", 4, 2, 1, sid)
    assert any(s.startswith("[AUTO] ended after 4 of 4 trials (2 successes by your verdict, 1 start shifts): the number of trials was reached.") for s in term.shown)


def test_without_a_clearance_height_the_start_is_not_shifted(tmp_path):
    store(tmp_path, kind="explore")
    at_goal = [smv(TO_G), smv(None, "DONE"), result_reply()]
    term = Term(["cpu_fan", "g", "a", "3", "0"], verdicts=["1", "1", "1"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [*at_goal, *at_goal, *at_goal], "--level", "3", term=term)
    recs = [record(run_dir, i)[0] for i in range(3)]
    assert code == 0 and [r["auto_success"] for r in recs] == [True] * 3 and len({r["start"]["start_id"] for r in recs}) == 1
    assert sum(s.startswith("[AUTO] 2 successes in a row, but the start is not moved") for s in term.shown) == 1
    assert not [e for e in journal(run_dir) if e["event"] == "frontier_auto_start_shift"]
    assert [r["auto_loop"]["streak"] for r in recs] == [0, 1, 0]  # the count starts again after two


def test_the_loop_counts_the_operators_verdict_not_the_programs(tmp_path):
    store(tmp_path, kind="explore")
    at_goal, away = [smv(TO_G), smv(None, "DONE"), result_reply()], [smv(None, "DONE"), result_reply()]
    # trials 1 and 2 stop away from G (the program: FAIL) and the operator says success; 3 and 4 stop at G (SUCCESS): failure, then Enter = none
    astra, asked_at = FakeAstra([*away, *away, *at_goal, *at_goal], None), []

    class Noting(Term):
        def ask(self, prompt):
            if prompt == F.VERDICT_PROMPT:
                asked_at.append(len(astra.turns))
            return super().ask(prompt)
    term = Noting(["cpu_fan", "g", "a", "4", "0"], verdicts=["1", "1", "2", ""])
    code, sink, astra, term, run_dir = run(tmp_path, None, None, "--level", "3", term=term, astra=astra)
    recs = [record(run_dir, i)[0] for i in range(4)]
    assert code == 0 and [r["auto_success"] for r in recs] == [False, False, True, True]
    assert [(r["auto_loop"]["index"], r["auto_loop"]["streak"], r["auto_loop"]["successes"]) for r in recs] == [(1, 0, 0), (2, 1, 1), (3, 0, 2), (4, 0, 2)]
    assert sum(s.startswith("[AUTO] 2 successes in a row, but the start is not moved") for s in term.shown) == 1  # after the operator's two (no clearance height here)
    verdicts = [json.loads((record(run_dir, i)[1] / F.VERDICT_NAME).read_text()) for i in range(4)]
    assert [(v["verdict"], v["auto_success"]) for v in verdicts] == [("success", False), ("success", False), ("failure", True), (None, True)]
    assert asked_at == [1, 3, 6, 9] and len(astra.turns) == 10  # each verdict is asked with the arm at the stop, before that trial's RESULT turn
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["successes"] == 2
    assert any(s.startswith("[AUTO] ended after 4 of 4 trials (2 successes by your verdict, 0 start shifts)") for s in term.shown)
    assert "the feedback turns" not in str([e for e in journal(run_dir) if e["event"] == "frontier_auto_end"])  # the verdict keys did not end the loop


def test_auto_verdict_takes_the_programs_verdict_and_asks_nobody(tmp_path):
    store(tmp_path, kind="explore")
    write_clearance(START[2] - 0.035)  # the start may be shifted after two successes
    at_goal, away = [smv(TO_G), smv(None, "DONE"), result_reply()], [smv(None, "DONE"), result_reply()]
    # trials 1 and 2 stop at G (the program: SUCCESS), then the start is shifted; 3 and 4 stop away from G (FAIL)
    astra, shown_at = FakeAstra([*at_goal, *at_goal, *away, *away], None), []

    class Noting(Term):
        def show(self, text):
            if text.startswith("[VERDICT] --auto-verdict"):
                shown_at.append(len(astra.turns))
            return super().show(text)
    term = Noting(["cpu_fan", "g", "a", "4", "", "0"], verdicts=["2", "2", "1", "1"])  # the opposite answers are ready and must stay unused
    code, sink, astra, term, run_dir = run(tmp_path, None, None, "--level", "3", "--auto-verdict", term=term, astra=astra)
    recs = [record(run_dir, i)[0] for i in range(4)]
    assert code == 0 and [r["outcome"] for r in recs] == ["done"] * 4 and [r["auto_success"] for r in recs] == [True, True, False, False]
    assert F.VERDICT_PROMPT not in term.asked and term.verdicts == ["2", "2", "1", "1"]  # nobody was asked
    verdicts = [json.loads((record(run_dir, i)[1] / F.VERDICT_NAME).read_text()) for i in range(4)]
    assert [(v["verdict"], v["auto_success"], v["by"], v["input_closed"]) for v in verdicts] == [
        ("success", True, "program (--auto-verdict)", False)] * 2 + [("failure", False, "program (--auto-verdict)", False)] * 2
    assert shown_at == [2, 5, 7, 9] and len(astra.turns) == 10  # the line comes where the question came: after the result, before that trial's RESULT turn
    assert [s for s in term.shown if s.startswith("[VERDICT]")] == [
        "[VERDICT] --auto-verdict: success, the program's verdict; you are not asked."] * 2 + [
        "[VERDICT] --auto-verdict: failure, the program's verdict; you are not asked."] * 2
    # the loop counts the program's verdict: two successes in a row shift the start before trial 3
    assert [(r["auto_loop"]["index"], r["auto_loop"]["streak"], r["auto_loop"]["successes"]) for r in recs] == [(1, 0, 0), (2, 1, 1), (3, 0, 2), (4, 0, 2)]
    assert recs[2]["start"]["start_id"].endswith("_shifted") and recs[1]["start"]["start_id"] == recs[0]["start"]["start_id"]
    prompt = next(a for a in term.asked if a.startswith("[AUTO]"))
    assert "the program's verdict stands (--auto-verdict" in prompt and "you are NOT asked" in prompt and "your verdict" not in prompt
    assert "After 2 successes in a row by the program's verdict the start moves" in prompt
    j = journal(run_dir)
    assert next(e for e in j if e["event"] == "frontier_session")["auto_verdict"] is True
    assert [(e["verdict"], e["by"]) for e in j if e["event"] == "frontier_operator_verdict"] == [("success", "program")] * 2 + [("failure", "program")] * 2
    assert next(e for e in j if e["event"] == "frontier_auto_end")["successes"] == 2
    assert any(s.startswith("[AUTO] ended after 4 of 4 trials (2 successes by the program's verdict, 1 start shifts)") for s in term.shown)
    assert "verdict" not in json.dumps([t["text"] for t in astra.turns]).lower().replace("verdict the", "")  # nothing of it reaches Astra


def test_without_auto_verdict_the_operator_is_asked_and_the_record_has_no_by(tmp_path):
    store(tmp_path, kind="explore")
    term = Term(["cpu_fan", "g", "a", "1", "0"], verdicts=["1"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()], "--level", "3", term=term)
    v = json.loads((record(run_dir)[1] / F.VERDICT_NAME).read_text())
    assert code == 0 and term.asked.count(F.VERDICT_PROMPT) == 1 and (v["verdict"], v["auto_success"]) == ("success", False) and "by" not in v
    session = next(e for e in journal(run_dir) if e["event"] == "frontier_session")
    assert session["auto_verdict"] is False and session["auto_starts"] is None
    assert "by" not in next(e for e in journal(run_dir) if e["event"] == "frontier_operator_verdict")


BIG = [(-0.30, -0.65), (0.10, -0.65), (0.10, -0.25), (-0.30, -0.25)]  # a 400 mm square around START for the far starts


def far_setup(tmp_path, clearance=0.09):
    """A library, a clearance height 90 mm below START (the far starts lie 80 mm or more above it) and a volume with room for far starts."""
    store(tmp_path, kind="explore")
    if clearance is not None:
        write_clearance(clearance)
    return write_volume(outline_xy_m=[list(q) for q in BIG], keep_out=None, corners=[{"tcp_pose": vpose(x, y, z)} for z in (0.12, 0.40) for x, y in BIG])


@pytest.mark.parametrize("option, n, far_before", [("2,1", 5, [3, 4, 5]), ("5,3", 12, [6, 9, 12]), ("5,3", 5, []), ("1,2", 4, [2, 4])])
def test_auto_starts_changes_the_start_by_the_count_of_trials_whatever_the_verdicts(tmp_path, option, n, far_before):
    far_setup(tmp_path)
    replies = [smv(None, "DONE"), result_reply()] * n  # every trial ends where it starts: away from G, the program's FAIL
    term = Term(["cpu_fan", "g", "a", str(n), "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "3", "--auto-verdict", "--auto-starts", option, term=term)
    recs = [record(run_dir, i)[0] for i in range(n)]
    assert code == 0 and not astra.replies and [r["auto_success"] for r in recs] == [False] * n and F.VERDICT_PROMPT not in term.asked
    ids = [r["start"]["start_id"] for r in recs]
    changed = [i + 1 for i in range(1, n) if ids[i] != ids[i - 1]]  # the trials (counted from 1) that begin from a new start
    assert changed == far_before and all(ids[i - 1].endswith("_far") for i in far_before) and not ids[0].endswith("_far")
    poses = [r["start_measured"]["tcp_pose"] for r in recs]
    assert np.allclose(poses[0], START, atol=1e-9)
    home_z = recs[0]["bounds_base_m"]["home_tcp"][2]
    for i in far_before:  # far from the start before it, inside the volume, 80 mm or more above the clearance height and not above HOME
        new, old = poses[i - 1], poses[i - 2]
        assert math.dist(new[:2], old[:2]) >= 0.15 - 1e-6 and 0.09 + 0.08 - 1e-6 <= new[2] <= home_z + 1e-6
        assert BIG[0][0] <= new[0] <= BIG[1][0] and BIG[0][1] <= new[1] <= BIG[2][1]
        assert np.allclose(pose6_to_matrix(new)[:3, :3], pose6_to_matrix(START)[:3, :3], atol=1e-9)
    j = journal(run_dir)
    far = [e for e in j if e["event"] == "frontier_auto_far_start"]
    assert [e["start_id"] for e in far] == [ids[i - 1] for i in far_before] and all(e["arrived"] and e["arrival"]["ended"] == "arrived" for e in far)
    assert not [e for e in j if e["event"] == "frontier_auto_start_shift"]  # the shift after two successes is replaced
    end_row = next(e for e in j if e["event"] == "frontier_auto_end")
    assert (end_row["end"], end_row["index"], end_row["shifts"]) == ("the number of trials was reached", n, len(far_before))
    first, every = option.split(",")
    assert next(e for e in j if e["event"] == "frontier_session")["auto_starts"] == [int(first), int(every)]
    prompt = next(a for a in term.asked if a.startswith("[AUTO]"))
    assert f"--auto-starts: the first {first} trials start from {ids[0]}; then, before every {every} further trials, the arm moves by itself" in prompt
    assert "at least 150 mm sideways" in prompt and "between 80 mm above the clearance height and HOME's height" in prompt and "successes in a row" not in prompt
    assert sum(x.startswith("[AUTO] --auto-starts: the start moves ") for x in term.shown) == len(far_before)
    for d in (run_dir / "experiment_a" / "starts").glob("start_*_far.json"):
        assert json.loads(d.read_text())["source"].startswith("auto loop (--auto-starts): ")


def test_auto_starts_with_the_operators_verdict_still_asks_and_successes_do_not_shift(tmp_path):
    far_setup(tmp_path)
    at_goal = [smv(TO_G), smv(None, "DONE"), result_reply()]
    term = Term(["cpu_fan", "g", "a", "3", "", "0"], verdicts=["1", "1", "1"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [*at_goal, *at_goal, *at_goal], "--level", "3", "--auto-starts", "3,1", term=term)
    recs = [record(run_dir, i)[0] for i in range(3)]
    assert code == 0 and term.asked.count(F.VERDICT_PROMPT) == 3 and len({r["start"]["start_id"] for r in recs}) == 1  # two successes in a row move nothing
    prompt = next(a for a in term.asked if a.startswith("[AUTO]"))
    assert "After every trial you are asked for your verdict" in prompt and "--auto-starts: the first 3 trials" in prompt


@pytest.mark.parametrize("clearance, volume, why", [
    (None, {}, "no clearance height is taught"), (0.09, None, "no volume is taught"), (0.20, {}, "start_001_joystick is below the clearance height"),
    (0.09, {"keep_out": VOL["keep_out"]}, "clearance height c001 is not used: its z 0.0900 m is below the keep-out floor z 0.1700 m of volume v001")])
def test_auto_starts_is_refused_without_a_usable_clearance_height_a_volume_or_a_start_above_it(tmp_path, clearance, volume, why):
    store(tmp_path, kind="explore")
    if clearance is not None:
        write_clearance(clearance)
    if volume is not None:
        write_volume(**{"outline_xy_m": [list(q) for q in BIG], "keep_out": None, "corners": [{"tcp_pose": vpose(x, y, z)} for z in (0.12, 0.40) for x, y in BIG], **volume})
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "a", "0"], [], "--level", "3", "--auto-starts", "2,1")
    shown = [x for x in term.shown if x.startswith("[AUTO] refused, nothing moved: --auto-starts needs")]
    assert code == 0 and len(shown) == 1 and shown[0].endswith(f"; {why}.") and trial_dirs(run_dir) == [] and not astra.turns
    assert not any(a.startswith("[AUTO] level-3 trials") for a in term.asked)  # the number of trials is not asked


def test_a_far_start_and_the_line_to_it_stay_inside_a_slanted_three_sided_volume(tmp_path):
    """The draw is made in the box around the outline and up to HOME's height: only the path check keeps the far starts inside this volume
    (a triangle seen from above, its roof falling from 0.40 m at the base to 0.19 m at the apex)."""
    store(tmp_path, kind="explore")
    write_clearance(0.09)
    tri = [(-0.30, -0.65), (0.10, -0.65), (-0.10, -0.25)]
    vol = write_volume(outline_xy_m=[list(q) for q in tri], keep_out=None,
                       corners=[{"tcp_pose": vpose(x, y, 0.12)} for x, y in tri] + [{"tcp_pose": vpose(x, y, z)} for (x, y), z in zip(tri, (0.40, 0.40, 0.19))])
    n = 9
    term = Term(["cpu_fan", "g", "a", str(n), "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * n, "--level", "3", "--auto-verdict", "--auto-starts", "1,1", term=term)
    recs = [record(run_dir, i)[0] for i in range(n)]
    poses = [r["start_measured"]["tcp_pose"] for r in recs]
    assert code == 0 and len({r["start"]["start_id"] for r in recs}) == n and [r["outcome"] for r in recs] == ["done"] * n  # no trial refused for its start
    checked = {**F.capped_volume(vol, recs[0]["bounds_base_m"]["ceiling_z"]), "keep_out": None}
    for old, new in zip(poses, poses[1:]):
        assert GP.outline_distance(new[:2], vol["outline_xy_m"]) == 0 and new[2] <= F.roof_z(checked, new[:2]) + 1e-6 and new[2] >= 0.17 - 1e-6
        assert F.path_problem(checked, old, new) is None and math.dist(new[:2], old[:2]) >= 0.15 - 1e-6


def test_a_second_loop_begins_from_the_last_far_start_and_draws_from_the_same_height_range(tmp_path):
    far_setup(tmp_path)
    term = Term(["cpu_fan", "g", "a", "3", "", "a", "3", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * 6, "--level", "3", "--auto-verdict", "--auto-starts", "1,1", term=term)
    recs = [record(run_dir, i)[0] for i in range(6)]
    ids, zs = [r["start"]["start_id"] for r in recs], [r["start_measured"]["tcp_pose"][2] for r in recs]
    assert code == 0 and len(set(ids)) == 5 and ids[3] == ids[2] and ids[2].endswith("_far")  # the second loop's first trial: where the first loop ended
    home_z = recs[0]["bounds_base_m"]["home_tcp"][2]
    assert all(0.17 - 1e-6 <= z <= home_z + 1e-6 for z in zs[1:]) and not any(x.startswith("[AUTO] refused") for x in term.shown)
    prompts = [a for a in term.asked if a.startswith("[AUTO]")]
    assert len(prompts) == 2 and f"the first 1 trials start from {ids[2]};" in prompts[1]
    assert [e["shifts"] for e in journal(run_dir) if e["event"] == "frontier_auto_end"] == [2, 2]


def test_no_far_move_from_below_the_clearance_height(tmp_path):
    """In the simulator the joint move of the return leaves the TCP where the trial ended: at G, below this clearance height."""
    far_setup(tmp_path, clearance=0.16)
    term = Term(["cpu_fan", "g", "a", "3", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(TO_G), smv(None, "DONE"), result_reply()], "--level", "3", "--auto-verdict", "--auto-starts", "1,1", term=term)
    j = journal(run_dir)
    assert code == 0 and trial_dirs(run_dir) == ["trial_000"] and not [e for e in j if e["event"] == "frontier_auto_far_start"]
    assert next(e for e in j if e["event"] == "frontier_auto_end")["end"] == "no new start: the arm is below the clearance height"
    assert any(x.startswith("[AUTO] --auto-starts: nothing moved, the arm is below the clearance height. The start stays ") for x in term.shown)


def test_auto_verdict_also_stands_for_a_single_trial_outside_the_loop(tmp_path):
    store(tmp_path)
    term = Term(["cpu_fan", "g", "", "a", "", "0"], verdicts=["2"])  # the answers of the single-trial verdict test; the verdict answer must stay unused
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(to(GOAL)), smv(None, "DONE"), reflect()], "--level", "2", "--auto-verdict", term=term)
    rec, tdir = record(run_dir)
    v = json.loads((tdir / F.VERDICT_NAME).read_text())
    assert code == 0 and F.VERDICT_PROMPT not in term.asked and term.verdicts == ["2"]
    assert (v["verdict"], v["by"]) == ("success" if rec["auto_success"] else "failure", "program (--auto-verdict)")


def test_s_during_the_move_to_a_far_start_ends_the_loop_where_the_arm_stops(tmp_path):
    far_setup(tmp_path)
    box = {}
    term = box["term"] = Term(["cpu_fan", "g", "a", "4", "", "0"])  # "" = the clearance height is still valid; after the loop has ended: 0
    replies = [smv(None, "DONE"), result_reply()] * 4
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "3", "--auto-verdict", "--auto-starts", "1,1", on_call=key_during_moves(box, "s"), term=term)
    assert code == 0 and trial_dirs(run_dir) == ["trial_000"] and len(astra.turns) == 2
    j = journal(run_dir)
    far = [e for e in j if e["event"] == "frontier_auto_far_start"]
    assert len(far) == 1 and far[0]["arrived"] is False and far[0]["stop_key"] == "s"
    end_row = next(e for e in j if e["event"] == "frontier_auto_end")
    assert end_row["end"] == "the move to the new start was stopped or did not arrive" and end_row["start_id"] == far[0]["start_id"]
    assert any(x.endswith("(where the arm stopped: the move did not arrive).") for x in term.shown)


def test_the_auto_options_are_checked_and_without_them_the_loop_prompt_is_unchanged(capsys):
    assert F.auto_count_prompt(False, None) == F.AUTO_COUNT_PROMPT and F.auto_starts_arg("5,3") == (5, 3)
    for verdict in (False, True):
        for starts in (None, (5, 3)):  # every combination builds (each anchor occurs exactly once) and formats with the same fields
            text = F.auto_count_prompt(verdict, starts).format(component="cpu", start="s1", after=2, lo=20.0, hi=50.0, down=30.0, first=5, every=3, far=150.0, above=80.0)
            assert ("you are NOT asked" in text) == verdict and ("--auto-starts" in text.replace("--auto-verdict", "")) == bool(starts) and "{" not in text
    for bad in ("5", "5,0", "0,3", "a,b", "5,3,1", "-5,3"):
        with pytest.raises(argparse.ArgumentTypeError):
            F.auto_starts_arg(bad)


def test_s_during_the_feedback_turn_ends_the_loop_and_the_operator_decides_the_return(tmp_path):
    store(tmp_path, kind="explore")
    term = Term(["cpu_fan", "g", "a", "5", "", "0"])

    def on_turn(n):  # turn 2 = the RESULT turn of the first trial: the arm is stationary, the keys are read
        if n == 2:
            term.pending = ["s"]
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()], "--level", "3", on_turn=on_turn, term=term)
    assert code == 0 and trial_dirs(run_dir) == ["trial_000"] and len(astra.turns) == 2
    assert sum("The arm stays where the trial ended" in a for a in term.asked) == 1  # asked again: the loop has ended
    end_row = next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")
    assert (end_row["end"], end_row["index"], end_row["of"]) == ("s during the feedback turns", 1, 5)
    assert post_record(run_dir)["kind"] == "result"  # the feedback turn itself is complete and stored


def test_a_motion_fault_ends_the_loop(tmp_path, monkeypatch):
    store(tmp_path, kind="explore")
    real = A.SimRobot.move_linear

    def stuck(self, *args, **kw):
        return None if kw.get("asynchronous") else real(self, *args, **kw)
    monkeypatch.setattr(A.SimRobot, "move_linear", stuck)
    monkeypatch.setattr(F, "MOVE_TIMEOUT_MARGIN_S", 0.05)
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "a", "3", "", "0"], [smv([0.0, 0.0, -0.02])], "--level", "3")
    rec, tdir = record(run_dir)
    assert code == 0 and trial_dirs(run_dir) == ["trial_000"] and rec["outcome"] == "motion_fault" and len(astra.turns) == 1
    assert not (tdir / F.POST_RECORD_NAME).exists() and sum("The arm stays where the trial ended" in a for a in term.asked) == 1
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the trial ended as motion_fault"


def test_the_auto_loop_is_for_level_3_and_0_cancels_it(tmp_path):
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path / "l2", ["cpu_fan", "g", "a", "0"], [], "--level", "2", "--knowledge-dir", str(tmp_path / "knowledge"))
    assert code == 0 and not astra.turns and any(s.startswith("[AUTO] refused, nothing moved: the auto loop is for level 3") for s in term.shown)
    code, sink, astra, term, run_dir = run(tmp_path / "l3", ["cpu_fan", "g", "a", "x", "0", "0"], [], "--level", "3", "--knowledge-dir", str(tmp_path / "knowledge"))
    assert code == 0 and not astra.turns and "[AUTO] cancelled, nothing moved." in term.shown
    assert "invalid choice: type the number of trials, or 0 to cancel" in term.shown and not (run_dir / "astra").exists()


# ---------------------------------------------------------------------------
# --decisions N, a trial with a budget of N decisions: after reply N has been carried out the trial ends where
# the gripper is, and that pose is judged and fed back like a declared DONE
# ---------------------------------------------------------------------------

LIMIT_LINE = ("DECISION LIMIT: this trial has 3 decisions. One reply is one decision; a SKILL call with several moves is one decision. After your third "
              "reply has been carried out the trial ends where the gripper is, and that pose is measured. Use the decisions to end as close to the goal "
              "pose as you can.")


def test_a_trial_with_a_decision_limit_ends_after_its_last_reply_and_is_judged_where_it_stopped(tmp_path):
    store(tmp_path, kind="explore")
    replies = [smv([-0.01, 0.0, 0.0]), smv([-0.01, 0.0, 0.0]), smv([0.0, 0.01, -0.03]), result_reply()]  # the third move ends at G; no DONE is sent
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--level", "3", "--decisions", "3")
    rec, _ = record(run_dir)
    first, post = astra.turns[0]["text"], astra.turns[3]
    assert code == 0 and len(astra.turns) == 4 and not astra.replies and LIMIT_LINE in first.split("\n")
    assert rec["outcome"] == "decision_limit" and rec["totals"]["decisions"] == 3 and rec["totals"]["moves_executed"] == 3
    assert rec["information"]["decision_limit"] == 3 and rec["final_in_region"] is True and rec["auto_success"] is True  # judged like a declared DONE
    assert rec["final_vs_G"]["dist_mm"] == pytest.approx(0.0, abs=1e-6)
    assert post["schema"] is F.RESULT_SCHEMA and "The trial has ended: outcome decision_limit." in post["text"]
    assert "You had 3 decisions and used 3." in post["text"] and "fewer is better" not in post["text"]
    assert post["text"].endswith("The purpose of a revision: that a fresh episode with the same 3 decisions ends closer to the goal pose.")
    assert "[ASTRA] decision limit: 3 decisions used; the trial ends where the gripper is." in term.shown
    assert any("3 decisions per trial" in a for a in term.asked)  # the menu title says so
    assert any("ended at the decision limit -> SUCCESS" in s for s in term.shown)


def test_a_done_before_the_limit_still_ends_the_trial_and_level_1_gets_the_line_without_the_skill_clause(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], [mv([-0.01, 0.0, 0.0]), end()], "--decisions", "3")
    rec, _ = record(run_dir)
    assert code == 0 and rec["outcome"] == "done" and rec["totals"]["decisions"] == 2
    line = next(x for x in astra.turns[0]["text"].split("\n") if x.startswith("DECISION LIMIT"))
    assert line == LIMIT_LINE.replace("; a SKILL call with several moves is one decision", "") and "SKILL" not in line


def test_without_a_decision_limit_nothing_about_one_is_sent_and_the_bounds_of_the_option(tmp_path, capsys):
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [smv(None, "DONE"), result_reply()], "--level", "3")
    rec, _ = record(run_dir)
    assert code == 0 and rec["information"]["decision_limit"] is None and "DECISION LIMIT" not in astra.turns[0]["text"]
    assert "You used 1 decisions; fewer is better." in astra.turns[1]["text"] and astra.turns[1]["text"].endswith("then that it needs fewer decisions; the aim is three.")
    for bad in ("0", "11"):
        code, sink, astra, term, run_dir = run(tmp_path / bad, [], [], "--decisions", bad)
        assert code == A.EXIT_REFUSED and "REFUSED: --decisions must be 1 to 10" in capsys.readouterr().err


def test_the_auto_loop_runs_level1_trials_with_the_reference_and_no_turn_after_a_trial(tmp_path):
    """Direct Control under the test protocol. Level 1 has no feedback turn; the loop's count is the verdict's."""
    ref = saved_g_folder(tmp_path)
    store(tmp_path)  # a library in the knowledge directory: level-1 trials do not use it, and the loop's end does not name it
    # trial 1 moves to G and declares DONE; in this sim the return does not move the TCP, so trial 2 begins at G and its DONE is a success too
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "a", "2", "0"], [mv(TO_G), end(), end()], "--auto-verdict", "--reference-dir", str(ref))
    recs = [record(run_dir, i) for i in range(2)]
    assert code == 0 and [r["level"] for r, _ in recs] == [1, 1] and [r["outcome"] for r, _ in recs] == ["done", "done"]
    assert [r["auto_success"] for r, _ in recs] == [True, True] and all(r["reference"]["dir"] == str(ref.resolve()) for r, _ in recs)
    assert len(astra.turns) == 3 and len(astra.threads) == 2 and not any((d / F.POST_RECORD_NAME).exists() for _, d in recs)
    assert [len(t["images"]) for t in astra.turns] == [6, 3, 6]  # the reference views at the first step of each trial
    end_event = next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")
    assert (end_event["end"], end_event["index"], end_event["successes"], end_event["library_version"]) == ("the number of trials was reached", 2, 2, None)
    assert any(x.startswith("[AUTO] ended after 2 of 2 trials") and x.endswith("the library is none.") for x in term.shown)
    assert "LIBRARY (version" not in astra.turns[0]["text"]
    assert not [a for a in term.asked if a.startswith("Approve this move")]  # as in the level-3 loop, no move is approved by the operator
    prompt = next(a for a in term.asked if a.startswith("[AUTO]"))
    assert prompt.startswith("[AUTO] level-1 trials of cpu_fan one after another") and "; then nothing is fed back to Astra (level 1), the arm returns to the start" in prompt
    assert "measured error goes to Astra" not in prompt and F.auto_count_prompt(False, None) == F.AUTO_COUNT_PROMPT


def test_the_auto_loop_goes_on_after_a_trial_that_ended_at_its_decision_limit(tmp_path):
    store(tmp_path, kind="explore")
    one = [smv([-0.01, 0.0, 0.0]), result_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "a", "2", "0"], [*one, *one], "--level", "3", "--decisions", "1")
    assert code == 0 and [record(run_dir, i)[0]["outcome"] for i in range(2)] == ["decision_limit"] * 2
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"



def test_a_target_below_the_trial_floor_is_a_floor_refusal_whatever_the_taught_volume_says(tmp_path):
    """A last descent that aims below G - 5 mm and also below the taught volume's lower floor is refused in the trial floor's words, so the
    trial does not store lessons and a library version."""
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)  # its floor (0.12) lies below the trial floor (G - 5 mm = 0.145)
    replies = [smv([0, 0, -0.07]), smv(None, "DEFER"), result_reply(revise=True)]  # 0.18 -> 0.11: below both floors
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "3")
    rec, _ = record(run_dir)
    post = post_record(run_dir)
    assert code == 0 and rec["bounds_base_m"]["volume"]["floor_z"] == 0.12 and rec["bounds_base_m"]["floor_z"] == pytest.approx(G[2] - 0.005)
    assert rec["steps"][0]["refused"] == F.REFUSALS["floor"] and len(astra.turns) == 3  # no library turn
    assert post["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)" and "revision" not in post
    assert K.current_library(tmp_path / "knowledge")["version"] == 1 and K.latest_lessons(tmp_path / "knowledge", "cpu_fan") in (None, [])


def test_a_frozen_auto_loop_with_both_options_runs_every_trial_and_writes_nothing(tmp_path):
    far_setup(tmp_path)
    files = lambda: {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "knowledge").rglob("*") if p.is_file()}  # noqa: E731
    before, n = files(), 7
    term = Term(["cpu_fan", "g", "a", str(n), "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply(revise=True)] * n, "--level", "3", "--freeze-knowledge",
                                           "--auto-verdict", "--auto-starts", "5,3", term=term)
    recs = [record(run_dir, i)[0] for i in range(n)]
    assert code == 0 and not astra.replies and F.VERDICT_PROMPT not in term.asked and files() == before
    assert [post_record(run_dir, i)["stored"] for i in range(n)] == ["not stored: the knowledge directory is frozen"] * n
    assert [r["start"]["start_id"].endswith("_far") for r in recs] == [False] * 5 + [True] * 2
    assert {r["information"]["library_version"] for r in recs} == {1} and all(r["information"]["frozen"] for r in recs)
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"


def test_auto_clearance_tells_every_trial_of_the_loop_another_height_and_the_programs_own_moves_keep_the_taught_one(tmp_path):
    """In the auto loop each trial is told the taught clearance height plus an offset drawn at random (here 10 mm
    down to 60 mm up). Astra reads the told height and the record holds both; the far starts stay 80 mm or more above the TAUGHT height."""
    far_setup(tmp_path)  # the taught clearance height is 0.09 m
    n = 8
    term = Term(["cpu_fan", "g", "a", str(n), "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * n, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-starts", "2,2", "--auto-clearance", "10,60", term=term)
    recs = [record(run_dir, i)[0] for i in range(n)]
    told = [r["bounds_base_m"]["clearance_z"] for r in recs]
    assert code == 0 and not astra.replies
    assert all(0.09 - 0.010 - 1e-9 <= z <= 0.09 + 0.060 + 1e-9 for z in told) and len({round(z, 7) for z in told}) == n  # a new draw for every trial
    for r, z in zip(recs, told):
        assert r["clearance_told"] == {"taught_id": "c001", "taught_z": 0.09, "offset_mm": pytest.approx(1000.0 * (z - 0.09)), "told_z": z}
    first_texts = [t["text"] for t in astra.turns if "CLEARANCE HEIGHT: z" in t["text"]]  # step 0 of each trial
    assert [x.split("\n")[1] for x in first_texts] == [F.CLEARANCE_HEIGHT_LINE.format(z=z) for z in told]
    far = [r["start_measured"]["tcp_pose"][2] for r in recs if r["start"]["start_id"].endswith("_far")]
    assert len(far) >= 3 and all(0.09 + 0.08 - 1e-6 <= z <= recs[0]["bounds_base_m"]["home_tcp"][2] + 1e-6 for z in far)  # drawn from the taught height
    j = journal(run_dir)
    assert [(e["taught_z"], e["told_z"], e["not_used"]) for e in j if e["event"] == "frontier_clearance_told"] == [(0.09, z, None) for z in told]
    assert next(e for e in j if e["event"] == "frontier_session")["auto_clearance"] == [10.0, 60.0]
    assert sum(x.startswith("[AUTO] clearance height told in this trial: z = ") for x in term.shown) == n


def test_auto_clearance_is_for_the_loop_only_and_without_the_option_nothing_changes(tmp_path):
    far_setup(tmp_path)
    # the option given: a loop of two trials, then one trial from the menu, which is told the taught height again
    term = Term(["cpu_fan", "g", "a", "2", "", "", "", "0"])  # ... the loop; "" = one trial; "" = back to the start after it; 0 = quit
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * 3, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-clearance", "10,60", term=term)
    recs = [record(run_dir, i)[0] for i in range(3)]
    assert code == 0 and not astra.replies, term.asked[-6:]
    assert ["clearance_told" in r for r in recs] == [True, True, False] and recs[2]["bounds_base_m"]["clearance_z"] == 0.09
    # no option: the loop tells the taught height, as before
    tmp2 = tmp_path / "plain"
    far_setup(tmp2)
    code, sink, astra, term, run_dir = run(tmp2, None, [smv(None, "DONE"), result_reply()] * 2, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           term=Term(["cpu_fan", "g", "a", "2", "", "0"]))
    recs = [record(run_dir, i)[0] for i in range(2)]
    assert code == 0 and [r["bounds_base_m"]["clearance_z"] for r in recs] == [0.09, 0.09] and not any("clearance_told" in r for r in recs)
    assert not [e for e in journal(run_dir) if e["event"] == "frontier_clearance_told"] and next(e for e in journal(run_dir) if e["event"] == "frontier_session")["auto_clearance"] is None


def test_auto_clearance_below_the_taught_height_the_return_lift_and_the_far_starts_still_use_the_taught_one(tmp_path):
    far_setup(tmp_path)
    n = 6
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * n, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-starts", "1,1", "--auto-clearance", "10,0", term=Term(["cpu_fan", "g", "a", str(n), "", "0"]))
    j = journal(run_dir)
    told = [record(run_dir, i)[0]["bounds_base_m"]["clearance_z"] for i in range(n)]
    assert code == 0 and all(0.08 - 1e-9 <= z < 0.09 for z in told)  # every trial is told a height BELOW the taught one
    lifts, far = [e for e in j if e["event"] == "frontier_return_lift"], [e for e in j if e["event"] == "frontier_auto_far_start"]
    assert lifts and {e["clearance_z"] for e in lifts} == {0.09} and len(far) == n - 1 and min(e["target_tcp"][2] for e in far) >= 0.09 + 0.08 - 1e-6


def test_auto_clearance_a_told_height_below_the_keep_out_floor_is_not_used_and_the_trial_is_told_the_taught_one(tmp_path):
    store(tmp_path, kind="explore")
    write_clearance(0.09)
    write_volume(outline_xy_m=[list(q) for q in BIG], keep_out={"outline_xy_m": [list(p) for p in BOARD], "floor_z": 0.085},
                 corners=[{"tcp_pose": vpose(x, y, z)} for z in (0.12, 0.40) for x, y in BIG])
    n = 12
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * n, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-clearance", "10,0", term=Term(["cpu_fan", "g", "a", str(n), "", "0"]))
    recs = [record(run_dir, i)[0] for i in range(n)]
    rows = [e for e in journal(run_dir) if e["event"] == "frontier_clearance_told"]
    assert code == 0 and len(rows) == n and any(e["not_used"] for e in rows) and any(not e["not_used"] for e in rows)  # draws on both sides of 0.085
    for r, e in zip(recs, rows):
        if e["not_used"]:
            assert e["told_z"] < 0.085 and r["bounds_base_m"]["clearance_z"] == 0.09 and "clearance_told" not in r and r["preamble"][1] == F.CLEARANCE_HEIGHT_LINE.format(z=0.09)
        else:
            assert r["bounds_base_m"]["clearance_z"] == e["told_z"] >= 0.085 and r["clearance_told"]["told_z"] == e["told_z"]
    assert any(x.startswith("[AUTO] the clearance height ") and "is not used" in x for x in term.shown)


@pytest.mark.parametrize("text", ["10", "10,60,5", "-10,60", "a,b", "10,-1", "nan,5", "5,inf"])
def test_auto_clearance_takes_two_numbers_of_mm_that_are_not_negative(text):
    assert F.auto_clearance_arg("10,60") == (10.0, 60.0) and F.auto_clearance_arg("0,0") == (0.0, 0.0)
    with pytest.raises(argparse.ArgumentTypeError):
        F.auto_clearance_arg(text)


def test_a_skill_move_below_the_trial_floor_in_a_taught_volume_is_a_floor_refusal_too(tmp_path):
    """Trial 018's refused move was a move of a SKILL call: its refusal text carries the move's number in front."""
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)
    replies = [call("down", {"mm": 70.0}), smv(None, "DEFER"), result_reply(revise=True)]  # 0.18 -> 0.11: below both floors
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "", "0"], replies, "--level", "3")  # one more Enter than a MOVE
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["skill"]["refused"] == "move 1: " + F.REFUSALS["floor"] and len(astra.turns) == 3  # no library turn
    assert post_record(run_dir)["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)"
    assert K.current_library(tmp_path / "knowledge")["version"] == 1 and K.latest_lessons(tmp_path / "knowledge", "cpu_fan") in (None, [])


def test_level2_in_a_taught_volume_stores_no_revision_after_a_target_below_the_trial_floor(tmp_path):
    store(tmp_path)
    write_volume(keep_out=None)
    replies = [smv([0.0, 0.0, -0.07]), smv(None, "DONE"), reflect(revise=True), lib_reply("revised notes")]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--level", "2")
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["refused"] == F.REFUSALS["floor"]
    assert post_record(run_dir)["stored"] == "not stored: the trial had a floor refusal (the trial floor is derived from G)"
    assert K.current_library(tmp_path / "knowledge")["version"] == 1


# ---------------------------------------------------------------------------
# --no-g, trials without a taught G (the formal test): the taught volume's floor is the only floor,
# nothing is measured against a goal, the operator alone rates the trial; a G taught in the launch is kept for a measurement afterwards
# ---------------------------------------------------------------------------


def test_own_floor_makes_the_volumes_floor_a_trial_floor_refusal_and_then_done_goes_by_the_kind():
    vol = {**VOL, "keep_out": None}
    tcp = vpose(-0.10, -0.45, 0.20)
    env = dict(floor_z=vol["floor_z"], ceiling_z=vol["ceiling_z"], home_xy=HOME_POSE[:2], home_tcp=HOME_POSE, volume=vol)
    low = mv([0.0, 0.0, -0.09])  # 0.11, below the volume's floor (0.12)
    assert F.check_move(low, tcp, **env)[1] == F.VOLUME_REFUSAL.format(rule=F.VOLUME_RULES["floor"])  # explore, as before: the volume's words
    assert F.check_move(low, tcp, **env, own_floor=True)[1] == F.REFUSALS["floor"]  # a --no-g trial: the trial floor's words
    assert F.check_move(mv([0.0, 0.0, -0.07]), tcp, **env, own_floor=True)[1] is None
    assert F.then_done({"then_done": True}, True) and not F.then_done({"then_done": True}, False) and not F.then_done({"then_done": False}, True)


def test_no_g_a_trial_runs_on_the_volumes_floor_ends_by_then_done_and_only_the_operator_rates_it(tmp_path):
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)  # floor 0.12, ceiling 0.40; HOME (z 0.30), where the trial starts, lies inside
    # 0.30 -> 0.20; then 0.10 would be below the floor: refused; then 0.15 and DONE with the move
    replies = [smv([0.0, 0.0, -0.10]), smv([0.0, 0.0, -0.10]), smv([0.0, 0.0, -0.05]) | {"then_done": True}]
    term = Term(["cpu_fan", "a", "1", "0"], verdicts=["1"])
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "3", "--decisions", "3", "--no-g", term=term)
    rec, tdir = record(run_dir)
    b, first = rec["bounds_base_m"], astra.turns[0]["text"]
    assert code == 0 and not astra.replies and len(astra.turns) == 3  # no RESULT turn: there is no result to feed back
    assert rec["G_evaluator_only"] is None and rec["information"]["no_g"] is True and "final_vs_G" not in rec and "start_vs_G" not in rec
    assert b["floor_z"] == 0.12 and b["own_floor"] is True and b["floor_rule"] == F.REFUSALS["floor"] and b["volume"]["floor_z"] == 0.12
    assert rec["steps"][1]["refused"] == F.REFUSALS["floor"] and "refused" not in rec["steps"][0]
    assert rec["outcome"] == "done" and rec["ended_by_then_done"] is True and rec["totals"]["decisions"] == 3
    assert rec["final_measured"]["tcp_pose"][2] == pytest.approx(HOME_Z - 0.15) and rec["auto_success"] is None and "final_in_region" not in rec
    row = json.loads((tdir / F.VERDICT_NAME).read_text())
    assert (row["verdict"], row["auto_success"], row["input_closed"]) == ("success", None, False) and "by" not in row
    post = post_record(run_dir)
    assert post["stored"] == "nothing: no G in this launch (--no-g), no result is fed back" and post["turns"] == []
    assert any("no G in this launch (--no-g)" in s and "declared DONE" in s for s in term.shown)
    assert "TAUGHT VOLUME" in first and LIMIT_LINE in first.split("\n")
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_session")["no_g"] is True and any("NO G" in a for a in term.asked)


def test_no_g_the_decision_limit_ends_the_trial_and_the_auto_loop_counts_the_operators_verdicts(tmp_path):
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)
    term = Term(["cpu_fan", "g", "a", "2", "0"], verdicts=["1", "2"])  # g only gives the joystick start START here (a return to HOME ends above this volume's roof)
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv([0.0, 0.0, -0.02])] * 2, "--level", "3", "--decisions", "1", "--no-g", term=term)
    assert code == 0 and not astra.replies and [record(run_dir, i)[0]["outcome"] for i in range(2)] == ["decision_limit"] * 2
    assert [json.loads((record(run_dir, i)[1] / F.VERDICT_NAME).read_text())["verdict"] for i in range(2)] == ["success", "failure"]
    assert "[ASTRA] decision limit: 1 decisions used; the trial ends where the gripper is." in term.shown
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"
    assert any(s.startswith("[AUTO] ended after 2 of 2 trials (1 successes by your verdict") for s in term.shown)  # the loop counted the operator's verdicts
    assert "nothing is measured or fed back to Astra (--no-g: no G)" in next(a for a in term.asked if a.startswith("[AUTO] level-3 trials"))


def test_no_g_a_g_taught_in_the_launch_is_stored_and_no_trial_uses_it(tmp_path):
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)
    term = Term(["cpu_fan", "g", "a", "1", "0"], verdicts=["", "7", "2"])  # G at z 0.15 is taught, the start is START (z 0.18); Enter and 7 are not taken
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv([0.0, 0.0, -0.05]) | {"then_done": True}], "--level", "3", "--no-g", term=term)
    rec, tdir = record(run_dir)
    assert code == 0 and rec["G_evaluator_only"] is None and "final_vs_G" not in rec and rec["bounds_base_m"]["floor_z"] == 0.12
    assert "refused" not in rec["steps"][0] and rec["final_measured"]["tcp_pose"][2] == pytest.approx(START[2] - 0.05)  # 0.13: below G - 5 mm, above the volume's floor
    assert json.loads((tdir / F.VERDICT_NAME).read_text())["verdict"] == "failure" and term.asked.count(F.VERDICT_PROMPT) == 3  # a verdict is needed
    assert term.shown.count("a verdict is needed: press 1 (success) or 2 (failure)") == 2 and F.NO_G_VERDICT + F.NO_G_VERDICT_LOOP in term.shown
    assert any(run_dir.rglob("golden.json"))  # the taught G and its views are there for a measurement afterwards


def test_no_g_needs_the_taught_volume_and_cannot_go_with_a_program_verdict(tmp_path, capsys):
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "", "0"], [], "--level", "3", "--no-g")
    assert code == 0 and astra.threads == [] and moves_in_trial(sink["robot"]) == [] and F.NO_G_NEEDS_VOLUME in term.shown
    for name, extra in (("verdict", ("--auto-verdict",)), ("scored", ("--scored", "--placement-id", "p1"))):
        code = run(tmp_path / name, [], [], "--no-g", *extra)[0]
        assert code == A.EXIT_REFUSED and "REFUSED: --no-g has no program verdict" in capsys.readouterr().err


def test_no_g_the_texts_and_images_of_a_trial_are_those_of_the_same_trial_with_g(tmp_path):
    """What Astra gets must not depend on whether a G is there: the same script with and without --no-g."""
    turns = {}
    for name, extra in (("with_g", ()), ("no_g", ("--no-g",))):
        tmp = tmp_path / name
        tmp.mkdir()
        store(tmp, kind="explore")
        write_volume(keep_out=None)
        term = Term(["cpu_fan", "g", "a", "1", "0"], verdicts=["1"])
        replies = [smv([0.0, 0.0, -0.01]), smv([0.0, 0.0, -0.01]) | {"then_done": True}, result_reply()]
        code, sink, astra, term, run_dir = run(tmp, None, replies, "--level", "3", "--decisions", "3", *extra, term=term)
        assert code == 0
        turns[name] = [(t["text"].replace(str(tmp), "TMP"), len(t["images"]), t["schema"]) for t in astra.turns[:2]]
        assert len(astra.turns) == (3 if name == "with_g" else 2)  # only the RESULT turn is missing without G
    assert turns["with_g"] == turns["no_g"]


def test_no_g_a_skill_move_below_the_volumes_floor_is_refused_in_the_trial_floors_words_and_then_done_follows_a_skill(tmp_path):
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)
    term = Term(["cpu_fan", "g", "a", "1", "0"], verdicts=["2"])  # the start is START (z 0.18); the volume's floor is 0.12
    replies = [call("down", {"mm": 70.0}), call("down", {"mm": 20.0}) | {"then_done": True}]  # the skill makes two moves of mm each: 0.11 is refused; then 0.16, 0.14 and DONE with the call
    code, sink, astra, term, run_dir = run(tmp_path, None, replies, "--level", "3", "--no-g", term=term)
    rec, _ = record(run_dir)
    assert code == 0 and rec["steps"][0]["skill"]["refused"] == "move 1: " + F.REFUSALS["floor"] and rec["steps"][0]["skill"]["executed"] == 0
    assert rec["outcome"] == "done" and rec["ended_by_then_done"] is True and rec["final_measured"]["tcp_pose"][2] == pytest.approx(START[2] - 0.04)


def test_no_g_s_at_the_verdict_prompt_ends_the_auto_loop_after_that_trial_and_r_is_refused(tmp_path):
    store(tmp_path, kind="explore")
    write_volume(keep_out=None)
    term = Term(["cpu_fan", "g", "r", "a", "3", "", "0"], verdicts=["s", "1"])  # "" = the operator's answer to the return question after the loop
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv([0.0, 0.0, -0.02])] * 3, "--level", "3", "--decisions", "1", "--no-g", term=term)
    rec, tdir = record(run_dir)
    assert code == 0 and len(astra.replies) == 2 and not (tdir.parent / "trial_001").exists()  # one trial ran, two replies were never asked for
    assert json.loads((tdir / F.VERDICT_NAME).read_text())["verdict"] == "success" and F.NO_G_LOOP_ENDS in term.shown
    assert next(e for e in journal(run_dir) if e["event"] == "frontier_auto_end")["end"] == "s at the verdict prompt"
    assert not any(x.startswith("[AUTO] returning to the trial start") for x in term.shown)  # no return by the loop: the operator decides it
    assert F.NO_G_NO_REGION in term.shown and not sim_dir().exists()


# The loop's starts are HOME and fixed points in a fixed order, and the told clearance heights
# are a fixed list, so every board, component and compared condition runs under the same conditions.
FIXED_POINTS = "0.05,-0.60,0.30;-0.25,-0.30,0.28"  # two points inside BIG, 190 and 210 mm above far_setup's clearance height
FIXED_OFFSETS = [21.0, -10.0, 52.0, 6.0, 37.0, -2.0, 60.0, 13.0, 44.0, 29.0]


def test_fixed_starts_and_offsets_every_loop_runs_from_home_then_the_given_points_under_the_listed_heights(tmp_path, monkeypatch):
    from test_frontier_then_vla import PoseCodedSim  # the joints carry the pose: every return goes to the start it belongs to, as on the real arm
    monkeypatch.setattr(A, "SimRobot", PoseCodedSim)
    far_setup(tmp_path)  # the taught clearance height is 0.09 m
    n = 10
    term = Term(["cpu_fan", "g", "a", str(n), "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * n, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-starts", "4,3", "--auto-start-points", FIXED_POINTS, "--auto-clearance-offsets",
                                           ",".join(str(v) for v in FIXED_OFFSETS), term=term, poses=(G, "home_and_save"))  # L34 after G: the start is HOME
    recs = [record(run_dir, i)[0] for i in range(n)]
    assert code == 0 and not astra.replies
    ids, poses = [r["start"]["start_id"] for r in recs], [r["start_measured"]["tcp_pose"] for r in recs]
    home = recs[0]["bounds_base_m"]["home_tcp"]
    assert len(set(ids[:4])) == 1 and len(set(ids[4:7])) == 1 and len(set(ids[7:])) == 1 and len(set(ids)) == 3  # trials 1-4, 5-7, 8-10
    assert ids[4].endswith("_far") and ids[7].endswith("_far")
    where = [home[:3]] * 4 + [[0.05, -0.60, 0.30]] * 3 + [[-0.25, -0.30, 0.28]] * 3  # all ten trials: HOME four times, then each point three times
    for i in range(n):  # at the place, with the orientation of the loop's first start
        assert np.allclose(poses[i][:3], where[i], atol=1e-6), i
        assert np.allclose(pose6_to_matrix(poses[i])[:3, :3], pose6_to_matrix(poses[0])[:3, :3], atol=1e-9), i
    assert [r["clearance_told"]["offset_mm"] for r in recs] == pytest.approx(FIXED_OFFSETS)
    assert [r["bounds_base_m"]["clearance_z"] for r in recs] == pytest.approx([0.09 + v / 1000.0 for v in FIXED_OFFSETS])
    j = journal(run_dir)
    far = [e for e in j if e["event"] == "frontier_auto_far_start"]
    assert [(e["fixed_point"], e["arrived"]) for e in far] == [(1, True), (2, True)]
    assert [e["target_tcp"][:3] for e in far] == [pytest.approx([0.05, -0.60, 0.30]), pytest.approx([-0.25, -0.30, 0.28])]
    row = next(e for e in j if e["event"] == "frontier_session")
    assert row["auto_start_points"] == [[0.05, -0.60, 0.30], [-0.25, -0.30, 0.28]] and row["auto_clearance_offsets"] == FIXED_OFFSETS and row["auto_clearance"] is None
    prompt = next(a for a in term.asked if a.startswith("[AUTO]"))
    assert f"--auto-starts with --auto-start-points: the first 4 trials start from {ids[0]} (HOME)" in prompt and "a random point" not in prompt
    assert "(0.050, -0.600, 0.300); (-0.250, -0.300, 0.280)" in prompt
    assert sum(x.startswith("[AUTO] --auto-start-points: the start moves to fixed start ") for x in term.shown) == 2
    for d in (run_dir / "experiment_a" / "starts").glob("start_*_far.json"):
        assert json.loads(d.read_text())["source"].startswith("auto loop (--auto-start-points): fixed start ")
    assert next(e for e in j if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"


def test_fixed_starts_the_loop_is_refused_when_it_does_not_begin_at_home(tmp_path):
    far_setup(tmp_path)
    term = Term(["cpu_fan", "g", "a", "0"])  # g gives the joystick start START, 30 mm above G: not HOME
    code, sink, astra, term, run_dir = run(tmp_path, None, [], "--level", "3", "--freeze-knowledge", "--auto-verdict", "--auto-starts", "4,3",
                                           "--auto-start-points", FIXED_POINTS, term=term)
    assert code == 0 and astra.turns == [] and not (run_dir / "astra" / "adhoc" / "cpu_fan").exists()
    refused = [x for x in term.shown if x.startswith("[AUTO] refused, nothing moved")]
    assert len(refused) == 1 and "with --auto-start-points the loop begins at HOME" in refused[0] and "(2, then L34)" in refused[0]
    assert not any(a.startswith("[AUTO]") for a in term.asked)  # the number of trials is not asked


@pytest.mark.parametrize("points, why", [("0.50,-0.60,0.30", "cannot be used: "), ("0.05,-0.60,0.05", "it lies below the clearance height c001")])
def test_fixed_starts_a_point_that_cannot_be_used_ends_the_loop_and_nothing_moves_to_it(tmp_path, monkeypatch, points, why):
    monkeypatch.setattr(A, "SimRobot", HomingSimRobot)
    far_setup(tmp_path)
    term = Term(["cpu_fan", "g", "a", "6", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * 2, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-starts", "2,2", "--auto-start-points", points, term=term, poses=(G, "home_and_save"))
    j = journal(run_dir)
    end_row = next(e for e in j if e["event"] == "frontier_auto_end")
    assert code == 0 and end_row["index"] == 2 and end_row["shifts"] == 0 and end_row["end"].startswith("no new start: fixed start 1 of 1 at (") and why in end_row["end"]
    assert not [e for e in j if e["event"] == "frontier_auto_far_start"] and not list((run_dir / "experiment_a" / "starts").glob("start_*_far.json"))
    assert any(x.startswith("[AUTO] --auto-start-points: nothing moved, fixed start 1 of 1") for x in term.shown)


def test_fixed_offsets_begin_again_after_the_last_and_need_no_other_option(tmp_path):
    far_setup(tmp_path)
    term = Term(["cpu_fan", "g", "a", "3", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [smv(None, "DONE"), result_reply()] * 3, "--level", "3", "--freeze-knowledge", "--auto-verdict",
                                           "--auto-clearance-offsets", "5,-5", term=term)
    recs = [record(run_dir, i)[0] for i in range(3)]
    assert code == 0 and [r["clearance_told"]["offset_mm"] for r in recs] == pytest.approx([5.0, -5.0, 5.0])
    assert len({r["start"]["start_id"] for r in recs}) <= 2 and not [e for e in journal(run_dir) if e["event"] == "frontier_auto_far_start"]


def test_fixed_starts_and_offsets_the_options_are_checked(tmp_path, capsys):
    assert F.auto_points_arg("0.112,-0.650,0.285;-0.319,-0.378,0.269") == ((0.112, -0.65, 0.285), (-0.319, -0.378, 0.269))
    assert F.auto_offsets_arg("21,-10,52") == (21.0, -10.0, 52.0)
    for bad in ("", "1,2", "a,b,c", "1,2,3;4,5", "nan,0,0", "1,2,3;", "0,0,inf"):
        with pytest.raises(argparse.ArgumentTypeError):
            F.auto_points_arg(bad)
    for bad in ("", "a", "1,,2", "inf", "5;6"):
        with pytest.raises(argparse.ArgumentTypeError):
            F.auto_offsets_arg(bad)
    store(tmp_path, kind="explore")
    code, sink, astra, term, run_dir = run(tmp_path, ["0"], [], "--level", "3", "--auto-start-points", FIXED_POINTS)
    assert code == A.EXIT_REFUSED and sink == {} and "--auto-start-points gives the starts that --auto-starts" in capsys.readouterr().err
    code, sink, astra, term, run_dir = run(tmp_path, ["0"], [], "--level", "3", "--auto-clearance", "10,60", "--auto-clearance-offsets", "5,6")
    assert code == A.EXIT_REFUSED and sink == {} and "use one" in capsys.readouterr().err
    text = F.auto_count_prompt(True, (4, 3), False, True).format(component="cpu", start="s1", after=2, lo=20.0, hi=50.0, down=30.0, first=4, every=3, far=150.0,
                                                               above=80.0, points="(0.1, 0.2, 0.3)")
    assert "--auto-start-points" in text and "{" not in text and F.auto_count_prompt(True, (4, 3)) == F.auto_count_prompt(True, (4, 3), False, False)


# ---------------------------------------------------------------------------
# --decision-moves K, level 1: one MOVE reply carries a list of moves, run as a SKILL call's moves are
# ---------------------------------------------------------------------------


def mvs(*moves, then_done=None, reason="step"):
    return {"decision": "MOVE", "moves": [{"translation_m": list(t), "rotation_rotvec_rad": [0.0, 0.0, 0.0]} for t in moves], "then_done": then_done, "reason": reason}


def mend(decision="DONE"):
    return {"decision": decision, "moves": None, "then_done": None, "reason": "end"}


def test_a_level_1_move_list_runs_in_one_decision_is_fed_back_like_a_skill_call_and_counts_one_decision(tmp_path):
    replies = [mvs([-0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]), mvs([0.0, 0.01, -0.03])]  # two decisions, three moves, the last ends at G; no DONE
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--decisions", "2", "--decision-moves", "3")
    rec, _ = record(run_dir)
    assert code == 0 and not astra.replies and len(astra.turns) == 2 and rec["level"] == 1 and rec["information"]["library_version"] is None
    assert astra.instructions == [F.moves_instructions(3)] and rec["instructions"] == F.moves_instructions(3) != F.INSTRUCTIONS
    assert F.moves_instructions(3).startswith(F.TRIAL_INTERFACE + "\n\n") and "a list of 1 to 3 moves" in F.moves_instructions(3)
    assert [t["schema"] for t in astra.turns] == [F.moves_schema(3)] * 2 and astra.turns[0]["schema"]["properties"]["moves"]["anyOf"][0]["maxItems"] == 3
    line = next(x for x in astra.turns[0]["text"].split("\n") if x.startswith("DECISION LIMIT"))
    assert line == ("DECISION LIMIT: this trial has 2 decisions. One reply is one decision; a MOVE with several moves is one decision. After your second "
                    "reply has been carried out the trial ends where the gripper is, and that pose is measured. Use the decisions to end as close to "
                    "the goal pose as you can.")
    poses = moves_in_trial(sink["robot"])
    assert len(poses) == 3 and np.allclose(poses[0][:3], np.add(START[:3], [-0.01, 0.0, 0.0])) and np.allclose(poses[1][:3], np.add(START[:3], [-0.02, 0.0, 0.0]))
    assert np.allclose(poses[2][:3], G[:3])
    blk = rec["steps"][0]["moves"]
    assert (blk["to_run"], blk["executed"], blk["operator"]) == (2, 2, "a") and [it["observation_id"] for it in blk["moves"]] == ["obs00.1", "obs00.2"]
    assert "refused" not in blk and "skill" not in rec["steps"][0] and rec["steps"][1]["moves"]["operator"] == "auto"
    fb = feedback_of(astra.turns[1])["previous_move"]
    assert fb["observation_id"] == "obs00" and fb["executed"] == 2 and fb["requested_moves"] == replies[0]["moves"] and "requested" not in fb
    assert np.allclose(fb["measured_total_displacement"]["translation_m"], [-0.02, 0.0, 0.0], atol=1e-6)
    t = rec["totals"]
    assert (t["decisions"], t["moves_requested"], t["moves_executed"], t["moves_refused"], t["skill_calls"], t["budget_used"]) == (2, 2, 3, 0, 0, 3)
    assert rec["outcome"] == "decision_limit" and rec["information"]["decision_limit"] == 2 and rec["information"]["decision_moves"] == 3
    assert rec["final_vs_G"]["dist_mm"] == pytest.approx(0.0, abs=1e-6) and rec["auto_success"] is True
    assert any("level 1 | 2 decisions per trial | up to 3 moves per decision | " in a for a in term.asked)
    assert any(a.startswith("Approve these moves") for a in term.asked) and not any(a.startswith("Approve this move") for a in term.asked)
    session = next(e for e in journal(run_dir) if e["event"] == "frontier_session")
    assert session["decision_moves"] == 3 and session["moves_instructions"] == F.moves_instructions(3) and session["moves_schema"] == F.moves_schema(3)


def test_a_refused_move_ends_the_list_and_then_done_needs_every_move_of_the_reply(tmp_path):
    replies = [mvs([-0.01, 0.0, 0.0], [0.0, 0.0, 0.5], [-0.01, 0.0, 0.0], then_done=True),  # the second move is over the 300 mm limit
               mvs([-0.01, 0.01, -0.03], then_done=True)]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--decision-moves", "3")
    rec, _ = record(run_dir)
    blk = rec["steps"][0]["moves"]
    why = "move 2: translation 500.0 mm exceeds the 300 mm per-move limit"
    assert code == 0 and len(moves_in_trial(sink["robot"])) == 2 and (blk["to_run"], blk["executed"], len(blk["moves"]), blk["refused"]) == (3, 1, 2, why)
    assert "then_done" not in rec["steps"][0] and "    move 2 REFUSED, the list ends (counts as a move): translation 500.0 mm exceeds the 300 mm per-move limit" in term.shown
    fb = feedback_of(astra.turns[1])["previous_move"]
    assert fb["refused"] == why and fb["executed"] == 1 and len(fb["requested_moves"]) == 3
    assert rec["outcome"] == "done" and rec["ended_by_then_done"] is True and rec["steps"][1]["then_done"] is True and len(astra.turns) == 2
    t = rec["totals"]
    assert (t["decisions"], t["moves_executed"], t["moves_refused"], t["budget_used"]) == (2, 2, 1, 3) and rec["information"]["decision_limit"] is None
    assert "DECISION LIMIT" not in astra.turns[0]["text"] and rec["final_vs_G"]["dist_mm"] == pytest.approx(0.0, abs=1e-6)


def test_a_list_of_the_wrong_shape_moves_nothing_costs_one_move_and_is_told(tmp_path):
    four = mvs(*[[-0.001, 0.0, 0.0]] * 4)
    replies = [four, {**mend("MOVE")}, mvs(), mend()]  # four moves where three are allowed, no list, an empty list, then DONE
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], replies, "--decision-moves", "3")
    rec, _ = record(run_dir)
    bad = "moves must be a list of 1 to 3 moves, each with translation_m [3] and rotation_rotvec_rad [3] as finite numbers"
    assert code == 0 and moves_in_trial(sink["robot"]) == [] and rec["outcome"] == "done" and rec["totals"]["budget_used"] == 3
    assert [feedback_of(t)["previous_move"] for t in astra.turns[1:]] == [{"observation_id": f"obs0{i}", "error": bad} for i in range(3)]
    assert [s["moves"]["error"] for s in rec["steps"][:3]] == [bad] * 3 and not [a for a in term.asked if a.startswith("Approve")]
    ok = {"translation_m": [0.0, 0.0, 0.01], "rotation_rotvec_rad": [0.0, 0.0, 0.0]}
    assert F.moves_problem([ok], 3) is None and F.moves_problem([ok] * 3, 3) is None and F.moves_problem([ok] * 3, 2) == bad.replace("1 to 3", "1 to 2")
    for wrong in (None, [], "x", [None], [{**ok, "extra": 1}], [{"translation_m": [0.0, 0.0]}], [{**ok, "translation_m": [0.0, 0.0, float("nan")]}],
                  [{**ok, "rotation_rotvec_rad": [0.0, True, 0.0]}], [{**ok, "translation_m": (0.0, 0.0, 0.0)}]):
        assert F.moves_problem(wrong, 3) == bad


def test_decision_moves_is_for_level_1_only_and_without_it_level_1_is_what_it_was(tmp_path, capsys):
    for extra in (("--decision-moves", "1"), ("--decision-moves", "7"), ("--level", "3", "--decision-moves", "3"), ("--level", "2", "--decision-moves", "3")):
        code, sink, astra, term, run_dir = run(tmp_path / "_".join(extra).replace("-", ""), [], [], *extra)
        assert code == A.EXIT_REFUSED and sink == {} and "REFUSED: --decision-moves is for --level 1 and must be 2 to 6" in capsys.readouterr().err
    code, sink, astra, term, run_dir = run(tmp_path / "plain", ["cpu_fan", "g", "", "", "", "0"], [mv(TO_G), end()], "--decisions", "3")
    rec, _ = record(run_dir)
    assert code == 0 and astra.instructions == [F.INSTRUCTIONS] and all(t["schema"] is F.SCHEMA for t in astra.turns)
    assert "decision_moves" not in rec["information"] and "moves" not in rec["steps"][0] and rec["steps"][0]["reply"]["translation_m"] == TO_G
    assert "decision_moves" not in next(e for e in journal(run_dir) if e["event"] == "frontier_session")
    assert not any("moves per decision" in a for a in term.asked) and "a MOVE with several moves" not in astra.turns[0]["text"]
    import hashlib
    assert hashlib.sha256(F.INSTRUCTIONS.encode()).hexdigest() == F.scored_texts()["instructions"]


def test_the_auto_loop_runs_direct_control_with_three_decisions_of_up_to_three_moves_and_the_reference(tmp_path):
    """Direct Control with the reference images, three decisions, up to three moves per decision, under the test protocol."""
    ref = saved_g_folder(tmp_path)
    replies = [mvs([-0.01, 0.0, 0.0], [-0.01, 0.01, 0.0], [0.0, 0.0, -0.03], then_done=True), mend()]  # trial 2 begins at G in this sim
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "a", "2", "0"], replies, "--auto-verdict", "--reference-dir", str(ref),
                                           "--decisions", "3", "--decision-moves", "3")
    recs = [record(run_dir, i)[0] for i in range(2)]
    assert code == 0 and [r["outcome"] for r in recs] == ["done", "done"] and [r["auto_success"] for r in recs] == [True, True]
    assert [r["totals"]["decisions"] for r in recs] == [1, 1] and recs[0]["totals"]["moves_executed"] == 3 and recs[0]["ended_by_then_done"] is True
    assert all(r["reference"]["dir"] == str(ref.resolve()) and r["information"]["decision_moves"] == 3 for r in recs)
    assert [len(t["images"]) for t in astra.turns] == [6, 6] and not [a for a in term.asked if a.startswith("Approve")]


def test_after_the_level_is_changed_in_the_menu_a_library_trial_is_what_it_was(tmp_path):
    """The list of moves belongs to a trial without a library, not to the launch."""
    store(tmp_path, kind="explore")
    replies = [smv([-0.01, 0.0, 0.0]), smv(None, "DONE"), result_reply()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "l", "3", "", "a", "", "0"], replies, "--decision-moves", "3", "--decisions", "3")
    rec, _ = record(run_dir)
    assert code == 0 and rec["level"] == 3 and rec["outcome"] == "done" and len(moves_in_trial(sink["robot"])) == 1
    assert astra.turns[0]["schema"] is F.SKILL_SCHEMA and "moves" not in rec["steps"][0] and "decision_moves" not in rec["information"]
    assert next(x for x in astra.turns[0]["text"].split("\n") if x.startswith("DECISION LIMIT")) == LIMIT_LINE
    assert rec["instructions"] != F.moves_instructions(3) and "a list of 1 to 3 moves" not in rec["instructions"]
    headers = [a for a in term.asked if "decisions per trial" in a]
    assert "level 1 | 3 decisions per trial | up to 3 moves per decision | " in headers[0] and "moves per decision" not in headers[-1] and "level 3 | " in headers[-1]


def test_each_move_of_a_list_is_checked_from_the_pose_measured_after_the_one_before(tmp_path):
    """START is 30 mm above G and the floor 5 mm below G. Move 1 goes 30 mm down. Move 2, 6 mm down, passes from START and is below the floor from G."""
    replies = [mvs([0.0, 0.0, -0.03], [0.0, 0.0, -0.006], [0.0, 0.0, 0.001]), mend()]
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "a", "", "0"], replies, "--decision-moves", "3")
    rec, _ = record(run_dir)
    blk = rec["steps"][0]["moves"]
    assert code == 0 and blk["executed"] == 1 and blk["refused"] == "move 2: " + F.REFUSALS["floor"] and len(moves_in_trial(sink["robot"])) == 1
    assert rec["budget_used"] == 2 and blk["moves"][1]["measured"]["tcp_pose"][2] == pytest.approx(START[2] - 0.03, abs=1e-6)


def test_the_budget_the_operator_and_the_stop_key_end_a_list_as_they_end_a_skill_call(tmp_path):
    three = mvs([-0.002, 0.0, 0.0], [-0.002, 0.0, 0.0], [-0.002, 0.0, 0.0], then_done=True)
    code, sink, astra, term, run_dir = run(tmp_path / "budget", ["cpu_fan", "g", "", "a", "", "0"], [three], "--decision-moves", "3", "--budget", "2")
    rec, _ = record(run_dir)
    blk = rec["steps"][0]["moves"]
    assert rec["outcome"] == "budget_exhausted" and (blk["to_run"], blk["executed"]) == (2, 2) and len(moves_in_trial(sink["robot"])) == 2 and "then_done" not in rec["steps"][0]
    for answer, outcome, want in (("n", "operator_veto", 0), ("q", "operator_abort", A.EXIT_HALT)):
        code, sink, astra, term, run_dir = run(tmp_path / answer, ["cpu_fan", "g", "", answer, "", "0"], [three], "--decision-moves", "3")
        rec, _ = record(run_dir)
        assert code == want and rec["outcome"] == outcome and moves_in_trial(sink["robot"]) == [] and rec["steps"][0]["moves"]["executed"] == 0
    box = {}
    term = box["term"] = Term(["cpu_fan", "g", "", "", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path / "s", None, [three], "--decision-moves", "3", on_call=key_during_moves(box, "s"), term=term)
    rec, _ = record(run_dir)
    blk = rec["steps"][0]["moves"]
    assert rec["outcome"] == "operator_stop" and len(moves_in_trial(sink["robot"])) == 1 and (blk["executed"], len(blk["moves"])) == (1, 1)
