"""Astra, then the VLA, in one program: the REAL new entry over the unchanged frontier_approach, experiment_a_near and experiment A,
the real donor modules, inert robot / cameras / policy and a scripted Astra. No network, GPU, socket or device."""
from __future__ import annotations

import json

import numpy as np
import pytest

from frontier_disassembly import experiment_a as A
from frontier_disassembly import experiment_a_near as N
from frontier_disassembly import frontier_approach as F
from frontier_disassembly import frontier_then_vla as V
from frontier_disassembly import golden_pose as GP
import test_frontier_approach as T
from test_experiment_a import events, rows
from test_frontier_approach import donor_root_default, isolate_donor_imports, no_taught_regions, vertical_sim_home  # noqa: F401 - autouse fixtures

pytestmark = T.pytestmark
G, START = T.G, T.START
ABOVE = [0.0, 0.0, 0.010]  # where the scripted Astra stops: 10 mm straight above G (outside cpu_fan's region, whose z range is 0)
SCRIPT = ["cpu_fan", "g", "", "", "", "0"]  # component; teach G, then the start; Enter = the trial; Enter = approve the move; Enter = return; exit
PROMPTS = {c: v["approach_prompt"] for c, v in json.loads(V.DEFAULT_PROMPT_CONFIG.read_text())["components"].items()}


def to_above(offset=ABOVE):
    """Astra's one decision: from START to G + offset (base frame)."""
    return T.mv(np.subtract(np.add(G[:3], offset), START[:3]).tolist())


def vla_stops_at(sink, poses):
    """Robot on_call hook: the first joint command of each VLA part puts the sim TCP where that part will stop (experiment_a_near's tests)."""
    state = {"armed": True}

    def hook(name, kw):
        if name == "move_joints":  # HOME / the return to the start: the next VLA part is a new one
            state["armed"] = True
        elif name == "command_joint_state" and state["armed"]:
            sink["robot"].tcp = np.asarray(poses.pop(0), dtype=float)
            state["armed"] = False
    return hook


def run(tmp_path, answers, replies, *extra, mode, verdicts=(), on_call=None, overrides=None, sink=None, poses=(G, START), term=None, decisions=("--decisions", "1"), seen=None):
    sink, astra = {} if sink is None else sink, T.FakeAstra(replies)
    term = term or T.Term(answers, verdicts=verdicts)

    def open_astra(folder, model, effort):  # what frontier_approach.open_astra would give a real transport as its timeout at this moment
        if seen is not None:
            seen["reply_limit_when_astra_is_opened"] = F.TURN_TIMEOUT_S
        return astra
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--settle-timeout-s", "0.4", "--knowledge-dir", str(tmp_path / "knowledge"), "--sim",
            "--vla", mode, *decisions, *extra]
    code = V.main(argv, terminal=term, sim_sink=sink, sim_overrides={"fast": True, "on_call": on_call, **(overrides or {})}, sleep=lambda s: None,
                  astra_factory=open_astra, joystick_factory=lambda: sink.setdefault("joystick", T.PlacingJoystick(sink, poses)))
    return code, sink, astra, term, tmp_path / "out" / "run_r1"


def vla_record(run_dir, idx=0, comp="cpu_fan"):
    return json.loads((run_dir / "astra" / "adhoc" / comp / f"trial_{idx:03d}" / V.RECORD_NAME).read_text())


def test_one_decision_then_the_frame_wise_vla_from_where_astra_stopped_and_the_verdict_is_about_the_pose_after_it(tmp_path):
    sink, seen = {}, {}
    before = (F.FrontierSession, list(F.NO_POLICY), A.PINNED_PROFILE, A.DEFAULT_PROFILE_RECEIPT, A.SimPolicy, F.TURN_TIMEOUT_S)
    stop = [G[0] + 0.001, G[1] - 0.001, G[2], *G[3:]]  # where the VLA part ends: 1.4 mm beside G, at its height
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], "--auto-verdict", mode="frames", sink=sink, on_call=vla_stops_at(sink, [stop]), seen=seen)
    assert code == 0, term.shown[-6:]
    assert (F.FrontierSession, F.NO_POLICY, A.PINNED_PROFILE, A.DEFAULT_PROFILE_RECEIPT, A.SimPolicy, F.TURN_TIMEOUT_S) == before  # what the entry rebinds for the call is restored
    assert before[-1] == 300.0 and seen == {"reply_limit_when_astra_is_opened": 900.0}  # a one-decision reply takes minutes: this entry waits 900 s for it
    rec, tdir = T.record(run_dir)
    # Astra's part is frontier_approach's, unchanged: one decision, the pose it ended at, its own result
    assert rec["outcome"] == "decision_limit" and rec["totals"]["decisions"] == 1 and len(astra.turns) == 1  # no RESULT turn either
    assert rec["final_vs_G"]["dz_mm"] == pytest.approx(10.0, abs=1e-6) and rec["auto_success"] is False
    out = vla_record(run_dir)
    assert out["mode"] == "frames" and out["stop_source"] == "model_stop_token" and out["policy_queries"] == 3 and out["prompt_sent"] == PROMPTS["cpu_fan"]
    assert out["ended_by"] == "the model's STOP" and out["stop_key"] is None and "the pose after this VLA part" in out["verdict_judges"]
    assert len(sink["policies"]) == 1 and sink["policies"][0].closed  # the VLA part's policy client is closed when the part ends
    assert out["astra_stop"]["vs_G"] == rec["final_vs_G"] and out["start_measured"]["tcp_pose"] == pytest.approx(rec["final_measured"]["tcp_pose"])
    assert out["final_measured"]["tcp_pose"] == pytest.approx(stop) and out["final_vs_G"]["dist_mm"] == pytest.approx(2 ** 0.5, abs=1e-6)
    assert out["final_in_region"] is True and out["final_rotation_ok"] is True and out["auto_success"] is True and out["moved_mm"] == pytest.approx(102 ** 0.5, abs=1e-6)
    assert out["runner_profile"]["fps"] == 30 and out["runner_profile"]["open_loop_horizon"] == 10 and out["request"]["keys"] == sorted(
        ["observation/image", "observation/wrist_image", "observation/wrist_roi_image", "observation/state", "prompt"])
    assert (tdir / "vla_final_wrist_crop.png").is_file() and (tdir / "final_wrist_crop.png").is_file()  # the views after the VLA, and Astra's own
    # the verdict is the program's of the pose AFTER the VLA
    verdict = json.loads((tdir / F.VERDICT_NAME).read_text())
    assert verdict["verdict"] == "success" and verdict["auto_success"] is True and verdict["by"] == "program (--auto-verdict)"
    # the VLA part has the donor's own rollout record under its own model id, with the same trial number
    vdir = run_dir / "vla_frames" / "adhoc" / "cpu_fan" / "trial_000"
    assert out["vla_trial_dir"] == str(vdir) and (vdir / "action_trace.jsonl").is_file()
    assert [(r["model_id"], r["component"], r["stop_source"]) for r in rows(run_dir)] == [("vla_frames", "cpu_fan", "model_stop_token")]
    names = [name for name, _ in sink["robot"].calls]
    first_joint = names.index("command_joint_state")
    assert names[:first_joint].count("move_linear") == 2 and "move_joints" in names[first_joint:]  # HOME's lift and Astra's move before; the return after
    shown = "\n".join(term.shown)
    assert shown.index("[RESULT] cpu_fan decision_limit") < shown.index("=== VLA after Astra") < shown.index("[VLA RESULT] cpu_fan after the VLA") < shown.index("[VERDICT]")
    ev = [e["event"] for e in events(run_dir)]
    assert ev.index("frontier_trial_end") < ev.index("then_vla_begin") < ev.index("stopped") < ev.index("then_vla_end") < ev.index("frontier_operator_verdict") < ev.index("reset_begin")


def test_one_decision_then_the_one_step_vla_is_one_policy_call_and_one_straight_move(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], mode="one-step", verdicts=["2"])
    assert code == 0, term.shown[-6:]
    rec, tdir = T.record(run_dir)
    out = vla_record(run_dir)
    one = out["one_step"]
    q0 = np.asarray(one["start_joints"])
    target = N.pose_after_joint_change(rec["final_measured"]["tcp_pose"], q0, (q0 + [0.01, 0, 0, 0, 0, 0]).tolist())  # the sim model's first row
    assert out["mode"] == "one-step" and out["policy_queries"] == 1 and one["moved"] is True and one["refused"] is None and one["ended"] == "arrived"
    assert one["target_tcp"] == pytest.approx(target, abs=1e-6) and out["final_measured"]["tcp_pose"] == pytest.approx(one["target_tcp"]) and one["floor_z"] == pytest.approx(G[2] - 0.005)
    assert out["final_vs_G"] == GP.error_vs_golden(G, out["final_measured"]["tcp_pose"]) and out["final_vs_G"]["dz_mm"] == pytest.approx(10.0, abs=1e-4)
    assert out["auto_success"] is False and out["moved_mm"] == pytest.approx(one["move_mm"], abs=1e-6) and 0.5 < one["move_mm"] < N.ONE_STEP_LIMITS["move_mm"]
    moves = [kw["pose"] for name, kw in sink["robot"].calls if name == "move_linear"]
    assert moves[2] == pytest.approx(one["target_tcp"]) and not any(name == "command_joint_state" for name, _ in sink["robot"].calls)  # after HOME's lift and Astra's move
    verdict = json.loads((tdir / F.VERDICT_NAME).read_text())  # the operator's, asked after the VLA
    assert verdict["verdict"] == "failure" and verdict["auto_success"] is False
    shown = "\n".join(term.shown)
    assert "ONE STEP: one policy call, then one straight move to its goal and stop" in shown and shown.index("[ONE STEP] one straight move of") < shown.index("[VLA RESULT]")
    assert (run_dir / "vla_one_step" / "adhoc" / "cpu_fan" / "trial_000").is_dir()


class PoseCodedSim(A.SimRobot):
    """The joints carry the pose, so the joint move back to a start brings the TCP back to it, as on the real arm (the plain simulated arm
    leaves the TCP where it was)."""

    home = None

    def _code(self):
        if self.home is not None:
            self.q = self.home[0] + 0.5 * (np.asarray(self.tcp, dtype=float) - self.home[1])

    def get_observations(self):
        self._code()
        return super().get_observations()

    def get_joint_state(self):
        self._code()
        return super().get_joint_state()

    def move_joints(self, joints, speed=0.5, accel=0.3):
        super().move_joints(joints, speed, accel)
        j = np.asarray(joints, dtype=float)[:6]
        if self.home is None:  # the launch's own move to HOME
            self.home = (j.copy(), self.tcp.copy())
        else:
            self.tcp = self.home[1] + (j - self.home[0]) / 0.5


def knowledge_files(tmp_path):
    return {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "knowledge").rglob("*") if p.is_file()}


@pytest.mark.parametrize("mode", ["frames", "one-step"])
def test_a_frozen_level3_loop_asks_astra_once_per_trial_runs_the_vla_after_each_and_writes_nothing(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(A, "SimRobot", PoseCodedSim)
    T.store(tmp_path, kind="explore")
    T.write_clearance(START[2] - 0.035)
    before, sink = knowledge_files(tmp_path), {}
    inside, outside = [G[0] + 0.001, G[1], G[2], *G[3:]], [G[0], G[1], G[2] + 0.004, *G[3:]]
    term = T.Term(["cpu_fan", "g", "a", "2", "", "0"])  # the loop of two trials; "" = the clearance height is still valid
    code, sink, astra, term, run_dir = run(tmp_path, None, [T.smv(to_above()["translation_m"])] * 2, "--level", "3", "--freeze-knowledge", "--auto-verdict", mode=mode,
                                           term=term, sink=sink, on_call=vla_stops_at(sink, [inside, outside]))
    assert code == 0, term.shown[-6:]
    recs, outs = [T.record(run_dir, i)[0] for i in range(2)], [vla_record(run_dir, i) for i in range(2)]
    assert [r["outcome"] for r in recs] == ["decision_limit"] * 2 and len(astra.turns) == 2 and not astra.replies and knowledge_files(tmp_path) == before
    assert [T.post_record(run_dir, i)["stored"] for i in range(2)] == [V.NO_TURN] * 2 and [T.post_record(run_dir, i)["turns"] for i in range(2)] == [[], []]
    assert all(np.allclose(r["start_measured"]["tcp_pose"], START, atol=1e-9) for r in recs)  # the arm came back after the first VLA part
    assert all(o["start_measured"]["tcp_pose"] == pytest.approx(r["final_measured"]["tcp_pose"]) and o["astra_stop"]["vs_G"]["dz_mm"] == pytest.approx(10.0, abs=1e-6)
               for o, r in zip(outs, recs))
    assert [o["vla_trial_id"] for o in outs] == [f"r1__{V.MODES[mode]}__adhoc__cpu_fan__{i:03d}" for i in range(2)]
    verdicts = [json.loads((T.record(run_dir, i)[1] / F.VERDICT_NAME).read_text()) for i in range(2)]
    if mode == "frames":  # the hook puts the arm where each VLA part stops: inside the region, then 4 mm above it
        assert [o["final_measured"]["tcp_pose"] == pytest.approx(p) for o, p in zip(outs, (inside, outside))] == [True, True]
        assert [o["auto_success"] for o in outs] == [True, False] and [v["verdict"] for v in verdicts] == ["success", "failure"]
    else:  # the sim model's goal keeps the height: 10 mm above G both times, one policy call each
        assert [o["policy_queries"] for o in outs] == [1, 1] and [o["one_step"]["moved"] for o in outs] == [True, True]
        assert [v["verdict"] for v in verdicts] == ["failure", "failure"] and outs[0]["one_step"]["target_tcp"] == pytest.approx(outs[1]["one_step"]["target_tcp"])
    assert next(e for e in events(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"
    assert F.VERDICT_PROMPT not in term.asked and not any(a.startswith("Did the approach succeed") for a in term.asked)  # nobody is asked for a label


def test_the_vla_is_not_run_when_the_trial_did_not_end_at_a_pose_of_astras(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [T.end("DEFER")], mode="frames", verdicts=["2"])
    rec, tdir = T.record(run_dir)
    assert code == 0 and rec["outcome"] == "defer" and not (tdir / V.RECORD_NAME).exists() and not (run_dir / "vla_frames").exists()
    assert not any(name == "command_joint_state" for name, _ in sink["robot"].calls) and "then_vla_begin" not in [e["event"] for e in events(run_dir)]
    assert "[VLA] not run: the trial ended as defer, not at a settled pose Astra's decisions ended at." in term.shown
    assert json.loads((tdir / F.VERDICT_NAME).read_text())["verdict"] == "failure"  # the verdict is asked as in frontier_approach


class KeyDuringVLA(T.Term):
    """The stop reader of the VLA part's rollout gets ``key`` at its ``at``-th read (experiment A's latch reads poll_stop)."""

    def __init__(self, answers, key, at=3, **kw):
        super().__init__(answers, **kw)
        self.key, self.at, self.n = key, at, 0

    def poll_stop(self):
        if self._phase is None or not any(s.startswith("\n=== VLA after Astra") for s in self.shown):
            return None
        self.n += 1
        if self.n == self.at and self.key == "ctrl_c":
            raise KeyboardInterrupt
        return self.key if self.n == self.at else None


@pytest.mark.parametrize("key,code_want", [("manual_stop", 0), ("unsafe_abort", A.EXIT_HALT), ("ctrl_c", A.EXIT_HALT)])
def test_s_q_and_ctrl_c_during_the_frame_wise_vla(tmp_path, key, code_want):
    term = KeyDuringVLA(list(SCRIPT), key, verdicts=["2"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [to_above()], mode="frames", term=term, overrides={"native_stop_after": 0})  # the sim model never stops by itself
    rec, tdir = T.record(run_dir)
    out, ev = vla_record(run_dir), [e["event"] for e in events(run_dir)]
    assert code == code_want and rec["outcome"] == "decision_limit" and out["astra_stop"]["vs_G"] == rec["final_vs_G"]
    if key == "manual_stop":  # s: the VLA part ends there, is measured and judged, and the session goes on
        assert out["stop_source"] == "manual_stop" and "final_vs_G" in out and "error" not in out and "reset_begin" in ev
        assert json.loads((tdir / F.VERDICT_NAME).read_text())["verdict"] == "failure"
    elif key == "unsafe_abort":  # q: the donor's full stop, no measurement, no verdict, no return
        assert out["stop_source"] == "unsafe_abort" and "final_vs_G" not in out and "reset_begin" not in ev and not (tdir / F.VERDICT_NAME).exists()
        assert "operator q during the VLA after Astra" in next(e for e in events(run_dir) if e["event"] == "halt")["reason"]
    else:  # Ctrl+C while the arm may be moving: the hard stop through a fresh client, and the record is still written
        assert out["error"] == "Ctrl+C" and "stop_source" not in out and "reset_begin" not in ev
        assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]


def test_s_during_the_vla_ends_the_auto_loop_after_that_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "SimRobot", PoseCodedSim)
    T.store(tmp_path, kind="explore")
    T.write_clearance(START[2] - 0.035)
    term = KeyDuringVLA(["cpu_fan", "g", "a", "3", "", "", "0"], "manual_stop")  # the loop asks before the return once it has ended
    code, sink, astra, term, run_dir = run(tmp_path, None, [T.smv(to_above()["translation_m"])] * 3, "--level", "3", "--freeze-knowledge", "--auto-verdict", mode="frames",
                                           term=term, overrides={"native_stop_after": 0})
    assert code == 0, term.shown[-6:]
    assert T.trial_dirs(run_dir) == ["trial_000"] and len(astra.turns) == 1 and vla_record(run_dir)["stop_source"] == "manual_stop"
    assert next(e for e in events(run_dir) if e["event"] == "frontier_auto_end")["end"] == "s during the VLA"


def test_a_one_step_goal_below_the_floor_moves_nothing_and_the_pose_judged_is_where_astra_stopped(tmp_path, monkeypatch):
    orig = A.SimPolicy.infer

    def infer(self, req):
        out = orig(self, req)
        q = np.asarray(req["observation/state"], dtype=float)[:6]
        out["actions"][0] = [q[0], q[1] - 0.10, q[2], q[3], q[4], q[5], 0.2]  # the shoulder lowers the tool by centimetres: under G - 5 mm
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], mode="one-step", verdicts=["2"])
    rec, _ = T.record(run_dir)
    out = vla_record(run_dir)
    assert code == 0 and out["one_step"]["moved"] is False and "is below the floor" in out["one_step"]["refused"] and out["policy_queries"] == 1
    assert out["final_measured"]["tcp_pose"] == pytest.approx(rec["final_measured"]["tcp_pose"]) and out["moved_mm"] == pytest.approx(0.0, abs=1e-9)
    assert len([1 for name, _ in sink["robot"].calls if name == "move_linear"]) == 2  # HOME's lift and Astra's move: none of the VLA (the plain sim arm's joints stay at the start, so the return has no lift)


@pytest.mark.parametrize("extra,words", [
    ((), "say what T3 serves: --vla frames"),
    (("--vla", "frames", "--no-g"), "--no-g: the VLA part needs G"),
    (("--vla", "one-step", "--prompt-config", "PROMPTS"), "approach_prompt of ['ram'] is not a sentence"),
])
def test_the_launch_is_refused_before_any_connection(tmp_path, capsys, extra, words):
    bad = json.loads(V.DEFAULT_PROMPT_CONFIG.read_text())
    bad["components"]["ram"]["approach_prompt"] = " "
    (tmp_path / "prompts.json").write_text(json.dumps(bad))
    extra = [str(tmp_path / "prompts.json") if x == "PROMPTS" else x for x in extra]
    term = T.Term([])
    code = V.main(["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--sim", *extra], terminal=term, sim_sink={}, astra_factory=lambda *a: T.FakeAstra([]))
    assert code == A.EXIT_REFUSED and words in capsys.readouterr().err and not (tmp_path / "out").exists() and term.asked == []


def test_a_server_that_answers_a_two_image_request_is_refused_before_anything_moves(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(N.SimThreeViewPolicy, "infer", A.SimPolicy.infer)  # a two-view model on T3: it answers the donor's two-image request
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan"], [], mode="frames")
    assert code == A.EXIT_REFUSED and "T3 ANSWERED a two-image request" in capsys.readouterr().err
    assert not any(name.startswith(("move", "command")) for name, _ in sink["robot"].calls)


def test_the_frame_wise_vla_is_stopped_at_the_trial_floor_and_the_loop_goes_on(tmp_path, monkeypatch):
    """A model that lowers the tool: the first joint target below G - 5 mm is not sent, the VLA part ends there and is measured; the
    automatic loop does not take it for the operator's s."""
    sent = []

    class Recording(PoseCodedSim):
        def command_joint_state(self, target):
            sent.append(np.asarray(target, dtype=float).reshape(-1)[:6].copy())
            super().command_joint_state(target)

    monkeypatch.setattr(A, "SimRobot", Recording)
    T.store(tmp_path, kind="explore")
    T.write_clearance(START[2] - 0.035)
    orig = A.SimPolicy.infer

    def infer(self, req):
        out = orig(self, req)
        q = np.asarray(req["observation/state"], dtype=float)[:6]
        out["actions"][:, :6] = q
        out["actions"][:, 1] = q[1] - 0.004 * np.arange(1, 11)  # the shoulder lowers the tool a little more with every row
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    term = T.Term(["cpu_fan", "g", "a", "2", "", "0"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [T.smv(to_above()["translation_m"])] * 2, "--level", "3", "--freeze-knowledge", "--auto-verdict", mode="frames",
                                           term=term, overrides={"native_stop_after": 0})
    assert code == 0, term.shown[-6:]
    outs = [vla_record(run_dir, i) for i in range(2)]
    for out in outs:
        fs = out["floor_stop"]
        assert out["stop_source"] == "manual_stop" and fs["floor_z"] == pytest.approx(G[2] - 0.005) == out["floor_z"] and fs["target_z"] < fs["floor_z"] and fs["below_mm"] > 0
        assert out["policy_queries"] >= 1 and "final_vs_G" in out and out["auto_success"] is False
    assert T.trial_dirs(run_dir) == ["trial_000", "trial_001"]  # the loop went on after the floor stop
    assert next(e for e in events(run_dir) if e["event"] == "frontier_auto_end")["end"] == "the number of trials was reached"
    ref = outs[0]["start_measured"]  # both VLA parts start where the scripted Astra stops
    assert outs[1]["start_measured"]["tcp_pose"] == pytest.approx(ref["tcp_pose"]) and outs[1]["start_measured"]["joints"][:6] == pytest.approx(ref["joints"][:6])
    heights = [N.pose_after_joint_change(ref["tcp_pose"], ref["joints"][:6], t)[2] for t in sent]
    assert sent and len(sent) % 2 == 0 and min(heights) >= G[2] - 0.005 - 1e-9  # joint targets were sent, and none of them below the floor
    assert min(heights) < G[2] + 0.010 - 1e-6  # and the tool really was being lowered from where Astra had stopped
    assert sum("[VLA] the next target is" in x and "below the floor (G - 5 mm): not sent" in x for x in term.shown) == 2
    end = [e for e in events(run_dir) if e["event"] == "then_vla_end"]
    assert [e["ended_by"] for e in end] == ["the floor"] * 2 and all(e["floor_stop"] and e["stop_key"] is None for e in end)


def test_the_floor_does_not_touch_a_frame_wise_vla_that_stays_above_it(tmp_path):
    sink = {}
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], "--auto-verdict", mode="frames", sink=sink, on_call=vla_stops_at(sink, [list(G)]))
    out = vla_record(run_dir)
    assert code == 0 and out["floor_stop"] is None and out["stop_source"] == "model_stop_token" and out["floor_z"] == pytest.approx(G[2] - 0.005)
    assert sum(name == "command_joint_state" for name, _ in sink["robot"].calls) == 20  # two chunks of ten rows, all sent


@pytest.mark.parametrize("at,ended,moved", [(3, "s", True), (2, "s", False)])  # s while the arm moves; s while the model is asked
def test_s_in_a_one_step_vla_part_is_seen_although_the_runner_reports_a_model_stop_and_ends_the_auto_loop(tmp_path, monkeypatch, at, ended, moved):
    monkeypatch.setattr(A, "SimRobot", PoseCodedSim)
    T.store(tmp_path, kind="explore")
    T.write_clearance(START[2] - 0.035)
    term = KeyDuringVLA(["cpu_fan", "g", "a", "3", "", "", "0"], "manual_stop", at=at)
    code, sink, astra, term, run_dir = run(tmp_path, None, [T.smv(to_above()["translation_m"])] * 3, "--level", "3", "--freeze-knowledge", "--auto-verdict", mode="one-step", term=term)
    assert code == 0, term.shown[-6:]
    out = vla_record(run_dir)
    assert out["stop_source"] == "model_stop_token" and out["stop_key"] == "manual_stop" and out["ended_by"] == ended and out["one_step"]["moved"] is moved
    assert (out["one_step"]["ended"] == "key") if moved else ("a stop key (manual_stop) was pressed before the move" in out["one_step"]["refused"])
    assert T.trial_dirs(run_dir) == ["trial_000"] and len(astra.turns) == 1  # no second trial ran
    assert next(e for e in events(run_dir) if e["event"] == "frontier_auto_end")["end"] == "s during the VLA"


def test_q_while_the_one_step_model_is_asked_halts_with_nothing_moved_and_no_return(tmp_path):
    term = KeyDuringVLA(list(SCRIPT), "unsafe_abort", at=2, verdicts=["2"])
    code, sink, astra, term, run_dir = run(tmp_path, None, [to_above()], mode="one-step", term=term)
    out, ev = vla_record(run_dir), [e["event"] for e in events(run_dir)]
    assert code == A.EXIT_HALT and out["stop_key"] == "unsafe_abort" and out["ended_by"] == "q" and out["one_step"]["moved"] is False
    assert "reset_begin" not in ev and not (T.record(run_dir)[1] / F.VERDICT_NAME).exists()
    assert "operator q during the VLA after Astra: the arm is stationary" in next(e for e in events(run_dir) if e["event"] == "halt")["reason"]
    assert len([1 for name, _ in sink["robot"].calls if name == "move_linear"]) == 2  # HOME's lift and Astra's move


def test_a_t3_without_metadata_and_a_port_given_with_an_equals_sign(tmp_path):
    """The real three-view server publishes empty metadata; --policy-port=N must not be replaced by the default."""
    sink = {}
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], "--auto-verdict", "--policy-port=8123", "--joint-execution-mode=paper", mode="frames", sink=sink,
                                           on_call=vla_stops_at(sink, [list(G)]), overrides={"metadata_absent": True})
    out = vla_record(run_dir)
    session = next(e for e in events(run_dir) if e["event"] == "then_vla_session")
    assert code == 0 and out["policy"] == {"host": "127.0.0.1", "port": 8123, "identity_basis": "current_t3_unreported", "metadata": {}} and session["policy"]["port"] == 8123
    assert out["auto_success"] is True and out["runner_profile"]["joint_execution_mode"] == "paper"  # the default (coordinated) was not appended over it


def far_goal(tcp0, q, floor, clip):
    """A joint goal whose own TCP height is at least 4 mm ABOVE the floor while the path the adapter's step limit makes to it dips at least
    3 mm below: paper = each joint by at most 0.05 rad per row; coordinated = points of the joint-space
    line in steps of 0.1 rad."""
    rng = np.random.default_rng(0)
    for _ in range(6000):
        d = np.zeros(6)
        d[1:4] = rng.uniform(-0.5, 0.5, 3)
        if N.pose_after_joint_change(tcp0, q, q + d)[2] < floor + 0.004:
            continue
        if clip == "paper":
            qk, low = q.copy(), np.inf
            for _ in range(30):
                step = np.clip(q + d - qk, -0.05, 0.05)
                if not np.any(step):
                    break
                qk = qk + step
                low = min(low, N.pose_after_joint_change(tcp0, q, qk)[2])
        else:
            m = float(np.max(np.abs(d)))
            low = min(N.pose_after_joint_change(tcp0, q, q + d * min(1.0, 0.1 * k / m))[2] for k in range(1, int(np.ceil(m / 0.1)) + 1))
        if low < floor - 0.003:
            return q + d
    raise AssertionError("no such goal found")


@pytest.mark.parametrize("execution", ["coordinated", "paper"])
def test_the_floor_holds_for_the_target_that_is_sent_not_for_the_models_row(tmp_path, monkeypatch, execution):
    """A model row far away in joint space but ABOVE the floor: the adapter's step limit leads the arm there along a path that dips below
    the floor. No target under the floor is sent, in either joint execution mode."""
    sent, box, floor = [], {"n": 0, "goal": None}, G[2] - 0.005

    class Recording(A.SimRobot):
        def command_joint_state(self, target):
            sent.append(np.asarray(target, dtype=float).reshape(-1)[:6].copy())
            super().command_joint_state(target)

    monkeypatch.setattr(A, "SimRobot", Recording)
    orig = A.SimPolicy.infer

    def infer(self, req):
        out = orig(self, req)
        box["n"] += 1
        q = np.asarray(req["observation/state"], dtype=float)[:6]
        if box["n"] == 2:  # 1 = the warm-up at the launch; 2 = the first query of the VLA part
            box["goal"] = far_goal([G[0], G[1], G[2] + 0.010, *G[3:]], q, floor, execution)
        if box["goal"] is not None:
            out["actions"][:, :6], out["actions"][:, 6] = box["goal"], 0.2
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], "--auto-verdict", "--joint-execution-mode", execution, mode="frames", overrides={"native_stop_after": 0})
    out = vla_record(run_dir)
    ref = out["start_measured"]
    heights = [N.pose_after_joint_change(ref["tcp_pose"], ref["joints"][:6], t)[2] for t in sent]
    assert code == 0 and out["runner_profile"]["joint_execution_mode"] == execution
    assert N.pose_after_joint_change(ref["tcp_pose"], ref["joints"][:6], box["goal"])[2] > floor + 0.003  # the model's own row is above the floor
    assert out["floor_stop"] and out["ended_by"] == "the floor" and out["stop_source"] == "manual_stop" and out["stop_key"] is None
    assert out["floor_stop"]["target_z"] < floor and min(heights, default=floor) >= floor - 1e-9  # the limited target that dipped was not sent, and none under the floor ever was
    assert out["final_vs_G"]["dz_mm"] >= -5.0 - 1e-6


@pytest.mark.parametrize("key,code_want", [("manual_stop", 0), ("unsafe_abort", A.EXIT_HALT)])
def test_a_key_typed_while_the_one_step_model_is_asked_is_read_also_when_nothing_moves(tmp_path, monkeypatch, key, code_want):
    """The model's answer is its STOP, so experiment_a_near's code never reads the keys: s still ends the automatic loop, q still halts."""
    monkeypatch.setattr(A, "SimRobot", PoseCodedSim)
    T.store(tmp_path, kind="explore")
    T.write_clearance(START[2] - 0.035)
    orig = A.SimPolicy.infer

    def infer(self, req):
        out = orig(self, req)
        out["actions"][:, 6] = 1.0  # the model's STOP
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    term = KeyDuringVLA(["cpu_fan", "g", "a", "3", "", "", "0"], key, at=2)
    code, sink, astra, term, run_dir = run(tmp_path, None, [T.smv(to_above()["translation_m"])] * 3, "--level", "3", "--freeze-knowledge", "--auto-verdict", mode="one-step", term=term)
    out, ev = vla_record(run_dir), [e["event"] for e in events(run_dir)]
    assert code == code_want and out["one_step"]["model_stop"] is True and out["one_step"]["moved"] is False and out["stop_key"] == key
    assert T.trial_dirs(run_dir) == ["trial_000"] and len(astra.turns) == 1
    if key == "manual_stop":
        assert next(e for e in events(run_dir) if e["event"] == "frontier_auto_end")["end"] == "s during the VLA" and "reset_begin" in ev
    else:
        assert "reset_begin" not in ev and "the arm is stationary" in next(e for e in events(run_dir) if e["event"] == "halt")["reason"]


def test_a_row_the_floor_did_not_send_is_a_suppressed_row_in_the_donors_trace(tmp_path, monkeypatch):
    orig = A.SimPolicy.infer

    def infer(self, req):
        out = orig(self, req)
        q = np.asarray(req["observation/state"], dtype=float)[:6]
        out["actions"][:, :6] = q
        out["actions"][:, 1] = q[1] - 0.004 * np.arange(1, 11)
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_above()], "--auto-verdict", mode="frames", overrides={"native_stop_after": 0})
    out = vla_record(run_dir)
    trace = [json.loads(x) for x in (run_dir / "vla_frames" / "adhoc" / "cpu_fan" / "trial_000" / "action_trace.jsonl").read_text().splitlines()]
    rows = [r for r in trace if r["type"] in ("executed_action", "dispatch_suppressed")]
    assert code == 0 and out["floor_stop"]["set_the_latch"] is True and out["ended_by"] == "the floor"
    assert rows and rows[-1]["type"] == "dispatch_suppressed" and "below_the_trial_floor" in json.dumps(rows[-1])
    assert sum(r["type"] == "executed_action" for r in rows) == sum(name == "command_joint_state" for name, _ in sink["robot"].calls)  # every row called executed was sent
