"""Experiment A near-field (three-view request + taught G): the REAL new entry over the unchanged experiment_a /
experiment_a_skill main and session, the real donor modules and inert robot/camera/policy. No GPU, model, socket or device.
"""
from __future__ import annotations

import contextlib
import json
import math
import types

import numpy as np
import pytest
from PIL import Image

from frontier_disassembly import experiment_a as A
from frontier_disassembly import experiment_a_near as E
from frontier_disassembly import experiment_a_skill as S_
from frontier_disassembly import frontier_approach as FA
from frontier_disassembly import golden_pose as GP
from frontier_disassembly.experiment_b_approach import offset_pose, perturb_orientation
from frontier_disassembly.geometry import matrix_to_pose6, rotation_about_axis
from test_experiment_a import (  # noqa: F401 - autouse fixtures apply here too
    DONOR,
    ScriptedTerminal,
    donor,
    donor_root_default,
    events,
    isolate_donor_imports,
    rows,
)

pytestmark = pytest.mark.skipif(not (DONOR / "scripts" / "run_stage_b_rollout_eval.py").is_file(), reason="donor tree not present")
COMPONENTS = json.loads(GP.B_CONFIG.read_text())["components"]
PROMPTS = {c: v["approach_prompt"] for c, v in COMPONENTS.items()}
T4 = ["--use-current-t3", "--policy-host", "127.0.0.1", "--policy-port", "8000", "--joint-execution-mode", "coordinated"]  # the doc's flags minus --live
KEYS3 = ["observation/image", "observation/state", "observation/wrist_image", "observation/wrist_roi_image", "prompt"]


@pytest.fixture(autouse=True)
def no_taught_regions(tmp_path, monkeypatch):
    """Never the real data/success_regions: the region is the config one unless a test teaches one here."""
    monkeypatch.setattr(GP, "REGIONS_DIR", tmp_path / "success_regions")
    monkeypatch.setattr(GP, "SIM_REGIONS", False)


@pytest.fixture(autouse=True)
def no_real_saved_golden(tmp_path, monkeypatch):
    """Never the real data/frontier_approach: a saved G is offered only when a test puts one here."""
    monkeypatch.setattr(E, "FRONTIER_ROOT", tmp_path / "frontier_root")


def lanczos_roi(native):
    """The training set's third view: the native crop wrist[95:450, 555:1180], then b_to_lerobot.to_frame's resize."""
    return np.array(Image.fromarray(native[95:450, 555:1180]).resize((256, 256), Image.LANCZOS))


class Recorder:
    def __init__(self):
        self.requests = []

    def infer(self, request):
        self.requests.append(request)
        return {"actions": np.arange(15 * 7, dtype=float).reshape(15, 7)}


class Term(ScriptedTerminal):
    """ScriptedTerminal plus SkillTerminal's two reads: no keys pending; ``keyq`` answers the model-STOP prompt."""

    def __init__(self, answers, keys=(), **kw):
        super().__init__(answers, **kw)
        self.keyq = list(keys)

    def drain_keys(self):
        return []

    def read_key(self):
        return self.keyq.pop(0) if self._phase is not None and self.keyq else None


class PlacingJoystick(A.SimJoystick):
    """Sim joystick that does not move; each R34 puts the sim TCP at the next planned pose (G, then the near start)."""

    def __init__(self, sink, poses):
        super().__init__(polls_before_finish=3, velocity=(0.0,) * 6)
        self.sink, self.poses = sink, list(poses)

    def _poll_once(self):
        ev = super()._poll_once()
        if ev and ev[0] == "finish_recording":
            self.sink["robot"].tcp = np.asarray(self.poses.pop(0), dtype=float)
        return ev


def stop_poses_hook(sink, poses):
    """Robot on_call hook: the first VLA command of each trial puts the sim TCP where that trial will stop."""
    state = {"armed": True}

    def hook(name, kw):
        if name == "move_joints":  # HOME / reset to the start: the next trial is a new one
            state["armed"] = True
        elif name == "command_joint_state" and state["armed"]:
            sink["robot"].tcp = np.asarray(poses.pop(0), dtype=float)
            state["armed"] = False
    return hook


def run(tmp_path, term, *extra, overrides=None, sink=None, **injected):
    sink = {} if sink is None else sink
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--settle-timeout-s", "0.4", "--sim", *extra]  # default receipt: the camera-ready one is never compared
    code = E.main(argv, terminal=term, sim_sink=sink, sim_overrides={"fast": True, **(overrides or {})}, **injected)
    return code, sink, tmp_path / "out" / "run_r1"


def trial_file(run_dir, comp, idx, name):
    return json.loads((run_dir / "current_t3" / "adhoc" / comp / f"trial_{idx:03d}" / name).read_text())


def g_pose():
    """A taught G with the tool pointing down and a 30 deg yaw (so tool-frame and base-frame errors differ)."""
    T = np.eye(4)
    T[:3, :3] = rotation_about_axis([0, 0, 1], math.radians(30.0)) @ rotation_about_axis([1, 0, 0], math.pi)
    T[:3, 3] = [-0.10, -0.45, 0.15]
    return matrix_to_pose6(T).tolist()


def test_three_view_request_is_the_donor_request_plus_the_training_roi_and_approach_prompt(donor):
    rng = np.random.default_rng(0)
    obs = {"base_rgb": rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), "wrist_rgb": rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
           "joint_positions": np.array([-1.6, -1.8, -1.2, -1.7, 1.57, 3.09, 0.0]), "gripper_position": np.array([166 / 255.0])}
    ref, mine = (object.__new__(donor.vla.OpenPIAdapter) for _ in range(2))
    for ad in (ref, mine):
        ad.policy, ad.open_loop_horizon = Recorder(), 10
    ref.infer(obs, "donor prompt")  # the donor's own request for the same observation
    session = types.SimpleNamespace(donor=donor, components=COMPONENTS, component="ram", near={})
    session._three_view_request = types.MethodType(E.NearSession._three_view_request, session)
    out = E.NearSession._infer_three_view(session, mine, obs)
    donor_req, req = ref.policy.requests[0], mine.policy.requests[0]
    assert sorted(req) == KEYS3 and sorted(donor_req) == [k for k in KEYS3 if k != "observation/wrist_roi_image"]
    for k in ("observation/image", "observation/wrist_image", "observation/state"):
        assert req[k].dtype == donor_req[k].dtype and np.array_equal(req[k], donor_req[k])  # built exactly as the donor builds it
    for k in ("observation/image", "observation/wrist_image", "observation/wrist_roi_image"):
        assert req[k].shape == (256, 256, 3) and req[k].dtype == np.uint8
    assert np.array_equal(req["observation/wrist_roi_image"], lanczos_roi(obs["wrist_rgb"]))
    assert req["prompt"] == "Approach the RAM stick until it can be grasped." == PROMPTS["ram"]
    assert len(out) == 10 and all(np.array_equal(a, b) for a, b in zip(out, np.arange(15 * 7, dtype=float).reshape(15, 7)[:10]))
    assert session.near["request"]["wrist_roi"]["bbox_xyxy"] == [555, 95, 1180, 450] and session.near["queries"] == 1
    with pytest.raises(ValueError):  # a resized / non-native wrist frame is refused, never padded or rescaled
        E.NearSession._infer_three_view(session, mine, {**obs, "wrist_rgb": obs["wrist_rgb"][:256, :256]})
    assert len(mine.policy.requests) == 1


def test_teach_g_then_new_start_and_trials_report_start_offset_and_stop_error(tmp_path, monkeypatch):
    G = g_pose()
    start = offset_pose(G, {"x": 10.0, "y": -20.0, "z": 30.0})
    inside = perturb_orientation(offset_pose(G, {"x": 2.0, "y": -3.0, "z": 0.2}), 4.0, 0.0, 0.0)  # inside ram's strip (z within 0.5 mm)
    outside = offset_pose(G, {"x": 6.5, "y": 1.0, "z": 3.0})
    seen = []
    orig = A.SimPolicy.infer

    def infer(self, req):  # record every request; the model asks for 0.9 (> ram's taught 166/255) on every non-STOP row
        seen.append(req)
        out = orig(self, req)
        out["actions"][out["actions"][:, 6] < 1.0, 6] = 0.9
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    sink = {}
    # ram; descent none; gate g (teach G, then back off); gate Enter; Enter at the model STOP; 1; note; menu repeat; Enter; 2; note; exit
    term = Term(["2", "", "g", "", "1", "", "", "2", "", "0"], keys=["\n", "\n"])
    code, sink, run_dir = run(tmp_path, term, *T4, sink=sink, overrides={"on_call": stop_poses_hook(sink, [inside, outside])},
                              joystick_factory=lambda: PlacingJoystick(sink, [G, start]))
    assert code == A.EXIT_OK, term.shown[-8:]
    assert [(r["component"], r["stop_source"]) for r in rows(run_dir)] == [("ram", "model_stop_token")] * 2  # native STOP still detected
    prov = json.loads((run_dir / "experiment_a" / "provenance.json").read_text())
    assert prov["joint_execution"]["mode"] == "coordinated" and prov["pinned_profile"] == E.NEAR_PROFILE
    assert (E.NEAR_PROFILE["fps"], E.NEAR_PROFILE["max_steps"], E.NEAR_PROFILE["open_loop_horizon"], E.NEAR_PROFILE["gripper_cap_enabled"]) == (30, 1800, 10, False)
    assert prov["profile_receipt"] is None and prov["profile_vs_receipt"]["compared_to"] is None  # no receipt is compared
    # G is kept apart from the session starts; the near start is the session start; both recorded at the taught gripper
    g_files = list((run_dir / "experiment_a" / "golden").glob("*.json"))
    g_rec = json.loads(g_files[0].read_text())
    assert [p.name for p in g_files] == ["g001_ram.json"] and g_rec["tcp_pose"] == pytest.approx(G) and g_rec["gripper_raw"] == 166 and g_rec["id"] == "g001_ram"
    assert sorted(p.name for p in (run_dir / "experiment_a" / "starts").glob("*.json")) == ["start_000_home.json", "start_001_joystick.json"]
    s0 = json.loads((run_dir / "experiment_a" / "session_start.json").read_text())
    assert s0["measured"]["tcp_pose"] == pytest.approx(start) and s0["gripper"] == 166 and s0["measured"]["gripper_set"]["ok"] is True
    first, second = (trial_file(run_dir, "ram", i, E.RECORD_NAME) for i in range(2))
    assert first["G"]["id"] == "g001_ram" and first["accuracy_measured"] is True and first["prompt_sent"] == PROMPTS["ram"] and first["runner_profile"]["fps"] == 30
    s = first["start"]["vs_G"]
    assert (s["dx_mm"], s["dy_mm"], s["dz_mm"], s["yaw_deg"]) == pytest.approx((10.0, -20.0, 30.0, 0.0), abs=1e-6) and s["dist_mm"] == pytest.approx(math.sqrt(1400), abs=1e-6)
    e = first["stop"]["vs_G"]
    assert (e["dx_mm"], e["dy_mm"], e["dz_mm"]) == pytest.approx((2.0, -3.0, 0.2), abs=1e-6) and e["dist_mm"] == pytest.approx(math.sqrt(13.04), abs=1e-6)
    assert e["yaw_deg"] == pytest.approx(-4.0, abs=1e-6) and e["rot_deg"] == pytest.approx(4.0, abs=1e-6)  # +4 deg about tool Z (pointing down)
    assert first["stop"]["in_region"] is True and first["stop"]["b_judge_label"] == "READY" and GP.in_region("ram", e)
    e2 = second["stop"]["vs_G"]
    assert (e2["dx_mm"], e2["dy_mm"], e2["dz_mm"]) == pytest.approx((6.5, 1.0, 3.0), abs=1e-6) and second["stop"]["in_region"] is False
    assert second["stop"]["b_judge_label"] == "NOT_READY <10mm +x"
    acc = [x for x in term.shown if x.startswith("[ACCURACY]")]
    assert len(acc) == 2 and "dx=+2.0 dy=-3.0 dz=+0.2 mm" in acc[0] and "yaw=-4.0 deg" in acc[0] and "INSIDE" in acc[0] and "OUTSIDE" in acc[1]
    assert "->  position INSIDE, rotation OK  (the ram region config: " in acc[0] and "->  position OUTSIDE (dx +6.5 mm, dz +3.0 mm), rotation OK" in acc[1]  # the shared verdict
    assert first["stop"]["rotation_ok"] is True and first["success_region"]["source"] == "config"
    assert GP.SIM_REGIONS is True and GP.regions_dir().name == "success_regions_sim"  # the --sim NearSession keeps its regions apart
    shown = "\n".join(term.shown)
    assert "[NEAR] new start start_001_joystick vs g001_ram (G tool frame, x = finger axis): dx=+10.0 dy=-20.0 dz=+30.0 mm" in shown
    assert f"prompt SENT (3-view approach model): {PROMPTS['ram']}" in shown and "start vs g001_ram" in shown and "30 Hz, 10-action chunks" in shown
    assert shown.index("[T3 CHECK] T3 rejected a two-image request") < shown.index("[WARM-UP] done in") < shown.index("=== TRIAL")
    assert shown.index("HANDS OFF THE STICKS") < shown.index("[TEACH G] ram: joystick") and shown.index("[ACCURACY]") < shown.index("[MODEL STOP]")
    # gripper rule: the model's 0.9 is executed as the taught 166/255 on every executed row; the raw row stays in the trace
    trace = [json.loads(x) for x in (run_dir / "current_t3" / "adhoc" / "ram" / "trial_000" / "action_trace.jsonl").read_text().splitlines()]
    executed = [r for r in trace if r["type"] == "executed_action"]
    assert len(executed) == 20 and all(r["executed_action"][6] == 0.9 and r["post_safety_clamp_action"][6] == pytest.approx(166 / 255) for r in executed)
    assert first["gripper_execution"]["rows_clamped"] == 20 and not any("gripper_cap_applied" in (r.get("extra") or {}) for r in executed)  # donor cap off
    # the requests that reached the policy (warm-up included) through the real donor runner; the warm-up is never executed
    roi = lanczos_roi(E.SimNativeCamera(60).rgb)  # A.main's sim wrist camera shade
    assert seen and all(sorted(r) == KEYS3 and r["prompt"] == PROMPTS["ram"] and np.array_equal(r["observation/wrist_roi_image"], roi) for r in seen)
    assert all(r[k].shape == (256, 256, 3) and r[k].dtype == np.uint8 for r in seen for k in ("observation/image", "observation/wrist_image", "observation/wrist_roi_image"))
    # A's probe asks nothing; the T3 check's two-image request is rejected (never answered); the warm-up once; 3 per trial
    assert [p.queries for p in sink["probe_policies"]] == [0, 0, 1] and len(seen) == 1 + 3 + 3
    assert first["policy_request"]["shapes"]["observation/wrist_roi_image"] == [256, 256, 3] and first["policy_queries"] == 3
    # existing sidecars unchanged in kind; journal events; seam restored
    a_side = trial_file(run_dir, "ram", 0, "experiment_a_trial.json")
    assert a_side["schema"] == A.TRIAL_SCHEMA and not any(k in a_side for k in ("G", "prompt_sent", "stop"))
    assert trial_file(run_dir, "ram", 0, "experiment_a_skill.json")["outcome"] == "declined_at_model_stop"
    names = [ev["event"] for ev in events(run_dir)]
    assert [names.count(n) for n in ("near_runner_profile", "near_t3_check", "near_warmup", "golden_pose_taught", "near_start_measured", "near_stop_measured")] == [1, 1, 1, 1, 2, 2]
    assert next(ev for ev in events(run_dir) if ev["event"] == "near_t3_check")["outcome"] == "rejected_as_expected"
    assert A.DEFAULT_OUTPUT_ROOT == A.REPO_ROOT / "data" / "experiment_a" and A.PINNED_PROFILE["fps"] == 10 and A.SimCamera.__name__ == "SimCamera"
    assert A.SimPolicy.__name__ == "SimPolicy"
    assert A.ExperimentASession.__name__ == "ExperimentASession" and A.DEFAULT_PROFILE_RECEIPT != E.NEAR_PROFILE_RECEIPT


def test_without_g_a_trial_from_a_gate_joystick_start_runs_and_saves(tmp_path):
    # cpu_fan; descent none; gate 2 (joystick new start before the first trial); gate Enter; Enter at the model STOP; 2; note; exit
    term = Term(["1", "", "2", "", "2", "", "0"], keys=["\n"])
    code, sink, run_dir = run(tmp_path, term)
    assert code == A.EXIT_OK, term.shown[-8:]
    assert [(r["component"], r["stop_source"]) for r in rows(run_dir)] == [("cpu_fan", "model_stop_token")]
    a_side = trial_file(run_dir, "cpu_fan", 0, "experiment_a_trial.json")
    assert a_side["start"]["start_id"] == "start_001_joystick" and a_side["start_class"] == "joystick_near" and a_side["start"]["gripper"] == 150
    rec = trial_file(run_dir, "cpu_fan", 0, E.RECORD_NAME)
    assert rec["G"] is None and rec["accuracy_measured"] is False and rec["accuracy_not_measured_reason"] == "no G taught for this component this launch"
    assert "vs_G" not in rec["stop"] and rec["stop"]["tcp_measured"] and rec["prompt_sent"] == PROMPTS["cpu_fan"]
    assert not any(x.startswith("[ACCURACY]") for x in term.shown)
    assert any("start: no G taught for cpu_fan this launch" in x for x in term.shown)


@pytest.mark.parametrize("case", ["rejected_as_expected", "answered", "failed_otherwise"])
def test_t3_check_refuses_unless_the_two_image_request_is_rejected_by_the_three_view_server(tmp_path, monkeypatch, capsys, case):
    if case == "answered":  # a two-view model ignores the missing ROI key and answers
        monkeypatch.setattr(E.SimThreeViewPolicy, "infer", A.SimPolicy.infer)
    elif case == "failed_otherwise":
        def infer(self, req):
            if "observation/wrist_roi_image" not in req:
                raise RuntimeError("Error in inference server: connection reset")
            return A.SimPolicy.infer(self, req)
        monkeypatch.setattr(E.SimThreeViewPolicy, "infer", infer)
    term = Term(["2", "", "q"])  # ram; descent none; (if not refused) quit at the gate
    code, sink, run_dir = run(tmp_path, term)
    check = next(ev for ev in events(run_dir) if ev["event"] == "near_t3_check")
    assert check["outcome"] == case
    moved = {n for n, _ in sink["robot"].calls} & {"move_joints", "move_linear", "command_joint_state", "command_cartesian_velocity"}
    if case == "rejected_as_expected":
        assert code == A.EXIT_OK and any(x.startswith("[T3 CHECK] T3 rejected") for x in term.shown) and any(x.startswith("[WARM-UP] done") for x in term.shown)
    else:
        assert code == A.EXIT_REFUSED and moved == set() and not any("[WARM-UP] done" in x for x in term.shown)
        err = capsys.readouterr().err
        assert ("T3 ANSWERED a two-image request" in err) if case == "answered" else ("connection reset" in err)


def test_rows_clamped_counts_only_rows_actually_sent():
    session = types.SimpleNamespace(components=COMPONENTS, component="ram", near={})
    sent = []

    def sent_dispatch(a, obs, robot, safety):
        sent.append(a)
        return a

    raw = np.array([0.0] * 6 + [0.9])
    for dispatch in (lambda *_: {"post_safety_clamp_action": None, "extra": {"dispatch_suppressed": "operator_stop_latched"}},  # A's guard
                     lambda *_: None,  # coordinated adapter's own suppression
                     sent_dispatch):
        E.NearSession._apply_gripper_at_most_taught(session, dispatch, raw, None, None, None)
    assert session.near["gripper_rows_clamped"] == 1 and sent[0][6] == pytest.approx(166 / 255) and raw[6] == 0.9  # the raw row is untouched


# ---------------------------------------------------------------------------
# start map tooling: capped return lift, saved-G reuse, scripted starts, start map
# ---------------------------------------------------------------------------

OLD_GATE = ("[cpu_fan] start=start_000_home (ordinary_home), no G. Inspect pose, gripper and scene.  Enter = start trial   2 = joystick new start (R34 finishes)   "
            "g = teach G, then joystick back to a new start   q = quit: ")  # the gate text before this round, unchanged without the new options


def saved_run(root, run, comp, pose, measured_at, mode="sim"):
    """An earlier run's saved G as golden_pose.teach_golden leaves it: <run>/experiment_a/golden/<id>.json plus A's session_meta mode."""
    d = root / run / "experiment_a"
    (d / "golden").mkdir(parents=True)
    (d / "session_meta.json").write_text(json.dumps({"mode": mode, "run_id": run[len("run_"):]}))
    (d / "golden" / f"g001_{comp}.json").write_text(json.dumps({"id": f"g001_{comp}", "component": comp, "tcp_pose": list(pose), "joints": [0.0] * 6,
                                                                "gripper_raw": 150, "yaw_deg": 30.0, "measured_at": measured_at}))


def moves(robot):
    return [kw["pose"] for n, kw in robot.calls if n == "move_linear"]


def test_every_automatic_return_lifts_at_most_to_the_cable_limit(tmp_path):
    sink = {}

    def high_arm(name, kw):  # the first TCP read (before HOME): the arm is 0.38 m high, 24 mm under the cable limit (frontier aims 1 mm below it)
        if name == "get_tcp_pose_raw" and not high_arm.done:
            sink["robot"].tcp[2], high_arm.done = 0.38, True
    high_arm.done = False
    term = Term(["1", "", "", "1", "", "0"], keys=["\n"])  # cpu_fan; descent none; trial from HOME; Enter at the model STOP; 1; note; exit
    code, sink, run_dir = run(tmp_path, term, sink=sink, overrides={"on_call": high_arm})
    assert code == A.EXIT_OK, term.shown[-6:]
    top = FA.CABLE_LIMIT_Z_M - FA.LIFT_MARGIN_M
    assert all(p[2] <= top + 1e-9 for p in moves(sink["robot"])) and max(p[2] for p in moves(sink["robot"])) == pytest.approx(top)
    ret = [x for x in term.shown if x.startswith("[RETURN]")]
    assert ret[0] == "[RETURN] the move to HOME will: lift +Z 23 mm, not 100: capped to end at z 0.403 m, under the cable limit z 0.404 m, then the joint move."
    assert ret[1].startswith("[RETURN] to start_000_home: lift +Z 23 mm, not 100") and "no lift (the TCP z 0.403 m is within 1 mm of the cable limit z 0.404 m" in ret[2]
    lifts = [ev["lift_m"] for ev in events(run_dir) if ev["event"] == "near_return_lift"]
    assert lifts == [pytest.approx(0.023), 0.0]
    donor_coll = __import__("sys").modules["scripts.run_stage_b_pre_collection"]
    assert donor_coll.POST_TRIAL_LIFT_Z_M == 0.10  # restored after every return


def test_g_offers_the_newest_saved_g_of_the_same_mode_from_this_entry_or_frontier_and_reuse_moves_nothing(tmp_path):
    G_near, G_frontier = g_pose(), offset_pose(g_pose(), {"x": 1.0, "y": 2.0, "z": 0.0})
    saved_run(tmp_path / "out", "run_old", "cpu_fan", G_near, 1000.0)  # this entry's own output root
    saved_run(E.FRONTIER_ROOT, "run_frontier_a", "cpu_fan", G_frontier, 2000.0)  # frontier_approach's root, newer
    saved_run(E.FRONTIER_ROOT, "run_frontier_live", "cpu_fan", G_near, 3000.0, mode="live")  # newest, but live: never offered to a sim session
    term = Term(["1", "", "g", "p", "", "1", "", "0"], keys=["\n"])  # cpu_fan; g -> p (reuse); trial from HOME; label 1; exit
    code, sink, run_dir = run(tmp_path, term)
    assert code == A.EXIT_OK, term.shown[-6:]
    prompt = next(x for x in term.asked if x.startswith("G for cpu_fan:"))
    assert prompt.startswith("G for cpu_fan:\n  Enter  teach G by joystick\n  p      reuse g001_cpu_fan of run frontier_a (frontier_approach, taught ")
    assert "joysticks" not in sink and "command_cartesian_velocity" not in {n for n, _ in sink["robot"].calls}  # reuse: no joystick, no motion
    rec = trial_file(run_dir, "cpu_fan", 0, E.RECORD_NAME)
    assert rec["G"]["tcp_pose"] == pytest.approx(G_frontier) and rec["accuracy_measured"] is True
    assert (rec["G"]["reused_from_run"], rec["G"]["reused_from_entry"]) == ("frontier_a", "frontier_approach")
    assert rec["G"]["reused_from_run_dir"] == str((E.FRONTIER_ROOT / "run_frontier_a").resolve())


def test_scripted_grid_starts_are_refused_outside_the_limits_and_reached_by_level_legs_above_the_clearance(tmp_path):
    G = g_pose()  # z 0.150; cpu_fan: clearance floor z 0.158 (approach_clearance_mm 8, goal z range [0, 0])
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps([{"name": "low", "dx_mm": 10, "dy_mm": 0, "dz_mm": 5, "yaw_deg": 0},
                                {"name": "far", "dx_mm": 70, "dy_mm": 50, "dz_mm": 20, "yaw_deg": 0},
                                {"name": "high", "dx_mm": 0, "dy_mm": 0, "dz_mm": 61, "yaw_deg": 0},
                                {"name": "turned", "dx_mm": 0, "dy_mm": 0, "dz_mm": 20, "yaw_deg": -16},
                                {"name": "ok", "dx_mm": 20, "dy_mm": -10, "dz_mm": 25, "yaw_deg": 10}]))
    sink = {}
    # sorted high to low: high, ok, far, turned, low. cpu_fan; descent none; g (teach G, back off to G itself: below the floor);
    # n (high refused); n (ok) -> Enter; trial; Enter at STOP; 1; note; menu n x3 (far, turned, low refused); exit
    term = Term(["1", "", "g", "n", "n", "", "", "1", "", "n", "n", "n", "0"], keys=["\n"])
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid), sink=sink, joystick_factory=lambda: PlacingJoystick(sink, [G, G]))
    assert code == A.EXIT_OK, term.shown[-6:]
    refused = [x for x in term.shown if "REFUSED" in x]
    assert [x.split(" (")[0] for x in refused] == ["[SCRIPTED START] high", "[SCRIPTED START] far", "[SCRIPTED START] turned", "[SCRIPTED START] low"]
    assert "+61.0 mm above G (limit 60)" in refused[0] and "86.0 mm sideways from G (limit 80)" in refused[1]
    assert "yaw -16.0 deg from G (limit 15)" in refused[2] and "below clearance z=0.1580" in refused[3]
    confirm = next(x for x in term.asked if x.startswith("[SCRIPTED START] ok (2/5)"))
    assert "(inside Experiment B's training starts)" in confirm and "  G = g001_cpu_fan, taught by joystick in this session at " in confirm
    assert "The gripper is first set to the taught opening 150/255 here" in confirm and "clearance floor is z 0.1580 m" in confirm
    assert "  1  up to z 0.1750 m (+25.0 mm)\n" in confirm and confirm.endswith("Enter = move   0 = cancel (nothing moves) : ")
    rec = trial_file(run_dir, "cpu_fan", 0, E.RECORD_NAME)
    sc = rec["start"]["scripted"]
    assert rec["start"]["start_id"] == "start_002_scripted" and sc["name"] == "ok" and sc["source"]["grid"] == str(grid.resolve())
    assert sc["commanded_offset"] == {"dx_mm": 20.0, "dy_mm": -10.0, "dz_mm": 25.0, "yaw_deg": 10.0} and sc["in_b_training_starts"] is True
    assert [sc["measured_offset"][k] for k in E.OFFSET_KEYS] == pytest.approx([20.0, -10.0, 25.0, 10.0], abs=1e-6)  # the sim lands exactly
    start = json.loads((run_dir / "experiment_a" / "starts" / "start_002_scripted.json").read_text())
    assert start["kind"] == "joystick" and start["gripper"] == 150 and start["measured"]["gripper_set"]["ok"]  # recorded as a joystick start
    # the legs that were sent: straight up from G (below the floor), then nothing below the start, which is above the floor
    legs = [wp for _, wp in sc["legs"]]
    sent = moves(sink["robot"])
    i = next(k for k in range(len(sent)) if sent[k] == pytest.approx(legs[0]))
    assert np.allclose(sent[i:i + 4], legs) and legs[0][:2] == pytest.approx(G[:2]) and legs[0][2] == pytest.approx(G[2] + 0.025)
    assert min(wp[2] for wp in legs) >= E.clearance_floor_z(G, "cpu_fan", E.B.load_config(GP.B_CONFIG)) and legs[1][2] == legs[2][2] == legs[0][2]
    # the start map: the trial and the four refused entries, in the order n met them; B flag; cpu_fan's jaw-frame stop error
    rows = list(__import__("csv").DictReader((run_dir / "experiment_a" / E.MAP_NAME).open()))
    assert [r["start_name"] for r in rows] == ["high", "ok", "far", "turned", "low"] and rows[1]["stop_source"] == "model_stop_token"
    assert rows[0]["note"].startswith("refused: ") and rows[1]["operator_label"] == "success" and rows[1]["in_region"] in ("True", "False")
    assert [r["in_b_training_starts"] for r in rows] == ["False", "True", "False", "False", "False"]
    own = GP.position_error("cpu_fan", rec["stop"]["vs_G"])
    assert (float(rows[1]["stop_dx_own_mm"]), float(rows[1]["stop_dy_own_mm"])) == pytest.approx((own["dx_mm"], own["dy_mm"])) and rows[0]["stop_dx_own_mm"] == ""
    table = next(x for x in term.shown if x.startswith("[START MAP] 5 row(s)"))
    assert "model_stop_token / success" in table and " yes " in table.splitlines()[3]


def test_the_first_transfer_after_a_reuse_sets_the_taught_opening_first_and_names_the_g(tmp_path):
    saved_run(E.FRONTIER_ROOT, "run_frontier_a", "cpu_fan", g_pose(), 2000.0)
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps([{"name": "z10", "dx_mm": 20, "dy_mm": 0, "dz_mm": 10, "yaw_deg": 0}, {"name": "z45", "dx_mm": 0, "dy_mm": 0, "dz_mm": 45, "yaw_deg": 0}]))
    term = Term(["1", "", "g", "p", "n", "", "q"])  # cpu_fan; g -> p (reuse, the arm stays at HOME, gripper open at 3); n (z45 first: high to low) -> Enter; quit
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid))
    assert code == A.EXIT_OK, term.shown[-6:]
    confirm = next(x for x in term.asked if x.startswith("[SCRIPTED START] z45 (1/2)"))
    assert "  G = g001_cpu_fan, reused from run frontier_a (frontier_approach), taught " in confirm and "answer 0 if the board or the cpu_fan has moved since" in confirm
    legs = next(ev for ev in events(run_dir) if ev["event"] == "near_scripted_transfer_begin")["legs"]
    calls = sink["robot"].calls
    mv = [k for k, (n, _) in enumerate(calls) if n == "move_linear"]
    first_leg = next(mv[j] for j in range(len(mv) - 1) if calls[mv[j]][1]["pose"] == pytest.approx(legs[0][1]) and calls[mv[j + 1]][1]["pose"] == pytest.approx(legs[1][1]))
    grippers = [kw["pos"] for n, kw in calls[:first_leg] if n == "set_gripper"]
    assert grippers[-2:] == [3, 150]  # HOME's open gripper, then the taught opening, before any leg of the transfer


def test_a_transfer_is_refused_with_nothing_moved_when_the_gripper_misses_the_taught_opening(tmp_path, monkeypatch):
    saved_run(E.FRONTIER_ROOT, "run_frontier_a", "cpu_fan", g_pose(), 2000.0)
    orig = A.SimRobot.set_gripper  # the fingers never reach 150 (they stay at HOME's 3)
    monkeypatch.setattr(S_.SimSkillRobot, "set_gripper", lambda self, pos: self._log("set_gripper", pos=int(pos)) if int(pos) == 150 else orig(self, pos))
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps([{"name": "z45", "dx_mm": 0, "dy_mm": 0, "dz_mm": 45, "yaw_deg": 0}]))
    term = Term(["1", "", "g", "p", "n", "", "q"])
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid))
    assert code == A.EXIT_OK, term.shown[-6:]
    assert "[SCRIPTED START] the gripper did not reach the taught opening 150/255 (measured 3): the arm did not move; z45 stays next." in term.shown
    assert len(moves(sink["robot"])) == 1 and "n = scripted start z45 (1/1)" in term.asked[-1]  # only the launch lift; z45 is still next


def test_resume_keeps_the_start_map_and_continues_the_grid(tmp_path):
    G = g_pose()
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps([{"name": "a", "dx_mm": 0, "dy_mm": 0, "dz_mm": 40, "yaw_deg": 0}, {"name": "b", "dx_mm": 0, "dy_mm": 0, "dz_mm": 30, "yaw_deg": 20},
                                {"name": "c", "dx_mm": 10, "dy_mm": 0, "dz_mm": 20, "yaw_deg": 0}]))
    sink = {}
    term = Term(["1", "", "g", "n", "", "", "1", "", "0"], keys=["\n"])  # teach G; n (a) -> Enter; trial; exit
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid), sink=sink, joystick_factory=lambda: PlacingJoystick(sink, [G, G]))
    assert code == A.EXIT_OK, term.shown[-6:]
    st = json.loads((run_dir / "experiment_a" / "session_start.json").read_text())
    # --resume with the arm at the session start; g offers this run's own G; p; n (b: refused, yaw); n (c) -> Enter; trial; exit
    term = Term(["1", "", "g", "p", "n", "n", "", "", "1", "", "0"], keys=["\n"])
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid), "--resume", overrides={"start_q": st["joints"], "start_gripper": st["gripper"]})
    assert code == A.EXIT_OK, term.shown[-6:]
    assert "[START MAP] resumed: 1 row(s) kept in start_map.csv; n = scripted start b (2/3)." in term.shown
    assert "reuse g001_cpu_fan of run r1 (experiment_a_near, this run" in next(x for x in term.asked if x.startswith("G for cpu_fan:"))
    rows = list(__import__("csv").DictReader((run_dir / "experiment_a" / E.MAP_NAME).open()))
    assert [(r["trial"], r["start_name"]) for r in rows] == [("0", "a"), ("", "b"), ("1", "c")]
    assert trial_file(run_dir, "cpu_fan", 1, E.RECORD_NAME)["start"]["scripted"]["name"] == "c"


def test_a_leg_that_ends_off_its_target_stops_the_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(S_.SimSkillRobot, "land_offset", (0.003, 0.0, 0.0, 0.0, 0.0, 0.0))  # every moveL lands 3 mm off in x
    G = g_pose()
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps([{"name": "z45", "dx_mm": 0, "dy_mm": 0, "dz_mm": 45, "yaw_deg": 0}]))
    sink = {}
    term = Term(["1", "", "g", "n", ""])
    code, sink, run_dir = run(tmp_path, term, "--start-grid", str(grid), sink=sink, joystick_factory=lambda: PlacingJoystick(sink, [G, G]))
    assert code == A.EXIT_HALT
    halt = next(ev for ev in events(run_dir) if ev["event"] == "halt")
    assert "the setup_rise move of a scripted transfer ended 3.0 mm / 0.0 deg from its target (limit 2 mm / 1 deg)" in halt["reason"]
    assert not (run_dir / "experiment_a" / "starts" / "start_002_scripted.json").exists()


def test_default_grid_is_high_to_low_flagged_by_b_training_starts_and_admitted_for_cpu_fan():
    b_cfg = E.B.load_config(GP.B_CONFIG)
    path = E.A.REPO_ROOT / "configs" / "experiment_a_near_start_grid.json"
    grid, raw = E.load_grid(str(path)), {r["name"]: r for r in json.loads(path.read_text())}
    assert len(grid) == 23 and [e["offset"]["dz_mm"] for e in grid] == sorted((e["offset"]["dz_mm"] for e in grid), reverse=True)
    inside = {e["name"] for e in grid if E.in_b_training_starts(e["offset"], "cpu_fan", b_cfg)}
    assert inside == {"Z25_dx+00_dy+00", "Z25_dx+20_dy+00", "Z25_dx+00_dy+20", "Z25_dx+20_dy+00_yaw+10", "Z25_dx+20_dy+00_yaw-10", "astra_end_b_t001_final",
                      "Z10_dx+00_dy+00", "Z10_dx+20_dy+00", "Z10_dx+40_dy+00", "Z10_dx+00_dy+20", "Z10_dx+00_dy+40"}
    assert all(raw[e["name"]]["in_b_training_starts_cpu_fan"] == (e["name"] in inside) for e in grid)
    ws = E.WorkspaceBounds.from_dict(E.B.load_config(E.WORKSPACE_CONFIG)["workspace_bounds"])
    G = g_pose()
    home_like = offset_pose(G, {"x": -60.0, "y": -150.0, "z": 175.0})
    assert all(not E.plan_start(e, G, home_like, "cpu_fan", b_cfg, ws)[3] for e in grid)
    refused_ram = {e["name"] for e in grid if E.plan_start(e, G, home_like, "ram", b_cfg, ws)[3]}
    assert refused_ram == {e["name"] for e in grid if e["name"].startswith("Z10_")} | {"astra_end_b_t001_final"}  # below ram's floor, G + 19 mm


def test_a_scripted_transfer_never_passes_below_the_clearance_after_its_straight_rise():
    """plan_start over random arms (below and above the floor) and random starts: an admitted transfer rises straight up first, and
    every later leg ends at or above the higher of the start and the floor, never above the higher of the arm and the start;
    a start below the floor is always refused."""
    b_cfg = E.B.load_config(GP.B_CONFIG)
    ws = E.WorkspaceBounds.from_dict(E.B.load_config(E.WORKSPACE_CONFIG)["workspace_bounds"])
    rng = np.random.default_rng(0)
    G = g_pose()
    for comp in ("cpu_fan", "ram", "connector", "graphic_card", "cpu"):
        floor = E.clearance_floor_z(G, comp, b_cfg)
        for _ in range(60):
            arm = offset_pose(G, {"x": rng.uniform(-150, 150), "y": rng.uniform(-150, 150), "z": rng.uniform(-5, 200)})
            entry = {"name": "x", "kind": "grid", "offset": {"dx_mm": rng.uniform(-60, 60), "dy_mm": rng.uniform(-60, 60), "dz_mm": rng.uniform(-10, 70), "yaw_deg": rng.uniform(-20, 20)}}
            target, off, legs, problems = E.plan_start(entry, G, arm, comp, b_cfg, ws)
            if target[2] < floor - 1e-9:
                assert any("below clearance" in p for p in problems)
            if problems:
                continue
            assert legs[0][1][:2] == pytest.approx(arm[:2]) and legs[0][1][2] >= arm[2]  # straight up (or not at all)
            assert all(max(target[2], floor) - 1e-9 <= wp[2] <= max(arm[2], target[2]) + 1e-9 for _, wp in legs[1:])
            assert legs[-1][1] == pytest.approx(target)


def test_start_pose_from_an_astra_record_is_reached_or_refused_against_the_current_g(tmp_path):
    G = g_pose()
    final = offset_pose(G, {"x": 5.0, "y": -3.0, "z": 15.0})
    rec_path = tmp_path / "frontier_trial.json"
    rec_path.write_text(json.dumps({"run_id": "frontier_x", "eval_trial_id": "frontier_x__astra__adhoc__cpu_fan__003", "component": "cpu_fan",
                                    "final_measured": {"tcp_pose": final},
                                    "steps": [{"step": 0, "measured": {"tcp_pose": offset_pose(G, {"x": 100.0, "y": 0.0, "z": 30.0})}},
                                              {"step": 1, "measured": {"tcp_pose": perturb_orientation(final, 0.0, 25.0, 0.0)}}]}))
    assert E.main(["--sim", "--start-pose", f"{rec_path}@7", "--output-root", str(tmp_path / "out")], terminal=Term([])) == A.EXIT_REFUSED  # no observation 7
    sink = {}
    term = Term(["1", "", "g", "n", "n", "n", "", "", "1", "", "0"], keys=["\n"])  # g; n (obs00: too far); n (obs01: tilted); n (final) -> Enter; trial; exit
    code, sink, run_dir = run(tmp_path, term, "--start-pose", f"{rec_path}@0", "--start-pose", f"{rec_path}@1", "--start-pose", str(rec_path), sink=sink,
                              joystick_factory=lambda: PlacingJoystick(sink, [G, G]))
    assert code == A.EXIT_OK, term.shown[-6:]
    assert any("astra_x_t003_obs00 (1/3) REFUSED" in x and "100.0 mm sideways from G (limit 80)" in x for x in term.shown)
    assert any("astra_x_t003_obs01 (2/3) REFUSED" in x and "tilt 25.0 deg from G (limit 5)" in x for x in term.shown)
    sc = trial_file(run_dir, "cpu_fan", 0, E.RECORD_NAME)["start"]["scripted"]
    assert sc["name"] == "astra_x_t003_final" and sc["kind"] == "astra" and sc["source"]["at"] == "final" and sc["commanded_pose"] == pytest.approx(final)
    assert [sc["measured_offset"][k] for k in E.OFFSET_KEYS] == pytest.approx([5.0, -3.0, 15.0, 0.0], abs=1e-6)


def test_without_the_new_options_the_gate_is_unchanged(tmp_path):
    term = Term(["1", "", "q"])  # cpu_fan; descent none; quit at the gate
    code, sink, run_dir = run(tmp_path, term)
    assert code == A.EXIT_OK and term.asked[2] == OLD_GATE
    assert not any("SCRIPTED" in x or "[START MAP]" in x for x in term.shown) and not (run_dir / "experiment_a" / E.MAP_NAME).exists()


# ---------------------------------------------------------------------------
# --one-step (one policy call, one straight move to its goal, stop) and --prompt-config
# ---------------------------------------------------------------------------

class KeyTerm(Term):
    """Term whose drain_keys (what the skill latch reads during a trial) answers scripted keys: ``drains`` = {keys() phase: {call: [keys]}}.
    With ONE_STEP_SCRIPT the first trial is phase 2 and reads three times: the runner's step start, before the move, while the arm moves."""

    def __init__(self, answers, keys=(), drains=None, **kw):
        super().__init__(answers, keys=keys, **kw)
        self.drains, self._calls = drains or {}, 0

    @contextlib.contextmanager
    def keys(self):
        self._calls = 0
        with super().keys():
            yield

    def drain_keys(self):
        k = self.drains.get(self.phases - 1, {}).get(self._calls, [])
        self._calls += 1
        if k == ["ctrl_c"]:
            raise KeyboardInterrupt
        return list(k)


BEFORE_MOVE, DURING_MOVE = 1, 2  # the drain_keys calls of a one-step trial after the runner's own
ONE_STEP_SCRIPT = ["2", "", "g", "", "1", "", "", "2", "", "0"]  # ram; descent none; gate g (teach G, then the near start); gate Enter; label; note; again; label; note; exit


def one_step_run(tmp_path, monkeypatch, *, first_action=None, extra=(), script=ONE_STEP_SCRIPT, joystick=True, drains=None, overrides=None):
    """Two ram trials with --one-step from a start 10 / -20 / 30 mm off G. ``first_action(q) -> 7 numbers`` replaces the sim policy's first row."""
    G = g_pose()
    start = offset_pose(G, {"x": 10.0, "y": -20.0, "z": 30.0})
    seen, orig = [], A.SimPolicy.infer

    def infer(self, req):
        seen.append(req)
        out = orig(self, req)
        if first_action is not None:
            out["actions"][0] = first_action(np.asarray(req["observation/state"], dtype=float)[:6])
        return out

    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    sink = {}
    term = KeyTerm(list(script), keys=["\n", "\n"], drains=drains)
    kw = {"joystick_factory": lambda: PlacingJoystick(sink, [G, start])} if joystick else {}
    code, sink, run_dir = run(tmp_path, term, *T4, "--one-step", *extra, sink=sink, overrides=overrides, **kw)
    return code, sink, run_dir, term, G, start, seen


def test_one_step_trial_is_one_policy_call_one_straight_move_to_the_goal_and_a_stop(tmp_path, monkeypatch):
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch)
    assert code == A.EXIT_OK, term.shown[-8:]
    assert [(r["component"], r["stop_source"]) for r in rows(run_dir)] == [("ram", "model_stop_token")] * 2
    first, second = (trial_file(run_dir, "ram", i, E.RECORD_NAME) for i in range(2))
    one = first["one_step"]
    q0 = np.asarray(one["start_joints"])
    assert one["moved"] is True and one["refused"] is None and one["model_stop"] is False and first["policy_queries"] == 1 and second["policy_queries"] == 1
    assert len(one["raw_chunk"]) == 10 and one["goal_joints"] == pytest.approx((q0 + [0.01, 0, 0, 0, 0, 0]).tolist())  # the sim model's first row, as the model gave it
    assert one["start_tcp"] == pytest.approx(start) and one["target_tcp"] == pytest.approx(E.pose_after_joint_change(start, q0, one["goal_joints"]))
    assert 0.5 < one["move_mm"] < E.ONE_STEP_LIMITS["move_mm"] and one["floor_z"] == pytest.approx(G[2] - 0.005) and one["first_action_gripper"] == pytest.approx(0.2)
    assert first["stop"]["tcp_measured"] == pytest.approx(one["target_tcp"])  # the stop that is judged is the goal the arm was sent to
    assert first["stop"]["vs_G"]["dz_mm"] == pytest.approx(30.0, abs=1e-4)  # a base-joint turn keeps the height
    # the robot: one straight move per trial to that goal (the session's own lifts are straight moves too), and nothing dispatched tick by tick
    calls = sink["robot"].calls
    def moves_to(pose):
        return sum(name == "move_linear" and kw["pose"] == pytest.approx(pose, abs=1e-9) for name, kw in calls)

    two = second["one_step"]
    assert one["ended"] == "arrived" and one["stop_key"] is None and one["arrival_error_mm"] == pytest.approx(0.0, abs=1e-6) and one["end_tcp"] == pytest.approx(one["target_tcp"])
    assert one["stop_gripper"] == 0.95 and one["joints_after"] == pytest.approx(one["start_joints"])  # ram's donor threshold; the sim arm's joints do not follow a moveL
    # the reset goes straight back first (the donor's own return skips so small a displacement), so the second trial starts where the first did
    assert two["moved"] is True and two["start_tcp"] == pytest.approx(start, abs=1e-9) and two["target_tcp"] == pytest.approx(one["target_tcp"], abs=1e-9)
    assert moves_to(one["target_tcp"]) == 2 and moves_to(start) == 2  # per trial: one straight move to the goal, one straight return
    order = [i for i, (name, kw) in enumerate(calls) if name == "move_linear" and (kw["pose"] == pytest.approx(start, abs=1e-9) or kw["pose"] == pytest.approx(one["target_tcp"], abs=1e-9))]
    assert [calls[i][1]["pose"] == pytest.approx(start, abs=1e-9) for i in order] == [False, True, False, True]
    assert not any(name in ("command_joint_state", "stop_linear") for name, _ in calls)
    assert [e["distance_mm"] for e in events(run_dir) if e["event"] == "near_one_step_return"] == pytest.approx([one["move_mm"]] * 2, abs=1e-6)
    plans = [e for e in events(run_dir) if e["event"] == "near_one_step_plan"]
    assert len(plans) == 2 and plans[0]["raw_chunk"] == one["raw_chunk"] and plans[0]["target_tcp"] == one["target_tcp"] and plans[0]["moved"] is False  # written before the move
    prof = next(e for e in events(run_dir) if e["event"] == "near_runner_profile")
    assert prof["one_step"] is True and prof["prompt_config"] is None and prof["prompts_sent"] == PROMPTS
    trace = [json.loads(x) for x in (run_dir / "current_t3" / "adhoc" / "ram" / "trial_000" / "action_trace.jsonl").read_text().splitlines()]
    assert not [r for r in trace if r["type"] == "executed_action"]
    shown = "\n".join(term.shown)
    assert "ONE STEP: one policy call, then one straight move to its goal and stop" in shown and "[ONE STEP] one straight move of" in shown and "30 Hz, 10-action chunks" not in shown
    assert shown.index("[ONE STEP] one straight move") < shown.index("[ACCURACY]") < shown.index("[MODEL STOP]")
    ev = [e for e in events(run_dir) if e["event"] == "near_one_step"]
    assert len(ev) == 2 and ev[0]["moved"] is True and "raw_chunk" not in ev[0]
    assert len(seen) == 1 + 2  # the warm-up, then one call per trial


@pytest.mark.parametrize("first_action,words,key", [
    (lambda q: [q[0] + 0.5, *q[1:], 0.2], "from the start (limit 60 mm / 15 deg)", "refused"),   # a goal far away
    (lambda q: [q[0], q[1], q[2], q[3], q[4], q[5] + 0.3, 0.2], "/ 17.2 deg from the start (limit 60 mm / 15 deg)", "refused"),  # the turn alone is over its limit (the move is about 41 mm)
    (lambda q: [q[0], q[1] - 0.10, q[2], q[3], q[4], q[5], 0.2], "is below the floor", "refused"),  # the shoulder lowers the tool 47 mm: from 30 mm over G to under G - 5 mm
    (lambda q: [float("nan"), *q[1:], 0.2], "not finite", "refused"),
    (lambda q: [*q, 1.0], "the model's first action is STOP", "model_stop"),
])
def test_one_step_moves_nothing_when_the_goal_is_refused_or_the_model_says_stop(tmp_path, monkeypatch, first_action, words, key):
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, first_action=first_action)
    assert code == A.EXIT_OK, term.shown[-8:]
    one = trial_file(run_dir, "ram", 0, E.RECORD_NAME)["one_step"]
    assert one["moved"] is False and bool(one[key]) and (words in (one["refused"] or "") or key == "model_stop") and words in "\n".join(term.shown)
    assert not any(name == "command_joint_state" for name, _ in sink["robot"].calls)
    assert trial_file(run_dir, "ram", 0, E.RECORD_NAME)["stop"]["tcp_measured"] == pytest.approx(start)  # still at the start
    if key == "refused" and "target_tcp" in one:
        assert not any(name == "move_linear" and kw["pose"] == pytest.approx(one["target_tcp"], abs=1e-9) for name, kw in sink["robot"].calls)
    assert [(r["component"], r["stop_source"]) for r in rows(run_dir)] == [("ram", "model_stop_token")] * 2


def test_one_step_without_g_asks_nothing_and_moves_nothing(tmp_path, monkeypatch):
    # ram; descent none; gate Enter (no G taught); label; note; exit
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, script=["2", "", "", "1", "", "0"], joystick=False)
    assert code == A.EXIT_OK, term.shown[-8:]
    one = trial_file(run_dir, "ram", 0, E.RECORD_NAME)["one_step"]
    assert one["moved"] is False and "no G is set for ram" in one["refused"] and "raw_chunk" not in one and len(seen) == 1  # only the warm-up reached the policy
    assert not any(name == "command_joint_state" for name, _ in sink["robot"].calls)


def test_prompt_config_replaces_the_sentences_sent_and_recorded(tmp_path, monkeypatch):
    cfg = json.loads(GP.B_CONFIG.read_text())
    cfg["components"]["ram"]["approach_prompt"] = "Approach the RAM stick nearest the fan until it can be grasped."
    (tmp_path / "prompts.json").write_text(json.dumps(cfg))
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, extra=("--prompt-config", str(tmp_path / "prompts.json")))
    assert code == A.EXIT_OK, term.shown[-8:]
    assert seen and all(r["prompt"] == "Approach the RAM stick nearest the fan until it can be grasped." for r in seen)
    assert trial_file(run_dir, "ram", 0, E.RECORD_NAME)["prompt_sent"] == "Approach the RAM stick nearest the fan until it can be grasped."
    assert json.loads(GP.B_CONFIG.read_text())["components"]["ram"]["approach_prompt"] == PROMPTS["ram"]  # the table of the old checkpoint is untouched
    assert E.main(["--sim", "--prompt-config", str(tmp_path / "missing.json")]) == A.EXIT_REFUSED


@pytest.mark.parametrize("typed,key,code", [
    ("s", "manual_stop", A.EXIT_OK),      # s while the arm moves: stopL, the trial ends there and is saved
    ("q", "unsafe_abort", A.EXIT_HALT),   # q while the arm moves: stopL, the donor full stop, hard abort (the session ends, no reset)
])
def test_one_step_move_is_stopped_by_the_operator_keys(tmp_path, monkeypatch, typed, key, code):
    got, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, drains={2: {DURING_MOVE: [typed]}})
    assert got == code, term.shown[-8:]
    done = [e for e in events(run_dir) if e["event"] == "near_one_step"]
    assert done[0]["ended"] == "key" and done[0]["stop_key"] == key and done[0]["moved"] is True
    names = [name for name, _ in sink["robot"].calls]
    assert names.count("stop_linear") >= 1 and names.index("stop_linear") > names.index("move_linear") and "command_joint_state" not in names
    assert [e["raw_chunk"] is not None for e in events(run_dir) if e["event"] == "near_one_step_plan"][0]
    if code == A.EXIT_OK:
        assert trial_file(run_dir, "ram", 0, E.RECORD_NAME)["one_step"]["ended"] == "key" and "[ONE STEP] stopped by the operator" in "\n".join(term.shown)


def test_a_stop_key_typed_before_the_one_step_move_sends_nothing(tmp_path, monkeypatch):
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, drains={2: {BEFORE_MOVE: ["s"]}})
    assert code == A.EXIT_OK, term.shown[-8:]
    one = trial_file(run_dir, "ram", 0, E.RECORD_NAME)["one_step"]
    assert one["moved"] is False and "a stop key (manual_stop) was pressed before the move" in one["refused"] and "target_tcp" in one
    assert trial_file(run_dir, "ram", 1, E.RECORD_NAME)["one_step"]["moved"] is True  # the next trial is a normal one, from the same start to the same goal
    assert sum(name == "move_linear" and kw["pose"] == pytest.approx(one["target_tcp"], abs=1e-9) for name, kw in sink["robot"].calls) == 1  # its move only


@pytest.mark.parametrize("how", ["fault", "ctrl_c", "timeout"])
def test_when_the_one_step_move_goes_wrong_the_models_answer_and_the_goal_are_already_in_the_journal(tmp_path, monkeypatch, how):
    orig = A.SimRobot.move_linear

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False):
        if asynchronous and how == "fault":
            raise RuntimeError("link lost")
        if asynchronous and how == "timeout":
            self._log("move_linear", pose=[float(x) for x in pose])  # sent, but the arm does not get there
            return
        orig(self, pose, speed=speed, accel=accel, asynchronous=asynchronous)

    monkeypatch.setattr(A.SimRobot, "move_linear", move_linear)
    if how == "timeout":
        monkeypatch.setattr(FA, "MOVE_TIMEOUT_MARGIN_S", -100.0)
    code, sink, run_dir, term, G, start, seen = one_step_run(tmp_path, monkeypatch, drains={2: {DURING_MOVE: ["ctrl_c"]}} if how == "ctrl_c" else None)
    assert code != A.EXIT_OK
    plan = [e for e in events(run_dir) if e["event"] == "near_one_step_plan"]
    assert len(plan) == 1 and len(plan[0]["raw_chunk"]) == 10 and plan[0]["goal_joints"] and plan[0]["target_tcp"] and plan[0]["start_tcp"] == pytest.approx(start)
    names = [name for name, _ in sink["robot"].calls]
    assert "command_joint_state" not in names
    if how == "timeout":
        done = next(e for e in events(run_dir) if e["event"] == "near_one_step")
        assert done["ended"] == "timeout" and done["arrival_error_mm"] > 1.0 and "stop_linear" in names


def test_a_second_query_in_a_one_step_trial_asks_and_moves_nothing():
    asked = []
    session = types.SimpleNamespace(near={"one_step": {"moved": True}}, _infer_three_view=lambda *a: asked.append(a))
    obs = {"joint_positions": np.array([-1.6, -1.8, -1.2, -1.7, 1.57, 3.09, 0.0])}
    out = E.NearSession._one_step(session, types.SimpleNamespace(open_loop_horizon=10), obs)
    assert asked == [] and len(out) == 10 and all(np.array_equal(a, [-1.6, -1.8, -1.2, -1.7, 1.57, 3.09, 1.0]) for a in out)


@pytest.mark.parametrize("mutate", [
    lambda c: c["components"]["cpu"].__setitem__("approach_prompt", ""),
    lambda c: c["components"]["cpu"].__setitem__("approach_prompt", None),
    lambda c: c["components"].pop("graphic_card"),
    lambda c: c["components"]["ram"].pop("approach_prompt"),
    lambda c: c.__setitem__("components", ["not", "a", "table"]),
])
def test_prompt_config_without_a_sentence_for_every_component_is_refused_before_any_connection(tmp_path, mutate, capsys):
    cfg = json.loads(GP.B_CONFIG.read_text()); mutate(cfg)
    (tmp_path / "bad.json").write_text(json.dumps(cfg))
    assert E.main(["--sim", "--prompt-config", str(tmp_path / "bad.json")]) == A.EXIT_REFUSED and "--prompt-config" in capsys.readouterr().err


# -- --vlm-judge: one look after the stop, shown and recorded only ---------------------------------------------------


class FakeJudge:
    """What frontier_approach.open_astra returns, scripted: one answer (or exception) per judgement, from a list shared across reopenings."""

    def __init__(self, answers, log):
        self.answers, self.log, self.timeout = answers, log, None

    def new_thread(self, episode_id, instructions):
        self.log.append(("thread", episode_id, instructions))
        return {"thread_id": f"th_{len(self.log)}"}

    def turn(self, thread, text, images, schema):
        self.log.append(("turn", thread, text, [str(p) for p in images], schema))
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return {"raw": json.dumps(a), "elapsed_s": 5.0}

    def close(self):
        self.log.append(("close",))


JUDGE_SCRIPT = ["1", "", "g", "p", "", "1", "", "", "2", "", "0"]  # cpu_fan; descent none; g -> p (reuse the frontier G); trial; label 1; note; again; label 2; note; exit


def judge_run(tmp_path, monkeypatch, answers, *extra, views=True, script=JUDGE_SCRIPT):
    if not (E.FRONTIER_ROOT / "run_frontier_a").exists():  # one test may run the entry twice on the same saved G
        saved_run(E.FRONTIER_ROOT, "run_frontier_a", "cpu_fan", g_pose(), 2000.0)
    ref = E.FRONTIER_ROOT / "run_frontier_a" / "golden" / "g001_cpu_fan"  # where frontier_approach saves the views at G
    if views:
        ref.mkdir(parents=True, exist_ok=True)
        for v in FA.SENT_VIEWS:
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(ref / f"{v}.png")
    log, opened, before_label, judges = [], [], [], []
    monkeypatch.setattr(FA, "open_astra", lambda folder, model, effort: opened.append((str(folder), model, effort)) or judges.append(FakeJudge(answers, log)) or judges[-1])
    term = Term(list(script), keys=["\n", "\n"])
    term.on_ask = lambda prompt: prompt.startswith("Did the approach succeed") and before_label.append(
        (sum("[VLM JUDGE] SUCCESS" in x or "[VLM JUDGE] NOT SUCCESS" in x or "[VLM JUDGE] no answer" in x for x in term.shown), len(log)))
    code, sink, run_dir = run(tmp_path, term, *extra)
    return types.SimpleNamespace(code=code, sink=sink, run_dir=run_dir, term=term, log=log, opened=opened, before_label=before_label, ref=ref, judges=judges)


def test_vlm_judge_is_asked_once_after_the_label_with_the_stopped_and_reference_views_and_only_recorded(tmp_path, monkeypatch):
    plain = judge_run(tmp_path / "plain", monkeypatch, [])
    r = judge_run(tmp_path / "judged", monkeypatch, [{"ready": True, "reason": "matches the reference"}, {"ready": True, "reason": "matches again"}], "--vlm-judge")
    assert (plain.code, r.code) == (A.EXIT_OK, A.EXIT_OK), r.term.shown[-6:]
    assert plain.opened == [] and not any("[VLM JUDGE]" in x for x in plain.term.shown) and "vlm_judge" not in trial_file(plain.run_dir, "cpu_fan", 0, E.RECORD_NAME)
    # nothing else changes: the same robot calls, prompts and labels as without the option
    assert [n for n, _ in r.sink["robot"].calls] == [n for n, _ in plain.sink["robot"].calls] and r.term.asked == plain.term.asked
    assert [x["operator_label"] for x in rows(r.run_dir)] == [x["operator_label"] for x in rows(plain.run_dir)] == ["success", "failure"]
    assert r.opened == [(str(r.run_dir / "experiment_a" / "judge_codex_gpt-6.2-astra_low"), "gpt-6.2-astra", "low")]  # opened once, at the first judgement
    assert [j.timeout for j in r.judges] == [E.JUDGE_TIMEOUT_S] == [60.0]
    assert r.before_label == [(0, 0), (1, 2)]  # each label was given before that trial's answer was asked for or shown
    asking = [i for i, x in enumerate(r.term.shown) if x.startswith("[VLM JUDGE] the trial is saved. Asking gpt-6.2-astra (low)") and "the arm returns to the start after its answer" in x]
    returns = [i for i, x in enumerate(r.term.shown) if x.startswith("[RETURN] to ")]
    assert len(asking) == 2 and asking[0] < returns[-2] < asking[1] < returns[-1]  # asked after the save; each return to the start waits for the answer
    threads, turns = [x for x in r.log if x[0] == "thread"], [x for x in r.log if x[0] == "turn"]
    assert len(threads) == len(turns) == 2 and all(x[2] == E.JUDGE_INSTRUCTIONS for x in threads) and threads[0][1] != threads[1][1]  # a fresh thread each
    _, _, text, images, schema = turns[0]
    tid = rows(r.run_dir)[0]["eval_trial_id"]
    views = r.run_dir / "experiment_a" / "judge_views"
    assert images == [str(views / f"{tid}_{v}.png") for v in FA.SENT_VIEWS] + [str(r.ref / f"{v}.png") for v in FA.SENT_VIEWS] and schema == E.JUDGE_SCHEMA
    assert Image.open(images[0]).size == (1280, 720) and Image.open(images[2]).size == (625, 355)  # the native side view and the wrist crop
    assert text.startswith("GRASP-START POSE (cpu_fan): ") and "IMAGES 1 to 3: the stopped scene now" in text and "IMAGES 4 to 6: REFERENCE" in text
    assert FA._START not in text and FA._DEFER not in text  # noqa: SLF001 - the goal description without the trial rules
    rec = trial_file(r.run_dir, "cpu_fan", 0, E.RECORD_NAME)["vlm_judge"]
    assert (rec["model"], rec["effort"], rec["ready"], rec["reason"], rec["operator_label"]) == ("gpt-6.2-astra", "low", True, "matches the reference", "success")
    assert rec["region_label"] == trial_file(r.run_dir, "cpu_fan", 0, E.RECORD_NAME)["stop"]["b_judge_label"] and rec["images"] == images[:3] and rec["reference"]["images"] == images[3:]
    assert trial_file(r.run_dir, "cpu_fan", 1, E.RECORD_NAME)["vlm_judge"]["operator_label"] == "failure"
    assert [ev["ready"] for ev in events(r.run_dir) if ev["event"] == "near_vlm_judge"] == [True, True]
    said = [x for x in r.term.shown if x.startswith("[VLM JUDGE] SUCCESS")]
    assert len(said) == 2 and "matches the reference  |  your label: success; the region rule: " in said[0]
    assert r.term.shown[-1 - [x.startswith("[VLM JUDGE] this launch") for x in reversed(r.term.shown)].index(True)] == (
        "[VLM JUDGE] this launch: 2 answer(s); the same as your label in 1 of 2 trial(s) you labelled success or failure.")
    assert r.log[-1] == ("close",)


def test_a_judge_that_does_not_answer_is_recorded_and_the_next_trial_opens_a_new_one(tmp_path, monkeypatch):
    r = judge_run(tmp_path, monkeypatch, [TimeoutError("no reply in 60 s"), {"ready": False, "reason": "too high"}], "--vlm-judge", "gpt-6.2-sol:low")
    assert r.code == A.EXIT_OK, r.term.shown[-6:]
    assert [x["operator_label"] for x in rows(r.run_dir)] == ["success", "failure"]  # both trials saved as always
    assert [o[1:] for o in r.opened] == [("gpt-6.2-sol", "low")] * 2 and [x[0] for x in r.log].count("close") == 2  # closed after the failure, opened again
    first, second = (trial_file(r.run_dir, "cpu_fan", i, E.RECORD_NAME)["vlm_judge"] for i in (0, 1))
    assert "ready" not in first and "TimeoutError" in first["error"] and (second["ready"], second["reason"]) == (False, "too high")
    assert any(x.startswith("[VLM JUDGE] no answer after") and "the trial goes on" in x for x in r.term.shown)
    assert any(x.startswith("[VLM JUDGE] NOT SUCCESS") and "your label: failure" in x for x in r.term.shown)
    assert "[VLM JUDGE] this launch: 1 answer(s); the same as your label in 1 of 1 trial(s) you labelled success or failure." in r.term.shown


def test_without_reference_views_the_judge_is_not_asked_and_the_trial_is_unchanged(tmp_path, monkeypatch):
    r = judge_run(tmp_path, monkeypatch, [], "--vlm-judge", views=False)
    assert r.code == A.EXIT_OK and r.opened == [] and r.log == []
    rec = trial_file(r.run_dir, "cpu_fan", 0, E.RECORD_NAME)["vlm_judge"]
    assert rec["skipped"].startswith("no reference views are saved for this launch's G") and "images" not in rec
    assert sum(x.startswith("[VLM JUDGE] not asked for this trial: no reference views") for x in r.term.shown) == 2 and not (r.run_dir / "experiment_a" / "judge_views").exists()


@pytest.mark.parametrize("value", ["gpt-6.2-astra", "gpt-6.2-astra:", ":low", "a:b:c"])
def test_vlm_judge_needs_a_model_and_an_effort(tmp_path, capsys, value):
    code, sink, run_dir = run(tmp_path, Term([]), "--vlm-judge", value)
    assert code == A.EXIT_REFUSED and "REFUSED: --vlm-judge" in capsys.readouterr().err and not run_dir.exists()


def test_ctrl_c_while_the_judge_is_asked_halts_with_the_labelled_trial_saved(tmp_path, monkeypatch):
    r = judge_run(tmp_path, monkeypatch, [KeyboardInterrupt()], "--vlm-judge")
    assert r.code == A.EXIT_HALT and [x["operator_label"] for x in rows(r.run_dir)] == ["success"]  # the trial the operator labelled is on disk
    assert trial_file(r.run_dir, "cpu_fan", 0, E.RECORD_NAME)["vlm_judge"]["images"] and "ready" not in trial_file(r.run_dir, "cpu_fan", 0, E.RECORD_NAME)["vlm_judge"]
    asked = next(i for i, x in enumerate(r.term.shown) if x.startswith("[VLM JUDGE] the trial is saved."))
    assert r.log[-1] == ("close",) and not any(x.startswith("[RETURN] to ") for x in r.term.shown[asked:])  # the transport is closed; no automatic return after Ctrl+C
