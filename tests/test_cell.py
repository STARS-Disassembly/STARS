"""Cell config validation, fake transports, ownership, stop/settle/home, freshness."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import cell as C
from frontier_disassembly import geometry as G
from frontier_disassembly.geometry import COMPONENTS

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CELL = REPO / "configs" / "cell.example.json"
TEST_TRANSFORM = {"transform_id": "repaired_tcp_test_v1", "translation_m": [0.0, 0.0, 0.18], "rotvec_rad": [0.0, 0.0, 0.0], "source": "test fixture"}


class FakeClock:
    def __init__(self, start: float = 1000.0, step: float = 0.001):
        self.t = start
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t

    def advance(self, s: float) -> None:
        self.t += s

    def sleep(self, s: float) -> None:
        """Fake sleep: time passes on the fake clock, no real waiting."""
        self.t += s


def no_sleep(_s: float) -> None:
    return None


def bound_cell_raw() -> dict:
    """Fully bound copy of the example cell config for CPU tests."""
    raw = json.loads(EXAMPLE_CELL.read_text())
    raw["board_id"] = "source_board_A"
    raw["tcp_transform"] = dict(TEST_TRANSFORM)
    raw["workspace_bounds"] = {"low": [-1.0, -1.0, -0.5], "high": [1.0, 1.0, 1.0]}
    for name, comp in raw["components"].items():
        comp["target_instance_id"] = f"{name}_slot_1"
        comp["reference_path"] = "UNBOUND"
        comp["axis_map"] = {"long": "+x", "short": "+y", "approach_away": "-z"}
        comp["crop"] = {"center_px": [640, 400], "side_px": 384}
        comp["gripper"] = {"capture_raw": 3, "speed": 255}
    return raw


def write_bound_cell(tmp_path: Path, **overrides) -> Path:
    raw = bound_cell_raw()
    raw.update(overrides)
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    return p


def test_example_cell_lists_unbound_fields_for_every_component():
    cfg = C.load_cell_config(EXAMPLE_CELL)
    problems = cfg.problems(COMPONENTS)
    assert any("tcp_transform" in p for p in problems)
    assert any("workspace_bounds" in p for p in problems)
    for comp in COMPONENTS:
        assert any(p.startswith(f"components.{comp}.axis_map") for p in problems), comp
        assert any(p.startswith(f"components.{comp}.crop") for p in problems), comp
        assert any(p.startswith(f"components.{comp}.gripper") for p in problems), comp
    with pytest.raises(C.UnboundConfigError):
        cfg.validate(["ram"])
    assert cfg.robot["port"] == 6000 and cfg.robot["obs_port"] == 6002  # active producer contract


def test_bound_cell_validates_for_all_components(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    assert cfg.problems(COMPONENTS) == []
    for comp in COMPONENTS:
        prof = cfg.component(comp)
        assert prof.axis_map().approach_away == "-z"
        assert prof.region().shape in ("strip", "ellipsoid")
    assert cfg.tcp_transform().transform_id == "repaired_tcp_test_v1"


def test_transform_can_be_loaded_from_bind_tcp_file(tmp_path):
    tf = tmp_path / "tcp.json"
    tf.write_text(json.dumps({"schema_version": C.TRANSFORM_SCHEMA, **TEST_TRANSFORM}))
    raw = bound_cell_raw()
    raw["tcp_transform"] = {"path": str(tf)}
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    cfg = C.load_cell_config(p)
    assert cfg.tcp_transform().translation_m[2] == pytest.approx(0.18)
    raw["tcp_transform"] = {"path": str(tmp_path / "missing.json")}
    p.write_text(json.dumps(raw))
    assert any("tcp_transform" in x for x in C.load_cell_config(p).problems(["ram"]))


def test_crop_below_256_is_refused_as_upscaling(tmp_path):
    raw = bound_cell_raw()
    raw["components"]["ram"]["crop"]["side_px"] = 200
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    problems = C.load_cell_config(p).problems(["ram"])
    assert any("side_px" in x for x in problems)


def test_live_builder_refuses_before_any_donor_import(tmp_path, monkeypatch):
    for mod in list(sys.modules):
        if mod.startswith("src.comms"):
            monkeypatch.delitem(sys.modules, mod)
    example = C.load_cell_config(EXAMPLE_CELL)
    with pytest.raises(C.HardwareConfirmationRequired):
        C.build_live_clients(example, ["ram"], confirm_hardware=False)
    with pytest.raises(C.UnboundConfigError):
        C.build_live_clients(example, ["ram"], confirm_hardware=True)
    assert not any(m.startswith("src.comms") for m in sys.modules)
    raw = bound_cell_raw()
    raw["donor_root"] = str(tmp_path / "nowhere")
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(C.UnboundConfigError):
        C.build_live_clients(C.load_cell_config(p), ["ram"], confirm_hardware=True)
    assert not any(m.startswith("src.comms") for m in sys.modules)


def test_fake_robot_is_fk_consistent_and_ik_reaches_targets(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clients = C.build_sim_clients(cfg)
    robot = clients.robot
    home_tcp = G.fk_tcp_pose6(cfg.home_joints_rad, cfg.tcp_transform())
    assert np.allclose(robot.tcp, home_tcp)
    target = home_tcp.copy()
    target[0] += 0.02
    target[2] += 0.03
    robot.move_linear(target)
    assert np.allclose(robot.tcp[:3], target[:3], atol=1e-5)
    assert np.allclose(G.fk_tcp_pose6(robot.q, cfg.tcp_transform())[:3], target[:3], atol=1e-5)


def test_settle_accepts_after_lag_rejects_slow_drift_and_duplicates(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    clients = C.build_sim_clients(cfg, settle_lag_samples=3, clock=clk)
    clients.robot.move_joints(cfg.home_joints_rad)
    res = C.wait_settled(clients.obs, C.SettleConfig(dq_threshold_rad=2e-3, window_samples=3, min_duration_s=0.05, timeout_s=5.0, poll_s=0.01), clock=clk, sleep=clk.sleep)
    assert res.settled and res.window_duration_s >= 0.05 and res.window_span_rad < 2e-3

    class Drifter:
        """Adjacent steps below threshold, but the window span exceeds it."""

        def __init__(self):
            self.i = 0

        def get_observations(self):
            self.i += 1
            return {"joint_positions": np.array([self.i * 1.5e-3, 0, 0, 0, 0, 0, 0]), "obs_timestamp": clk()}

    res2 = C.wait_settled(Drifter(), C.SettleConfig(dq_threshold_rad=2e-3, window_samples=3, min_duration_s=0.0, timeout_s=0.5, poll_s=0.01), clock=clk, sleep=clk.sleep)
    assert not res2.settled and res2.reason == "timeout"

    class Duplicates:
        """Identical stale samples with a frozen timestamp never count."""

        def get_observations(self):
            return {"joint_positions": np.zeros(7), "obs_timestamp": 5.0}

    res3 = C.wait_settled(Duplicates(), C.SettleConfig(timeout_s=0.3, poll_s=0.01), clock=clk, sleep=clk.sleep)
    assert not res3.settled and res3.reason.startswith("timeout")
    assert res3.samples == 1


def test_stop_and_release_matches_control_mode_and_uncertain_script_motion_is_not_ok(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    robot = C.build_sim_clients(cfg).robot
    r = C.stop_and_release(robot, "vla", sleep=no_sleep)
    assert r.ok and r.primitives == ["servo_stop"] and r.motion_state == "released"
    r = C.stop_and_release(robot, "joystick", sleep=no_sleep)
    assert r.ok and r.primitives == ["speed_stop"]
    r = C.stop_and_release(robot, "script", sleep=no_sleep)
    assert r.ok and r.primitives == [] and r.motion_state == "primitive_returned"
    r = C.stop_and_release(robot, "script", sleep=no_sleep, motion_uncertain=True)
    assert not r.ok and r.primitives == ["stop_linear"] and r.motion_state == "unknown"
    failing = C.FakeRobot([0] * 6, cfg.tcp_transform(), fail_methods={"stop_linear": RuntimeError("rtde dead")})
    h = C.hard_abort(failing)
    assert h.hard and not h.ok and "speed_stop" in h.primitives and "servo_stop" in h.primitives
    assert any(e.startswith("stop_linear:RuntimeError") for e in h.errors)


def _settled(ok: bool) -> C.SettleResult:
    return C.SettleResult(ok, 4, 0.0, 0.0, 0.2, 0.1, "settled" if ok else "timeout", [0] * 6)


def test_go_home_refusals_and_success(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    clients = C.build_sim_clients(cfg, settle_lag_samples=1, clock=clk)
    own = C.MotionOwnership()
    ok_stop = C.StopResult(True, "vla", ["servo_stop"], [], False, "released")
    assert C.go_home(clients.robot, clients.obs, cfg, own, stop_result=ok_stop, pre_settle=_settled(True), authorized=False).reason == "not_authorized"
    hard = C.StopResult(True, "hard_abort", [], [], True, "hard_abort_issued")
    assert "never_auto_home" in C.go_home(clients.robot, clients.obs, cfg, own, stop_result=hard, pre_settle=_settled(True), authorized=True).reason
    bad = C.StopResult(False, "vla", [], ["servo_stop:RuntimeError:x"], False, "unknown")
    assert C.go_home(clients.robot, clients.obs, cfg, own, stop_result=bad, pre_settle=_settled(True), authorized=True).reason.startswith("stop_release_failed")
    uncertain = C.stop_and_release(clients.robot, "script", motion_uncertain=True)
    assert C.go_home(clients.robot, clients.obs, cfg, own, stop_result=uncertain, pre_settle=_settled(True), authorized=True).reason.startswith("stop_release_failed")
    assert C.go_home(clients.robot, clients.obs, cfg, own, stop_result=ok_stop, pre_settle=_settled(False), authorized=True).reason == "not_settled_before_home"
    own.acquire("joystick")
    assert C.go_home(clients.robot, clients.obs, cfg, own, stop_result=ok_stop, pre_settle=_settled(True), authorized=True).reason.startswith("motion_owned_by")
    own.release("joystick")
    assert clients.robot.count("move_joints") == 0
    res = C.go_home(clients.robot, clients.obs, cfg, own, stop_result=ok_stop, pre_settle=_settled(True), authorized=True, clock=clk, sleep=clk.sleep)
    assert res.attempted and res.ok
    mj = [a for m, a in clients.robot.calls if m == "move_joints"]
    assert len(mj) == 1 and np.allclose(mj[0]["joints"], cfg.home_joints_rad)
    assert own.owner == "none"


def test_motion_ownership_is_exclusive():
    own = C.MotionOwnership()
    own.acquire("script")
    with pytest.raises(RuntimeError):
        own.acquire("vla")
    with pytest.raises(RuntimeError):
        own.release("vla")
    own.release("script")
    with pytest.raises(ValueError):
        own.acquire("none")


def test_fresh_observation_uses_buffer_timestamp_and_measured_poses(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    X = cfg.tcp_transform()
    live = C.build_sim_clients(cfg, clock=clk, report_bias_m=[0.001, 0.0, 0.0], report_q_bias_rad=[0.01, 0, 0, 0, 0, 0])
    obs = C.fresh_observation(live.obs, live.cameras, last_wrist_ts=0.0, last_base_ts=0.0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep, robot_for_tcp_raw=live.robot, transform=X)
    assert obs.fresh and obs.freshness["reasons"] == []
    assert obs.state_timestamp_source == "robot_obs_buffer_sample" and obs.state_timestamp is not None
    assert obs.state_timestamp != obs.freshness["requested_lookup_time"]
    assert obs.freshness["ages_measured_after_blocking_reads"] is True
    assert obs.wrist_rgb.shape == (720, 1280, 3) and obs.wrist_rgb.dtype == np.uint8
    # recorded TCP carries the reporting bias; FK label follows the (biased) measured joints
    assert np.isclose(obs.tcp_pose_recorded[0], live.robot.tcp[0] + 0.001)
    assert np.allclose(obs.tcp_pose_fk, G.fk_tcp_pose6(np.array(live.robot.q) + [0.01, 0, 0, 0, 0, 0], X))
    assert obs.tcp_pose6 == obs.tcp_pose_fk


def test_fresh_observation_rejects_frozen_delayed_and_future_timestamps(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    frozen = C.build_sim_clients(cfg, clock=clk, camera_frozen=True)
    obs = C.fresh_observation(frozen.obs, frozen.cameras, last_wrist_ts=frozen.cameras["wrist"].ts, last_base_ts=frozen.cameras["base"].ts, max_wait_s=0.02, max_age_s=0.5, clock=clk, sleep=clk.sleep)
    assert not obs.fresh and "cameras_did_not_advance" in obs.freshness["reasons"]
    # delayed state read: cameras were fresh when read, but the blocking state call took 1 s
    delayed = C.build_sim_clients(cfg, clock=clk, blocking_delay_s=1.0, on_block=clk.advance)
    obs2 = C.fresh_observation(delayed.obs, delayed.cameras, last_wrist_ts=0.0, last_base_ts=0.0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep)
    assert not obs2.fresh
    assert "wrist_age_exceeds_max" in obs2.freshness["reasons"] and "base_age_exceeds_max" in obs2.freshness["reasons"]
    assert obs2.freshness["wrist_age_s"] >= 1.0
    # future camera timestamp is rejected, not treated as negative age
    future = C.build_sim_clients(cfg, clock=clk)
    future.cameras["wrist"].ts = clk.t + 100.0
    future.cameras["wrist"].frozen = True
    obs3 = C.fresh_observation(future.obs, future.cameras, last_wrist_ts=0.0, last_base_ts=0.0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep)
    assert not obs3.fresh and "wrist_timestamp_in_future" in obs3.freshness["reasons"]


def test_bind_native_tcp_transform_recovers_the_controller_convention():
    X = G.FixedTcpTransform("truth", (0.01, -0.02, 0.17), (0.0, 0.0, 0.3))
    q = [-1.6, -1.8, -1.2, -1.7, 1.57, 3.09]
    tcp = G.fk_tcp_pose6(q, X)
    bound = C.bind_native_tcp_transform(q, tcp, transform_id="bound", source_note="test")
    assert np.allclose(bound.translation_m, X.translation_m, atol=1e-9)
    assert np.allclose(bound.rotvec_rad, X.rotvec_rad, atol=1e-9)


def test_journal_is_durable_jsonl(tmp_path):
    j = C.Journal(tmp_path / "j.jsonl", clock=FakeClock())
    j.write("a", x=1)
    j.write("b", arr=np.array([1.0, 2.0]), flag=np.bool_(True))
    lines = (tmp_path / "j.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["arr"] == [1.0, 2.0]


def test_fake_joystick_owner_moves_robot_and_closes(tmp_path):
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clients = C.build_sim_clients(cfg)
    j = C.Journal(tmp_path / "j.jsonl")
    owner = C.FakeJoystickOwner(clients.robot, moves=[([0.02, 0, 0, 0, 0, 0], 0.5)])
    x0 = clients.robot.tcp[0]
    receipt = owner.run_until_finish(C.ScriptedOperator(), j)
    assert receipt["finish_event"] == "finish_recording" and owner.closed and not owner.enabled
    assert clients.robot.tcp[0] > x0 + 0.005
    assert clients.robot.count("command_cartesian_velocity") >= 1
    aborting = C.FakeJoystickOwner(clients.robot, moves=[([0.02, 0, 0, 0, 0, 0], 0.5)])
    with pytest.raises(C.HardAbortRequested):
        aborting.run_until_finish(C.ScriptedOperator(keys_by_poll={0: "q"}), j)
    assert aborting.closed


def test_fresh_observation_rejects_a_frozen_rtde_receive_clock(tmp_path):
    # the live robot server reports rtde_stale_s: host seconds since the controller's RTDE clock last advanced;
    # a frozen clock (ur_rtde 1.6 "End of file") means every joint/TCP getter returns the last value
    cfg = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    live = C.build_sim_clients(cfg, clock=clk)
    for c in (live.obs, live.robot):
        c.rtde_stale_s = 2.0
    obs = C.fresh_observation(live.obs, live.cameras, last_wrist_ts=0.0, last_base_ts=0.0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep)
    assert not obs.fresh and [r for r in obs.freshness["reasons"] if r.startswith("rtde_receive_frozen_")] and obs.freshness["rtde_stale_s"] == 2.0
    ok = C.build_sim_clients(cfg, clock=clk)
    assert C.fresh_observation(ok.obs, ok.cameras, last_wrist_ts=0.0, last_base_ts=0.0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep).fresh


def test_wait_settled_refuses_a_frozen_rtde_receive_stream():
    class Frozen:  # identical joints forever, the live server saying its RTDE clock stopped 2 s ago
        def get_observations(self):
            return {"joint_positions": np.zeros(7), "rtde_stale_s": 2.0}

    clk = FakeClock()
    res = C.wait_settled(Frozen(), C.SettleConfig(timeout_s=1.0, poll_s=0.01), clock=clk, sleep=clk.sleep)
    assert not res.settled and res.reason.startswith("rtde_receive_frozen_")


def test_fake_robot_gripper_holding_caps_the_actual_position_and_async_moves_report_the_commanded_pose():
    r = C.FakeRobot([-1.6216805616961878, -1.799464841882223, -1.1951805353164673, -1.7182165584959925, 1.5696913003921509, 3.0913891792297363],
                    G.FixedTcpTransform("t", (0.0, 0.0, 0.18), (0.0, 0.0, 0.0), "test"))
    r.set_gripper(230)
    assert r.gripper_holding_raw is None and r.get_actual_gripper_pos() == 230  # nothing held: the fingers close fully
    r.gripper_holding_raw = 200
    assert r.get_actual_gripper_pos() == 200
    r.set_gripper(3)
    assert r.get_actual_gripper_pos() == 3  # open: min(commanded, holding)
    target = list(r.tcp); target[2] += 0.05
    r.move_linear(pose=np.asarray(target), speed=0.15, accel=0.04, asynchronous=True)
    assert np.allclose(r.get_tcp_pose_raw()[:3], target[:3], atol=1e-5)
    target2 = list(target); target2[0] += 0.03
    r.move_linear_path([target2 + [0.15, 0.04, 0.0]], asynchronous=True)
    assert np.allclose(r.get_tcp_pose_raw()[:3], target2[:3], atol=1e-5)
