"""Terminal-heavy probe tests with fake robot/cameras/policy (no sockets, no model)."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import capture as CAP
from frontier_disassembly import cell as C
from frontier_disassembly import geometry as G
from frontier_disassembly import probe as P
from frontier_disassembly.experiment_a import DEFAULT_DONOR_ROOT
from frontier_disassembly.geometry import COMPONENTS
from test_cell import FakeClock, no_sleep, write_bound_cell

REPO = Path(__file__).resolve().parents[1]
PROBE_CFG = REPO / "configs" / "terminal_heavy.json"
DONOR_VLA_AGENT = DEFAULT_DONOR_ROOT / "src" / "agents" / "vla_agent.py"
DONOR_TASKS = DEFAULT_DONOR_ROOT / "src" / "stage_b_pre" / "config.py"
PARENT_SERVER = REPO / "src" / "frontier_disassembly" / "terminal_heavy_server.py"
PY = sys.executable
EXPECTED = P.ProbeConfig(json.loads(PROBE_CFG.read_text())).expected_server_metadata()


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    return subprocess.run([PY, "-m", "frontier_disassembly.probe", *args], capture_output=True, text=True, env=env, cwd=str(REPO))


def probe_cfg_path(tmp_path: Path, port: int | str = 8000, **runtime_overrides) -> Path:
    raw = json.loads(PROBE_CFG.read_text())
    raw["policy_server"]["port"] = port
    raw["runtime_profile"].update(runtime_overrides)
    raw["task_registry_path"] = str(DONOR_TASKS)
    if not DONOR_TASKS.exists():
        fixture = tmp_path / "task_registry.py"
        fixture.write_text('TASK_INSTRUCTIONS = {"cpu": "cpu task", "ram": "Extract the closest visible RAM stick and place it inside the blue area as a high value component.", "cpu_fan": "fan task", "connector": "connector task", "graphic_card": "gpu task"}\n')
        raw["task_registry_path"] = str(fixture)
    p = tmp_path / "probe.json"
    p.write_text(json.dumps(raw))
    return p


def fake_policy(**kw) -> P.FakePolicy:
    return P.FakePolicy(EXPECTED, **kw)


def test_cli_help_and_show_config_flags_unbound_port_then_passes_when_bound(tmp_path):
    assert run_cli("--help").returncode == 0
    r = run_cli("show-config", "--config", str(PROBE_CFG))
    assert r.returncode == 2
    out = json.loads(r.stdout)
    assert out["problems"] and all("policy_server.port" in p for p in out["problems"])
    assert out["model_id"] == "terminal_stop_heavy__cont9999_u10000"
    assert out["gripper_cap_profile"]["stop_band_protected"] is True
    r = run_cli("show-config", "--config", str(probe_cfg_path(tmp_path)))
    assert r.returncode == 0 and json.loads(r.stdout)["problems"] == []
    assert json.loads(r.stdout)["expected_server_metadata"]["action_horizon"] == 10


def test_show_config_asset_check_is_read_only_and_does_not_claim_served_identity():
    cfg = P.load_probe_config(PROBE_CFG)
    res = P.check_assets(cfg)
    assert res["proves_served_identity"] is False
    if res["norm_stats_exists"]:
        assert res["norm_sha256_matches"] is True
    else:
        pytest.skip("norm asset not present on this machine")


@pytest.mark.skipif(not PARENT_SERVER.exists(), reason="parent server file absent")
def test_expected_identity_matches_parent_server_constants():
    tree = ast.parse(PARENT_SERVER.read_text())
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    assert consts["MODEL_ID"] == EXPECTED["model_id"]
    assert consts["CONFIG"] == EXPECTED["config"]
    assert consts["NORM_SHA"] == EXPECTED["norm_sha256"]
    src = PARENT_SERVER.read_text()
    for key in P.IDENTITY_FIELDS:
        assert f"'{key}'" in src, key  # the server publishes every field the probe requires


def test_verify_served_identity_detects_mismatch_and_missing():
    cfg = P.load_probe_config(PROBE_CFG)
    assert P.verify_served_identity(dict(EXPECTED), cfg) == []
    wrong = {**EXPECTED, "model_id": "vanilla_sft_other_model"}
    assert any(m.startswith("model_id") for m in P.verify_served_identity(wrong, cfg))
    missing = {k: v for k, v in EXPECTED.items() if k != "norm_sha256"}
    assert any("norm_sha256: missing" in m for m in P.verify_served_identity(missing, cfg))
    assert P.verify_served_identity(None, cfg) == ["server published no metadata"]


@pytest.mark.skipif(not DONOR_TASKS.exists(), reason="donor task registry absent")
def test_task_registry_is_read_from_donor_without_import_and_by_name():
    before = set(sys.modules)
    reg = P.load_task_registry(DONOR_TASKS)
    assert set(reg) == set(COMPONENTS)
    assert "closest visible RAM stick" in reg["ram"]
    assert list(reg)[0] != "ram"  # prompts are keyed by component name, never by position
    assert "src.stage_b_pre.config" not in set(sys.modules) - before


@pytest.mark.skipif(not DONOR_VLA_AGENT.exists(), reason="donor vla_agent absent")
def test_native_stop_rules_match_donor_stop_params_per_component():
    tree = ast.parse(DONOR_VLA_AGENT.read_text())
    params = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STOP_PARAMS" for t in node.targets):
            params = ast.literal_eval(node.value)
    assert params is not None
    cfg = P.load_probe_config(PROBE_CFG)
    for comp in COMPONENTS:
        donor = params.get(comp, params["default"])
        rule = cfg.stop_rule(comp)
        assert (rule.n_consec, rule.delta_thresh, rule.grip_thresh) == (donor["n_consec"], donor["delta_thresh"], donor["grip_thresh"]), comp
    assert cfg.stop_rule("cpu").grip_thresh == 0.97 and cfg.stop_rule("ram").n_consec == 5


def test_check_native_stop_rule_semantics():
    q = np.zeros(6)
    ram = P.NativeStopRule(5, 8e-3, 0.95)
    chunk = np.zeros((10, 7))
    chunk[:, 6] = 0.96
    assert P.check_native_stop(chunk, q, ram)
    chunk4 = chunk.copy()
    chunk4[4:, 0] = 0.05
    assert not P.check_native_stop(chunk4, q, ram)
    low = chunk.copy()
    low[:, 6] = 0.95
    assert not P.check_native_stop(low, q, ram)
    cpu = P.NativeStopRule(3, 4e-3, 0.97)
    assert not P.check_native_stop(chunk, q, cpu)
    chunk[:, 6] = 0.98
    assert P.check_native_stop(chunk, q, cpu)


def test_stop_band_is_withheld_for_every_profile_and_component():
    cfg = P.load_probe_config(PROBE_CFG)
    band = np.array([0, 0, 0, 0, 0, 0, 0.99])
    for name in cfg.raw["gripper_cap_profiles"]:
        if name.startswith("_"):
            continue
        p = cfg.raw["gripper_cap_profiles"][name]
        prof = P.GripperCapProfile(name, bool(p["approach_cap_enabled"]), float(p["value_norm"]), float(p["stop_band_lower_norm"]), tuple(p["components"]))
        for comp in COMPONENTS:
            held, info, last = P.apply_gripper_cap(band, comp, prof, 0.3)
            assert held[6] == 0.3 and info["stop_band_held"] and last == 0.3, (name, comp)
            edge, info, _ = P.apply_gripper_cap(np.array([0, 0, 0, 0, 0, 0, 240 / 255]), comp, prof, 0.1)
            assert edge[6] == 0.1 and info["stop_band_held"], (name, comp)


def test_approach_cap_profiles_and_exemptions():
    cfg = P.load_probe_config(PROBE_CFG)
    prof = cfg.gripper_cap()
    assert prof.name == "historical_160" and np.isclose(prof.value_norm, 160 / 255) and prof.approach_cap_enabled
    capped, info, last = P.apply_gripper_cap(np.array([0, 0, 0, 0, 0, 0, 0.9]), "ram", prof, 0.0)
    assert np.isclose(capped[6], 160 / 255) and info["cap_applied"]
    cpu, info, _ = P.apply_gripper_cap(np.array([0, 0, 0, 0, 0, 0, 0.9]), "cpu", prof, 0.0)
    assert cpu[6] == 0.9 and info["reason"].startswith("component_exempt")
    below, info, _ = P.apply_gripper_cap(np.array([0, 0, 0, 0, 0, 0, 0.5]), "ram", prof, 0.0)
    assert below[6] == 0.5 and info["reason"] == "raw_below_cap"
    nocap = P.GripperCapProfile("no_approach_cap", False, 1.0, 240 / 255, ())
    raw, info, _ = P.apply_gripper_cap(np.array([0, 0, 0, 0, 0, 0, 0.9]), "ram", nocap, 0.0)
    assert raw[6] == 0.9 and info["reason"] == "approach_cap_disabled" and info["stop_band_protected"] is True
    # a profile that tries to switch off STOP-band protection is refused
    raw_cfg = json.loads(PROBE_CFG.read_text())
    raw_cfg["gripper_cap_profiles"]["unsafe"] = {"approach_cap_enabled": False, "value_norm": 1.0, "stop_band_lower_norm": 0.94, "components": [], "stop_band_protected": False}
    raw_cfg["runtime_profile"]["gripper_cap_profile"] = "unsafe"
    with pytest.raises(C.UnboundConfigError):
        P.ProbeConfig(raw_cfg).gripper_cap()


def test_clamp_joint_delta():
    t, changed = P.clamp_joint_delta(np.array([0.2, 0, 0, 0, 0, 0, 1.5]), np.zeros(6), 0.05)
    assert changed and np.isclose(t[0], 0.05) and t[6] == 1.0


def test_policy_request_has_only_native_keys(tmp_path):
    cell = C.load_cell_config(write_bound_cell(tmp_path))
    clk = FakeClock()
    clients = C.build_sim_clients(cell, clock=clk)
    obs = C.fresh_observation(clients.obs, clients.cameras, last_wrist_ts=0, last_base_ts=0, max_wait_s=0.5, max_age_s=0.5, clock=clk, sleep=clk.sleep)
    req = P.build_policy_request(obs, "prompt")
    assert set(req) == set(P.POLICY_REQUEST_KEYS)
    assert req["observation/image"].shape == (256, 256, 3) and req["observation/wrist_image"].shape == (256, 256, 3)
    assert req["observation/state"].shape == (7,)


def _run(tmp_path, *, mode="ordinary", component="ram", policy=None, operator=None, extra=(), sim_overrides=None, reference=None, run_id=None, max_steps=25, owner_factory=None, cell_path=None, clk=None):
    clk = clk or FakeClock()
    cell_path = cell_path or write_bound_cell(tmp_path)
    cfg = probe_cfg_path(tmp_path, max_steps=max_steps)
    run_id = run_id or f"probe_{component}_{mode}"
    args = ["run", "--config", str(cfg), "--cell", str(cell_path), "--component", component, "--mode", mode, "--run-root", str(tmp_path / "runs"), "--run-id", run_id, "--sim", *extra]
    if reference:
        args += ["--reference", str(reference)]
    rc = P.main(args, operator=operator or C.ScriptedOperator(), clock=clk, sleep=clk.sleep, policy=policy, joystick_owner_factory=owner_factory, sim_overrides=sim_overrides)
    run_dir = tmp_path / "runs" / run_id
    tpath = run_dir / "trials" / f"{run_id}__trial000" / "trial.json"
    trial = json.loads(tpath.read_text()) if tpath.exists() else None
    return rc, run_dir, trial, clk, cell_path


def test_served_identity_mismatch_refuses_before_any_motion(tmp_path):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    cfg = probe_cfg_path(tmp_path)
    run_dir = tmp_path / "runs" / "wrong"
    run_dir.mkdir(parents=True)
    j = C.Journal(run_dir / "journal.jsonl", clock=clk)
    rt = CAP.make_runtime(cell, ["ram"], sim=True, live=False, confirm_hardware=False, journal=j, clock=clk, sleep=clk.sleep)
    wrong = P.FakePolicy({**EXPECTED, "model_id": "vanilla_sft_other_model"}, mode="hold")
    with pytest.raises(C.UnboundConfigError):
        P.run_session(rt, probe=P.load_probe_config(cfg), component="ram", mode="ordinary", trials=1, run_dir=run_dir, run_id="wrong", policy=wrong, reference=None, joystick_owner_factory=None, home_after=True, save_all_native=False)
    motion = {m for m, _ in rt.clients.robot.calls} & {"move_joints", "move_linear", "command_joint_state", "command_cartesian_velocity", "set_gripper"}
    assert motion == set()
    identity = json.loads((run_dir / "served_identity.json").read_text())
    assert identity["verified"] is False and identity["mismatches"]
    # CLI route
    rc, run_dir2, trial, _, _ = _run(tmp_path, extra=["--sim-policy", "wrong_identity"], run_id="wrong_cli")
    assert rc == 2 and trial is None


def test_ordinary_trial_native_stop_from_raw_chunk_and_terminal_record(tmp_path):
    policy = fake_policy(mode="hold", stop_after_queries=2)
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=policy, extra=["--home-after"])
    assert rc == 0
    assert trial["stop_source"] == "model_stop_token" and trial["native_stop_fired"] is True
    assert trial["no_skill_executed"] is True and trial["hidden_reference_fed_to_policy"] is False
    tdir = run_dir / "trials" / trial["trial_id"]
    rows = [json.loads(l) for l in (tdir / "action_trace.jsonl").read_text().splitlines()]
    queries = [r for r in rows if r["type"] == "policy_query"]
    executed = [r for r in rows if r["type"] == "executed_action"]
    assert len(queries) == 3 and queries[-1]["native_stop_result"] is True
    assert queries[-1]["max_raw_gripper"] == pytest.approx(0.99)  # raw > STOP band preserved before any cap
    assert len(executed) == 20
    assert all(r["raw_action"][6] == pytest.approx(0.5) for r in executed)
    assert all(r["gripper_cap"]["profile"] == "historical_160" for r in executed)
    term = json.loads((tdir / "terminal_record.json").read_text())
    assert term["schema_version"] == "judge_capture.v1" and term["phase"] == "terminal_probe_state"
    assert term["geometry"] == {"value": None, "reason": "reference_unbound"}
    assert term["provenance"]["manual_stop_is_not_native_stop"] is True
    assert term["tcp_pose_source"] == CAP.LABEL_POSE_SOURCE
    assert (run_dir / "terminal_records.jsonl").exists()
    assert trial["stop"]["ok"] and trial["stop"]["primitives"] == ["servo_stop"]
    assert trial["home"]["attempted"] and trial["home"]["ok"]
    assert all(r["_keys"] == sorted(P.POLICY_REQUEST_KEYS) for r in policy.requests)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["served_identity"]["verified"] is True


def test_joystick_near_has_no_home_between_positioning_and_inference(tmp_path):
    policy = fake_policy(mode="hold", stop_after_queries=1)
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    cfg = probe_cfg_path(tmp_path, max_steps=25)
    run_dir = tmp_path / "runs" / "near"
    run_dir.mkdir(parents=True)
    j = C.Journal(run_dir / "journal.jsonl", clock=clk)
    rt = CAP.make_runtime(cell, ["ram"], sim=True, live=False, confirm_hardware=False, journal=j, clock=clk, sleep=clk.sleep)
    owner = C.FakeJoystickOwner(rt.clients.robot, moves=[([0.02, 0.0, 0, 0, 0, 0], 0.5)])
    outcomes = P.run_session(rt, probe=P.load_probe_config(cfg), component="ram", mode="joystick_near", trials=1, run_dir=run_dir, run_id="near", policy=policy, reference=None, joystick_owner_factory=lambda: owner, home_after=False, save_all_native=False)
    out = outcomes[0]
    assert out.stop_source == "model_stop_token"
    assert out.joystick_receipt["joystick_owner_closed"] is True and owner.closed
    calls = [m for m, _ in rt.clients.robot.calls]
    last_joy = max(i for i, m in enumerate(calls) if m == "command_cartesian_velocity")
    first_vla = min(i for i, m in enumerate(calls) if m == "command_joint_state")
    assert last_joy < first_vla
    assert "move_joints" not in calls[last_joy:first_vla]  # no HOME between near positioning and inference
    assert "speed_stop" in calls[last_joy:first_vla]  # joystick owner closed (speedL cleared) before VLA
    start = json.loads((run_dir / "trials" / "near__trial000" / "start_state.json").read_text())
    home_tcp = G.fk_tcp_pose6(cell.home_joints_rad, cell.tcp_transform())
    assert start["tag"] == "fresh_measured_start" and start["mode"] == "joystick_near"
    assert start["tcp_pose_recorded"][0] > home_tcp[0] + 0.005  # start differs from HOME
    events = [e["event"] for e in j.events]
    assert events.index("joystick_owner_closed") < events.index("fresh_measured_start")


def test_stop_band_hold_is_seeded_from_measured_start_gripper(tmp_path):
    """A reserved (>=240/255) row that does not trigger native STOP must hold the
    gripper where the measured start left it, not at the profile's zero seed."""
    from test_cell import bound_cell_raw

    raw = bound_cell_raw()
    raw["home"]["gripper_pos"] = 51  # start gripper 51/255 = 0.2
    cell_path = tmp_path / "cell_g.json"
    cell_path.write_text(json.dumps(raw))
    # reserved gripper value but moving joints -> native rule (delta <= 8e-3) does not fire
    chunk = np.zeros((10, 7))
    chunk[:, :6] = np.array(raw["home"]["joints_rad"]) + 0.05
    chunk[:, 6] = 0.99
    policy = fake_policy(chunks=[chunk])
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=policy, max_steps=5, cell_path=cell_path)
    assert rc == 0 and trial["native_stop_fired"] is False
    rows = [json.loads(l) for l in (run_dir / "trials" / trial["trial_id"] / "action_trace.jsonl").read_text().splitlines()]
    executed = [r for r in rows if r["type"] == "executed_action"]
    assert executed and all(r["gripper_cap"]["stop_band_held"] for r in executed)
    assert all(r["post_gripper_cap_action"][6] == pytest.approx(51 / 255, abs=1e-6) for r in executed)
    assert all(r["raw_action"][6] == pytest.approx(0.99) for r in executed)
    events = [json.loads(l) for l in (run_dir / "journal.jsonl").read_text().splitlines()]
    seed = next(e for e in events if e["event"] == "stop_band_hold_seed")
    assert seed["source"] == "fresh_measured_start_gripper" and seed["value_norm"] == pytest.approx(51 / 255, abs=1e-6)


def test_ordinary_start_is_home_and_differs_from_near_start(tmp_path):
    rc, run_dir, trial, _, cell_path = _run(tmp_path, policy=fake_policy(mode="hold", stop_after_queries=1))
    cell = C.load_cell_config(cell_path)
    start = json.loads((run_dir / "trials" / trial["trial_id"] / "start_state.json").read_text())
    home_tcp = G.fk_tcp_pose6(cell.home_joints_rad, cell.tcp_transform())
    assert np.allclose(start["tcp_pose_recorded"], home_tcp, atol=1e-9)
    assert start["mode"] == "ordinary"


def test_reference_is_evaluator_only_and_never_enters_policy_request(tmp_path):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    ref = tmp_path / "ref.json"
    assert CAP.main(["teach-reference", "--cell", str(cell_path), "--component", "ram", "--reference-id", "G_eval", "--out", str(ref), "--sim"], clock=clk, sleep=clk.sleep) == 0
    policy = fake_policy(mode="drift", stop_after_queries=1)
    cfg = probe_cfg_path(tmp_path, max_steps=40)
    rc = P.main(["run", "--config", str(cfg), "--cell", str(cell_path), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs"), "--run-id", "evalref", "--reference", str(ref), "--sim"], operator=C.ScriptedOperator(), clock=clk, sleep=clk.sleep, policy=policy)
    assert rc == 0
    trial = json.loads((tmp_path / "runs" / "evalref" / "trials" / "evalref__trial000" / "trial.json").read_text())
    gs = trial["geometry_summary"]
    assert gs["evaluator_only"] is True and gs["reference_id"] == "G_eval"
    assert "minimum_translation_error_m" in gs and "terminal" in gs and "eligible_inspection_errors" in gs
    for req in policy.requests:
        assert req["_keys"] == sorted(P.POLICY_REQUEST_KEYS)
        assert not any("ref" in k or "goal" in k or "target" in k for k in req["_keys"])
    manifest = json.loads((tmp_path / "runs" / "evalref" / "run_manifest.json").read_text())
    assert manifest["reference_role"] == "evaluator_only_never_policy_input"
    term = json.loads((tmp_path / "runs" / "evalref" / "trials" / "evalref__trial000" / "terminal_record.json").read_text())
    assert term["geometry"]["translation_error_m"] >= 0.0 and term["reference_id"] == "G_eval"
    assert term["geometry"]["label_pose_source"] == CAP.LABEL_POSE_SOURCE


def test_manual_stop_is_not_native_stop(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), operator=C.ScriptedOperator(keys_by_poll={3: "s"}), extra=["--home-after"])
    assert rc == 0
    assert trial["stop_source"] == "manual_stop" and trial["native_stop_fired"] is False
    assert trial["interventions"][0]["type"] == "operator_s_manual_stop"
    assert trial["home"]["attempted"]


def test_q_hard_abort_no_terminal_capture_no_home(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), operator=C.ScriptedOperator(keys_by_poll={2: "q"}), extra=["--home-after"])
    assert rc == 3
    assert trial["stop_source"] == "unsafe_abort" and trial["hard_abort"] is True
    assert trial["home"]["attempted"] is False
    assert trial["geometry_summary"]["reason"] == "hard_abort_no_terminal_capture"
    assert not (run_dir / "trials" / trial["trial_id"] / "terminal_record.json").exists()
    events = [json.loads(l) for l in (run_dir / "journal.jsonl").read_text().splitlines()]
    assert any(e["event"] == "hard_abort" for e in events)
    assert any(e["event"] == "session_halt" for e in events)


def test_failed_servo_release_blocks_home_and_retains_ownership(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold", stop_after_queries=1), extra=["--home-after"], sim_overrides={"fail_methods": {"servo_stop": RuntimeError("servoStop failed")}})
    assert trial["stop_source"] == "model_stop_token"
    assert trial["stop"]["ok"] is False
    assert trial["home"]["attempted"] is False and trial["home"]["reason"].startswith("stop_release_failed")
    events = [json.loads(l) for l in (run_dir / "journal.jsonl").read_text().splitlines()]
    assert any(e["event"] == "ownership_retained_unparked" for e in events)


def test_stale_observations_never_dispatch_and_end_as_fault(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), sim_overrides={"camera_frozen": True}, extra=["--home-after"])
    assert rc == 3
    assert trial["fault"] and ("not fresh" in trial["fault"] or trial["stop_source"] == "stale_observation_fault")
    assert trial["home"]["attempted"] is False
    tdir = run_dir / "trials" / trial["trial_id"]
    if (tdir / "action_trace.jsonl").exists():
        rows = [json.loads(l) for l in (tdir / "action_trace.jsonl").read_text().splitlines()]
        assert not any(r["type"] == "executed_action" for r in rows)


def test_robot_dispatch_fault_marks_motion_unknown_and_blocks_home(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), extra=["--home-after"], sim_overrides={"fail_methods": {"command_joint_state": RuntimeError("ZMQ timeout")}})
    assert rc == 3 and trial["stop_source"] == "robot_fault"
    assert trial["stop"]["ok"] is False and trial["home"]["attempted"] is False


def test_policy_fault_ends_trial_without_home(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(fail_at_query=1), extra=["--home-after"])
    assert rc == 3 and trial["stop_source"] == "policy_fault" and trial["fault"].startswith("policy_fault")
    assert trial["home"]["attempted"] is False


def test_timeout_dispatches_then_records_terminal(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), max_steps=12)
    assert rc == 0 and trial["stop_source"] == "timeout" and trial["steps"] == 12
    tdir = run_dir / "trials" / trial["trial_id"]
    rows = [json.loads(l) for l in (tdir / "action_trace.jsonl").read_text().splitlines()]
    assert sum(1 for r in rows if r["type"] == "executed_action") == 12
    assert (tdir / "terminal_record.json").exists()
    assert trial["home"]["attempted"] is False  # not authorized without --home-after


@pytest.mark.parametrize("component", COMPONENTS)
def test_each_component_uses_its_own_prompt_and_stop_rule(tmp_path, component):
    rc, run_dir, trial, _, _ = _run(tmp_path, component=component, policy=fake_policy(mode="hold", stop_after_queries=1), max_steps=15)
    assert rc == 0, trial
    cfg = P.load_probe_config(PROBE_CFG)
    assert trial["native_stop_rule"] == cfg.stop_rule(component).to_dict()
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    reg = P.load_task_registry(json.loads(probe_cfg_path(tmp_path).read_text())["task_registry_path"])
    assert manifest["prompt"] == reg[component]
    assert trial["stop_source"] == "model_stop_token"


def test_live_gate_refuses_before_clients_and_policy(tmp_path):
    cell_example = REPO / "configs" / "cell.example.json"
    bound_probe = probe_cfg_path(tmp_path)
    r = run_cli("run", "--config", str(bound_probe), "--cell", str(cell_example), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs"), "--live")
    assert r.returncode == 2 and "REFUSED" in r.stderr
    r = run_cli("run", "--config", str(bound_probe), "--cell", str(cell_example), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs"), "--live", "--confirm-hardware")
    assert r.returncode == 2 and "unbound" in r.stderr.lower()
    # the shipped probe config itself refuses until the server port is bound
    r = run_cli("run", "--config", str(PROBE_CFG), "--cell", str(write_bound_cell(tmp_path)), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs_p"), "--sim")
    assert r.returncode == 2 and "policy_server.port" in r.stderr
    called = []

    def builder(*a, **k):
        called.append(1)
        raise AssertionError("must not build live clients")

    rc = P.main(["run", "--config", str(bound_probe), "--cell", str(write_bound_cell(tmp_path)), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs2"), "--live"], live_builder=builder)
    assert rc == 2 and called == []


def test_no_skill_or_freedrive_calls_in_any_probe_mode(tmp_path):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    cfg = probe_cfg_path(tmp_path, max_steps=15)
    for mode in P.MODES:
        run_dir = tmp_path / "runs" / mode
        run_dir.mkdir(parents=True)
        j = C.Journal(run_dir / "journal.jsonl", clock=clk)
        rt = CAP.make_runtime(cell, ["ram"], sim=True, live=False, confirm_hardware=False, journal=j, clock=clk, sleep=clk.sleep)
        owner_factory = (lambda: C.FakeJoystickOwner(rt.clients.robot, moves=[([0.01, 0, 0, 0, 0, 0], 0.2)])) if mode == "joystick_near" else None
        P.run_session(rt, probe=P.load_probe_config(cfg), component="ram", mode=mode, trials=1, run_dir=run_dir, run_id=mode, policy=fake_policy(mode="hold", stop_after_queries=1), reference=None, joystick_owner_factory=owner_factory, home_after=True, save_all_native=False)
        methods = {m for m, _ in rt.clients.robot.calls}
        forbidden = {"move_linear_path", "set_freedrive_mode", "move_linear"}
        assert not (methods & forbidden), methods & forbidden


# ---------------------------------------------------------------------------
# Dispatch boundaries (final blockers)
# ---------------------------------------------------------------------------


def test_live_policy_wire_is_bounded_speaks_msgpack_numpy_and_really_closes():
    actions = np.zeros((10, 7))
    actions[:, 6] = 0.5
    wire = P.FakeWire(EXPECTED, responses=[P.wire_packb({"actions": actions}), P.wire_packb({"actions": actions}), None])
    pol = P.LiveOpenPIPolicy("127.0.0.1", 8000, connect_timeout_s=1.0, metadata_timeout_s=3.0, warmup_timeout_s=50.0, infer_timeout_s=2.0, connector=lambda uri, t: wire)
    assert pol.uri == "ws://127.0.0.1:8000"
    assert pol.metadata() == EXPECTED
    assert wire.recv_timeouts == [3.0]  # bounded metadata wait
    req = {"observation/image": np.zeros((256, 256, 3), np.uint8), "observation/wrist_image": np.zeros((256, 256, 3), np.uint8), "observation/state": np.arange(7, dtype=np.float32), "prompt": "p"}
    out = pol.infer(req)
    assert out.shape == (10, 7) and out[0, 6] == 0.5
    decoded = P.wire_unpackb(wire.sent[0])
    assert set(decoded) == set(P.POLICY_REQUEST_KEYS)
    assert decoded["observation/state"].dtype == np.float32 and decoded["observation/image"].shape == (256, 256, 3)
    assert wire.recv_timeouts[1] == 50.0  # cold start
    pol.infer(req)
    assert wire.recv_timeouts[2] == 2.0  # ordinary inference bound
    with pytest.raises(P.PolicyTimeout):
        pol.infer(req)  # third response never arrives
    assert wire.closed and pol.closed and pol.last_error.startswith("infer:TimeoutError")
    with pytest.raises(ConnectionError):
        pol.infer(req)  # a late response can never be consumed later
    pol.close()
    pol.close()  # idempotent
    # server text error is a protocol error and closes the connection
    wire2 = P.FakeWire(EXPECTED, responses=["Traceback: boom"])
    pol2 = P.LiveOpenPIPolicy("127.0.0.1", 8000, connector=lambda uri, t: wire2)
    pol2.metadata()
    with pytest.raises(RuntimeError):
        pol2.infer(req)
    assert wire2.closed
    # metadata hang and connect failure are bounded errors, not infinite waits
    wire3 = P.FakeWire(None, responses=[None])
    pol3 = P.LiveOpenPIPolicy("127.0.0.1", 8000, connector=lambda uri, t: wire3)
    with pytest.raises(P.PolicyTimeout):
        pol3.metadata()
    assert wire3.closed

    def refuse(uri, t):
        raise ConnectionRefusedError("down")

    with pytest.raises(P.PolicyTimeout):
        P.LiveOpenPIPolicy("127.0.0.1", 8000, connector=refuse).metadata()


def test_operator_stop_arriving_during_infer_is_not_overridden_by_native_stop(tmp_path):
    clk = FakeClock()
    operator = C.ScriptedOperator()
    cell_path = write_bound_cell(tmp_path)
    cfg = probe_cfg_path(tmp_path, max_steps=20)
    home = json.loads(cell_path.read_text())["home"]["joints_rad"]
    stop_chunk = np.zeros((10, 7))
    stop_chunk[:, :6] = home
    stop_chunk[:, 6] = 0.99  # a native STOP chunk

    def q_during_infer(n: int) -> None:
        operator.keys_by_poll[operator.polls] = "q"  # the key is queued while infer blocks

    policy = fake_policy(chunks=[stop_chunk], infer_side_effect=q_during_infer)
    rc = P.main(["run", "--config", str(cfg), "--cell", str(cell_path), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs"), "--run-id", "q_in_infer", "--home-after", "--sim"], operator=operator, clock=clk, sleep=clk.sleep, policy=policy)
    trial = json.loads((tmp_path / "runs" / "q_in_infer" / "trials" / "q_in_infer__trial000" / "trial.json").read_text())
    assert rc == 3 and trial["stop_source"] == "unsafe_abort" and trial["hard_abort"] is True
    assert trial["native_stop_fired"] is False  # the native STOP in that chunk did not override the queued abort
    rows = [json.loads(l) for l in (tmp_path / "runs" / "q_in_infer" / "trials" / "q_in_infer__trial000" / "action_trace.jsonl").read_text().splitlines()]
    q = [r for r in rows if r["type"] == "policy_query"]
    assert q and q[0]["native_stop_result"] is True and q[0]["acted_on"] is False and q[0]["superseded_by"] == "unsafe_abort"
    assert not any(r["type"] == "executed_action" for r in rows)
    assert trial["interventions"][0]["where"] == "after_infer"
    assert trial["home"]["attempted"] is False


def test_slow_inference_makes_source_observation_stale_and_sends_nothing(tmp_path):
    clk = FakeClock()
    policy = fake_policy(mode="hold", infer_side_effect=lambda n: clk.advance(2.0))  # inference takes 2 s
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=policy, clk=clk, max_steps=40, extra=["--home-after"])
    assert rc == 3 and trial["stop_source"] == "stale_observation_fault" and "slow inference" in trial["fault"]
    rows = [json.loads(l) for l in (run_dir / "trials" / trial["trial_id"] / "action_trace.jsonl").read_text().splitlines()]
    refused = [r for r in rows if r["type"] == "dispatch_refused"]
    assert refused and all(r["reason"] == "stale_source_observation" and r["source_observation_age_s"] >= 2.0 for r in refused)
    assert all(not r["acted_on"] and r["superseded_by"] == "stale_source_observation" for r in rows if r["type"] == "policy_query")
    assert not any(r["type"] == "executed_action" for r in rows)
    assert trial["home"]["attempted"] is False


def test_source_age_uses_oldest_producer_timestamp_not_acquisition_time(tmp_path):
    """Frames already 0.4 s old at acquisition plus 0.2 s of inference exceed the 0.5 s
    gate even though the acquisition record itself is only 0.2 s old."""
    clk = FakeClock()
    policy = fake_policy(mode="hold", infer_side_effect=lambda n: clk.advance(0.2))
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=policy, clk=clk, max_steps=40, sim_overrides={"camera_lag_s": 0.4}, extra=["--home-after"])
    assert rc == 3 and trial["stop_source"] == "stale_observation_fault"
    rows = [json.loads(l) for l in (run_dir / "trials" / trial["trial_id"] / "action_trace.jsonl").read_text().splitlines()]
    refused = [r for r in rows if r["type"] == "dispatch_refused"]
    assert refused
    for r in refused:
        assert r["reason"] == "stale_source_observation"
        assert r["source_observation_age_s"] > 0.5  # oldest wrist/base/state sample
        assert r["acquisition_record_age_s"] < 0.5  # record age alone would have passed
    assert not any(r["type"] == "executed_action" for r in rows)
    frames = [json.loads(l) for l in (run_dir / "trials" / trial["trial_id"] / "frames.jsonl").read_text().splitlines()]
    assert all(f["fresh"] for f in frames)  # per-step freshness passed; only the post-inference gate caught it


def test_run_manifest_and_trial_identify_board_and_instance_even_on_hard_abort(tmp_path):
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=fake_policy(mode="hold"), operator=C.ScriptedOperator(keys_by_poll={2: "q"}))
    assert trial["hard_abort"] is True
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["board_id"] == "source_board_A" and manifest["target_instance_id"] == "ram_slot_1"
    assert trial["board_id"] == "source_board_A" and trial["target_instance_id"] == "ram_slot_1"


def test_predicted_command_outside_workspace_is_refused_and_faults(tmp_path):
    from test_cell import bound_cell_raw

    raw = bound_cell_raw()
    cell = C.CellConfig(raw)
    home_tcp = G.fk_tcp_pose6(raw["home"]["joints_rad"], cell.tcp_transform())
    raw["workspace_bounds"] = {"low": [float(v) - 0.002 for v in home_tcp[:3]], "high": [float(v) + 0.002 for v in home_tcp[:3]]}
    cell_path = tmp_path / "cell_ws.json"
    cell_path.write_text(json.dumps(raw))
    policy = fake_policy(mode="drift", step_rad=0.02)  # joint-0 drift moves the TCP ~1 cm per row
    rc, run_dir, trial, _, _ = _run(tmp_path, policy=policy, cell_path=cell_path, max_steps=20, extra=["--home-after"])
    assert rc == 3 and trial["stop_source"] == "dispatch_refused_fault"
    assert trial["fault"].startswith("workspace_refusal:predicted_tcp_outside_workspace")
    rows = [json.loads(l) for l in (run_dir / "trials" / trial["trial_id"] / "action_trace.jsonl").read_text().splitlines()]
    refused = [r for r in rows if r["type"] == "dispatch_refused"]
    assert len(refused) == 1 and refused[0]["reason"] == "predicted_tcp_outside_workspace"
    assert refused[0]["predicted_tcp_fk"] is not None and refused[0]["post_safety_clamp_action"]  # attempted command evidence retained
    assert not any(r["type"] == "executed_action" for r in rows)
    assert trial["home"]["attempted"] is False  # unresolved fault: no HOME


def test_trial_time_budget_stops_dispatch(tmp_path):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    cfg = probe_cfg_path(tmp_path, max_steps=50, trial_time_budget_s=0.35)
    rc = P.main(["run", "--config", str(cfg), "--cell", str(cell_path), "--component", "ram", "--mode", "ordinary", "--run-root", str(tmp_path / "runs"), "--run-id", "budget", "--sim"], operator=C.ScriptedOperator(), clock=clk, sleep=clk.sleep, policy=fake_policy(mode="hold"))
    trial = json.loads((tmp_path / "runs" / "budget" / "trials" / "budget__trial000" / "trial.json").read_text())
    assert rc == 0 and trial["stop_source"] == "budget_exhausted"
    assert trial["steps"] < 50 and trial["interventions"][0]["type"] == "trial_time_budget_exhausted"
