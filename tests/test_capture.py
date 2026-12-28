"""Capture CLI and lifecycle tests with fake transports (no sockets)."""
from __future__ import annotations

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
from frontier_disassembly.geometry import COMPONENTS
from test_cell import FakeClock, bound_cell_raw, no_sleep, write_bound_cell

REPO = Path(__file__).resolve().parents[1]
PLAN_CSV = REPO / "tests" / "data" / "static_pose_candidates.csv"
COLLECTION = REPO / "configs" / "collection.example.json"
PY = sys.executable


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    return subprocess.run([PY, "-m", "frontier_disassembly.capture", *args], capture_output=True, text=True, env=env, cwd=str(REPO))


def make_reference(tmp_path: Path, component: str, cell_path: Path, clk: FakeClock, method: str = "capture_current", owner=None, operator=None, tag: str = "") -> Path:
    out = tmp_path / f"ref_{component}{tag}.json"
    rc = CAP.main(["teach-reference", "--cell", str(cell_path), "--component", component, "--reference-id", f"G_{component}_test", "--out", str(out), "--method", method, "--sim"], operator=operator or C.ScriptedOperator(), clock=clk, sleep=clk.sleep, joystick_owner=owner)
    assert rc == 0
    return out


def make_plan(tmp_path: Path, component: str, cell_path: Path, ref: Path, plan_csv: Path | None = None) -> Path:
    out = tmp_path / f"plan_{Path(ref).stem}.json"
    args = ["plan", "--cell", str(cell_path), "--collection", str(COLLECTION), "--component", component, "--reference", str(ref), "--out", str(out)]
    if plan_csv is not None:
        args += ["--plan-csv", str(plan_csv)]
    assert CAP.main(args) == 0
    return out


def test_cli_help_lists_subcommands():
    r = run_cli("--help")
    assert r.returncode == 0
    for sub in ("bind-tcp", "teach-reference", "plan", "run", "verify"):
        assert sub in r.stdout


def test_cli_refuses_live_without_confirmation_and_without_binding(tmp_path):
    ref = tmp_path / "ref.json"
    r = run_cli("run", "--cell", str(REPO / "configs" / "cell.example.json"), "--collection", str(COLLECTION), "--component", "ram", "--reference", str(ref), "--bound-plan", str(tmp_path / "plan.json"), "--run-root", str(tmp_path / "runs"), "--live")
    assert r.returncode == 2 and "REFUSED" in r.stderr
    r = run_cli("run", "--cell", str(REPO / "configs" / "cell.example.json"), "--collection", str(COLLECTION), "--component", "ram", "--reference", str(ref), "--bound-plan", str(tmp_path / "plan.json"), "--run-root", str(tmp_path / "runs"), "--live", "--confirm-hardware")
    assert r.returncode == 2 and "unbound" in r.stderr.lower()
    # sim also refuses an unbound cell before any fake client is built
    r = run_cli("teach-reference", "--cell", str(REPO / "configs" / "cell.example.json"), "--component", "ram", "--reference-id", "x", "--out", str(tmp_path / "r.json"), "--sim")
    assert r.returncode == 2 and "unbound" in r.stderr.lower()


def test_live_gate_never_reaches_builder_when_unbound(tmp_path):
    called = []

    def builder(*a, **k):
        called.append(1)
        raise AssertionError("live builder must not be called")

    cell = C.load_cell_config(REPO / "configs" / "cell.example.json")
    j = C.Journal(tmp_path / "j.jsonl")
    with pytest.raises(C.HardwareConfirmationRequired):
        CAP.make_runtime(cell, ["ram"], sim=False, live=True, confirm_hardware=False, journal=j, live_builder=builder)
    with pytest.raises(C.UnboundConfigError):
        CAP.make_runtime(cell, ["ram"], sim=False, live=True, confirm_hardware=True, journal=j, live_builder=builder)
    assert called == []


def test_bind_tcp_sim_writes_transform_file_usable_by_cell(tmp_path):
    cell_path = write_bound_cell(tmp_path)
    clk = FakeClock()
    out = tmp_path / "tcp_bound.json"
    rc = CAP.main(["bind-tcp", "--cell", str(cell_path), "--transform-id", "native_tcp_bound_test", "--out", str(out), "--sim"], clock=clk, sleep=clk.sleep)
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["schema_version"] == C.TRANSFORM_SCHEMA and doc["transform_id"] == "native_tcp_bound_test"
    assert doc["self_check"]["translation_m"] < 1e-6
    # the sim controller uses the fixture transform; binding recovers it
    assert np.allclose(doc["translation_m"], [0.0, 0.0, 0.18], atol=1e-6)
    assert doc["bound_from"]["joint_positions"] and doc["bound_from"]["tcp_pose_recorded"]
    raw = bound_cell_raw()
    raw["tcp_transform"] = {"path": str(out)}
    p2 = tmp_path / "cell2.json"
    p2.write_text(json.dumps(raw))
    assert C.load_cell_config(p2).tcp_transform().transform_id == "native_tcp_bound_test"
    assert CAP.main(["bind-tcp", "--cell", str(cell_path), "--transform-id", "x", "--out", str(out), "--sim"], clock=clk, sleep=clk.sleep) == 2  # refuses overwrite


def test_teach_reference_sim_saves_fk_and_recorded_poses_native_images_and_transform(tmp_path):
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    clk = FakeClock()
    ref = make_reference(tmp_path, "ram", cell_path, clk)
    doc = json.loads(ref.read_text())
    assert doc["schema_version"] == CAP.REFERENCE_SCHEMA
    assert doc["tcp_transform"]["transform_id"] == "repaired_tcp_test_v1"
    assert len(doc["joint_positions"]) == 6 and len(doc["tcp_pose_fk"]) == 6 and len(doc["tcp_pose_recorded"]) == 6
    assert doc["label_pose_source"] == CAP.LABEL_POSE_SOURCE
    assert np.allclose(doc["tcp_pose_fk"], G.fk_tcp_pose6(doc["joint_positions"], cell.tcp_transform()))
    assert doc["fk_vs_recorded"]["translation_m"] < 1e-6  # unbiased sim controller agrees with FK
    assert doc["method"] == "capture_current" and doc["state_timestamp_source"] == "robot_obs_buffer_sample"
    for key in ("wrist_native", "base_native"):
        img = doc["images"][key]
        p = ref.parent / img["path"]
        assert p.exists() and img["width"] == 1280 and img["height"] == 720
        assert CAP.file_hash(p) == img["sha256"]
    assert doc["images"]["derived"]["wrist_crop"]["side_px"] == 384
    rc = CAP.main(["teach-reference", "--cell", str(cell_path), "--component", "ram", "--reference-id", "x", "--out", str(ref), "--sim"], clock=clk, sleep=clk.sleep)
    assert rc == 2  # refuses overwrite


def test_teach_reference_with_joystick_owner_closes_owner(tmp_path):
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    clk = FakeClock()
    j = C.Journal(tmp_path / "teach.journal.jsonl", clock=clk)
    rt = CAP.make_runtime(cell, ["ram"], sim=True, live=False, confirm_hardware=False, journal=j, clock=clk, sleep=clk.sleep)
    owner = C.FakeJoystickOwner(rt.clients.robot, moves=[([0.0, 0.02, 0, 0, 0, 0], 0.3)])
    home_tcp = G.fk_tcp_pose6(cell.home_joints_rad, cell.tcp_transform())
    doc = CAP.teach_reference(rt, component="ram", reference_id="G_ram_joy", out_path=tmp_path / "ref_joy.json", method="joystick", joystick_owner=owner)
    assert doc["joystick_receipt"]["joystick_owner_closed"] is True
    assert owner.closed and not owner.enabled
    closed = next(e for e in j.events if e["event"] == "joystick_owner_closed")
    assert closed["primitives"] == ["speed_stop"] and closed["ok"]
    assert doc["tcp_pose_recorded"][1] > home_tcp[1] + 0.004  # reference is the post-joystick state


@pytest.mark.parametrize("component", COMPONENTS)
def test_plan_binds_real_csv_for_each_component(tmp_path, component):
    cell_path = write_bound_cell(tmp_path)
    clk = FakeClock()
    ref = make_reference(tmp_path, component, cell_path, clk)
    plan = make_plan(tmp_path, component, cell_path, ref)
    doc = json.loads(plan.read_text())
    assert doc["schema_version"] == CAP.BOUND_PLAN_SCHEMA
    assert doc["counts"]["total"] == 300 and doc["counts"]["ok"] == 300
    assert doc["planned_sessions"] == ["calibration_session", "source_holdout_session", "train_session"]
    assert doc["session_split_map"] == {"calibration_session": "calib", "source_holdout_session": "test", "train_session": "train"}
    assert doc["counts"]["per_session"]["train_session"] == 210
    scale = 5.0 if component == "cpu" else 10.0
    rows = CAP.load_plan_rows(PLAN_CSV, component)
    assert doc["targets"][0]["offsets_mm"]["long"] == pytest.approx(rows[0].axis_1_scaled * scale)
    assert all(t["offsets_mm"]["approach_away"] >= 0.0 for t in doc["targets"])
    assert doc["command_vs_label_reference"]["translation_m"] < 1e-6


def test_plan_rejects_rows_toward_contact(tmp_path):
    cell_path = write_bound_cell(tmp_path)
    clk = FakeClock()
    ref = make_reference(tmp_path, "ram", cell_path, clk)
    csv_path = tmp_path / "bad.csv"
    header = "component,plan_pose_id,planned_session,offset_axis_1_scaled,offset_axis_2_scaled,offset_approach_away_scaled,axis_1_mm_preview,axis_2_mm_preview,approach_away_mm_preview,rotation_about_named_profile_axis_deg,axis_binding,geometry_values,status\n"
    csv_path.write_text(header + "ram,ram_bad_0000,train_session,0.0,0.0,-0.5,0,0,-5,0.0,x,y,z\n" + "ram,ram_ok_0001,train_session,0.5,0.0,0.5,5,0,5,0.0,x,y,z\n")
    plan = make_plan(tmp_path, "ram", cell_path, ref, plan_csv=csv_path)
    doc = json.loads(plan.read_text())
    assert doc["counts"]["total"] == 2 and doc["counts"]["ok"] == 1 and doc["counts"]["rejected"] == 1
    bad = next(t for t in doc["targets"] if t["plan_pose_id"] == "ram_bad_0000")
    assert any("approach_toward_contact" in v or "offset_out_of_range:approach_away" in v for v in bad["violations"])


def _run(tmp_path, component="ram", extra=(), operator=None, sim_overrides=None, clk=None, run_id=None, cell_path=None, ref=None, plan=None, session="train_session"):
    clk = clk or FakeClock()
    run_id = run_id or f"run_{component}"
    cell_path = cell_path or write_bound_cell(tmp_path)
    ref = ref or make_reference(tmp_path, component, cell_path, clk, tag=f"_{run_id}")
    plan = plan or make_plan(tmp_path, component, cell_path, ref)
    args = ["run", "--cell", str(cell_path), "--collection", str(COLLECTION), "--component", component, "--reference", str(ref), "--bound-plan", str(plan), "--run-root", str(tmp_path / "runs"), "--run-id", run_id, "--sim", *extra]
    if session:
        args += ["--session", session]
    rc = CAP.main(args, operator=operator or C.ScriptedOperator(), clock=clk, sleep=clk.sleep, sim_overrides=sim_overrides)
    return rc, tmp_path / "runs" / run_id, cell_path, ref, plan, clk


def test_run_writes_contract_records_with_fk_labels_from_measured_joints(tmp_path):
    rc, run_dir, cell_path, *_ = _run(tmp_path, extra=["--max-poses", "3", "--home-after"], sim_overrides={"report_q_bias_rad": [0.02, 0.0, 0.0, 0.0, 0.0, 0.0]})
    assert rc == 0
    cell = C.load_cell_config(cell_path)
    lines = (run_dir / "records.jsonl").read_text().splitlines()
    assert len(lines) == 3
    rec = json.loads(lines[0])
    for key in ("schema_version", "sample_id", "parent_id", "capture_session_id", "split", "component", "board_id", "target_instance_id", "reference_id", "control_source", "phase", "settled", "timestamp", "state_timestamp", "wrist_timestamp", "base_timestamp", "images", "joint_positions", "gripper_raw", "tcp_pose", "reference_tcp_pose", "geometry", "target_consistency", "target_label_source", "provenance"):
        assert key in rec, key
    assert rec["schema_version"] == "judge_capture.v1" and rec["phase"] == "static_near_handoff"
    assert rec["split"] == "train" and rec["parent_id"] == "G_ram_test:train_session" and rec["capture_session_id"] == "run_ram"
    assert rec["settled"] is True and rec["state_timestamp"] is not None
    for key in ("wrist_native", "base_native"):
        img = rec["images"][key]
        assert set(img) == {"path", "sha256", "width", "height"}
        assert (run_dir / img["path"]).exists()
    # label pose is the fixed FK of the *measured* joints, not the command and not the recorded TCP
    assert rec["tcp_pose_source"] == CAP.LABEL_POSE_SOURCE
    assert np.allclose(rec["tcp_pose"], G.fk_tcp_pose6(rec["joint_positions"], cell.tcp_transform()))
    requested = np.array(rec["provenance"]["requested_pose"])
    assert np.allclose(rec["tcp_pose_recorded"][:3], requested[:3], atol=1e-5)  # controller reached the command
    assert np.linalg.norm(np.array(rec["tcp_pose"][:3]) - requested[:3]) > 1e-3  # biased joints -> different FK label
    assert rec["provenance"]["fk_vs_recorded"]["translation_m"] > 1e-3
    g = rec["geometry"]
    assert {"translation_error_m", "rotation_error_rad", "error_base_m", "error_goal_m", "correction_tool_m", "floor_ok"} <= set(g)
    assert g["label_pose_source"] == CAP.LABEL_POSE_SOURCE
    assert rec["provenance"]["label_from"] == "measured_settled_state_not_command"
    assert rec["provenance"]["tcp_transform_id"] == "repaired_tcp_test_v1"
    assert rec["provenance"]["mode"] == "sim"
    assert rec["target_consistency"] is None and "unassessed" in rec["target_label_source"]
    assert (run_dir / "manifests" / f"{rec['sample_id']}.json").exists()
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["planned_session"] == "train_session" and manifest["split"] == "train"
    assert manifest["summary"]["home"]["attempted"] is True and manifest["summary"]["home"]["ok"]
    v = CAP.verify_run(run_dir)
    assert v["ok"] and v["single_acquisition_session"] and v["sessions"] == ["train_session"]


def test_unbiased_sim_run_geometry_matches_requested_offsets(tmp_path):
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "4"])
    assert rc == 0
    for line in (run_dir / "records.jsonl").read_text().splitlines():
        rec = json.loads(line)
        off = rec["provenance"]["requested_offsets_mm"]
        comp_mm = rec["geometry"]["detail"]["error_component_mm"]
        assert np.allclose(comp_mm, [off["long"], off["short"], off["approach_away"]], atol=0.05), (comp_mm, off)
        assert abs(rec["geometry"]["rotation_error_rad"] - abs(np.radians(rec["provenance"]["requested_rotation_deg"]))) < 1e-3


def test_run_requires_single_session_and_refuses_mixed_plan_without_flag(tmp_path):
    rc, run_dir, cell_path, ref, plan, clk = _run(tmp_path, extra=["--max-poses", "1"], session=None, run_id="nosession")
    assert rc == 2 and not (run_dir / "records.jsonl").exists()
    common = dict(cell_path=cell_path, ref=ref, plan=plan, clk=clk)
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "2"], session="calibration_session", run_id="calib_run", **common)
    assert rc == 0
    recs = [json.loads(l) for l in (run_dir / "records.jsonl").read_text().splitlines()]
    assert {r["split"] for r in recs} == {"calib"} and all(r["parent_id"].endswith(":calibration_session") for r in recs)
    rc, *_ = _run(tmp_path, extra=["--max-poses", "1"], session="not_a_session", run_id="bad_session", **common)
    assert rc == 2


def test_run_refuses_overwrite_and_resumes_completed_groups(tmp_path):
    rc, run_dir, cell_path, ref, plan, clk = _run(tmp_path, extra=["--max-poses", "2"])
    assert rc == 0
    assert len(CAP.completed_pose_ids(run_dir)) == 2
    head = ["run", "--cell", str(cell_path), "--collection", str(COLLECTION), "--component", "ram", "--reference", str(ref), "--bound-plan", str(plan), "--run-root", str(tmp_path / "runs"), "--sim"]
    assert CAP.main(head + ["--session", "train_session", "--run-id", "run_ram"], clock=clk, sleep=clk.sleep) == 2  # refuses overwrite
    assert CAP.main(head + ["--session", "train_session", "--resume", str(run_dir), "--max-poses", "2"], clock=clk, sleep=clk.sleep) == 0
    ids = [json.loads(l)["provenance"]["plan_pose_id"] for l in (run_dir / "records.jsonl").read_text().splitlines()]
    assert len(ids) == 4 and len(set(ids)) == 4
    # resuming into a different session is refused
    assert CAP.main(head + ["--session", "calibration_session", "--resume", str(run_dir)], clock=clk, sleep=clk.sleep) == 2


def test_operator_s_stops_with_durable_records_and_q_hard_aborts_without_home(tmp_path):
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "5", "--home-after"], operator=C.ScriptedOperator(keys_by_poll={4: "s"}), run_id="s_run")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert rc == 0 and manifest["summary"]["stop_reason"] == "operator_stop"
    assert manifest["summary"]["completed"] >= 1
    assert manifest["summary"]["home"]["attempted"] is True
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "5", "--home-after"], operator=C.ScriptedOperator(keys_by_poll={0: "q"}), run_id="q_run")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert rc == 3 and manifest["summary"]["hard_abort"] is True
    assert manifest["summary"]["home"]["attempted"] is False
    events = [json.loads(l) for l in (run_dir / "journal.jsonl").read_text().splitlines()]
    ha = next(e for e in events if e["event"] == "hard_abort")
    assert set(ha["primitives"]) == {"speed_stop", "stop_linear", "servo_stop"}


def test_robot_fault_attempts_bounded_stop_blocks_home_and_fabricates_nothing(tmp_path):
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "2", "--home-after"], sim_overrides={"fail_methods": {"move_linear": RuntimeError("ZMQ timeout - robot may be disconnected")}}, run_id="fault_run")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    s = manifest["summary"]
    assert rc == 3 and s["stop_reason"] == "fault" and "ZMQ timeout" in s["fault"]
    assert s["stop"]["ok"] is False and s["stop"]["motion_state"] == "unknown" and "stop_linear" in s["stop"]["primitives"]
    assert s["home"]["attempted"] is False
    assert not (run_dir / "records.jsonl").exists()
    events = [json.loads(l) for l in (run_dir / "journal.jsonl").read_text().splitlines()]
    assert any(e["event"] == "motion_receipt" and e["status"].startswith("exception") for e in events)
    assert any(e["event"] == "ownership_retained_unparked" for e in events)


def test_primitive_timeout_is_a_fault_with_unknown_motion(tmp_path):
    raw = bound_cell_raw()
    raw["motion"]["primitive_timeout_s"] = 0.0005  # the fake clock advances past this during one move
    p = tmp_path / "cell_t.json"
    p.write_text(json.dumps(raw))
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "1", "--home-after"], cell_path=p, run_id="timeout_run")
    s = json.loads((run_dir / "run_manifest.json").read_text())["summary"]
    assert rc == 3 and s["fault"] == "primitive_timeout" and s["stop"]["ok"] is False and s["home"]["attempted"] is False


def test_stale_camera_blocks_record_and_is_a_fault(tmp_path):
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "1"], sim_overrides={"camera_frozen": True}, run_id="stale_run")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert rc == 3 and manifest["summary"]["fault"].startswith("stale_observation")
    assert not (run_dir / "records.jsonl").exists()


def test_unsettled_pose_is_recorded_as_unsettled_not_dropped(tmp_path):
    rc, run_dir, *_ = _run(tmp_path, extra=["--max-poses", "1"], sim_overrides={"settle_lag_samples": 100_000}, run_id="unsettled_run")
    assert rc == 0
    rec = json.loads((run_dir / "records.jsonl").read_text().splitlines()[0])
    assert rec["settled"] is False
    assert json.loads((run_dir / "run_manifest.json").read_text())["summary"]["unsettled_records"] == 1


@pytest.mark.parametrize("component", COMPONENTS)
def test_run_one_pose_for_each_component_lift_first_without_skill_calls(tmp_path, component):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    cell = C.load_cell_config(cell_path)
    ref = make_reference(tmp_path, component, cell_path, clk)
    plan = make_plan(tmp_path, component, cell_path, ref)
    run_dir = tmp_path / "runs" / f"r_{component}"
    run_dir.mkdir(parents=True)
    j = C.Journal(run_dir / "journal.jsonl", clock=clk)
    rt = CAP.make_runtime(cell, [component], sim=True, live=False, confirm_hardware=False, journal=j, clock=clk, sleep=clk.sleep)
    reference = CAP.load_reference(ref, component)
    start_tcp = rt.clients.robot.tcp.copy()
    summary = CAP.execute_static_run(rt, run_dir=run_dir, run_id=f"r_{component}", component=component, reference=reference, collection=CAP.load_collection_config(COLLECTION), bound_plan=CAP.load_bound_plan(plan), session="train_session", max_poses=1, resume=False, home_after=False)
    assert summary.completed == 1 and summary.fault is None
    methods = {m for m, _ in rt.clients.robot.calls}
    allowed = {"get_observations", "get_observations_at", "get_tcp_pose_raw", "move_linear", "set_gripper", "set_gripper_speed", "servo_stop", "speed_stop", "stop_linear", "move_joints", "get_joint_state"}
    assert methods <= allowed, methods - allowed
    assert "move_linear_path" not in methods and "set_freedrive_mode" not in methods
    legs = [np.array(a["pose"]) for m, a in rt.clients.robot.calls if m == "move_linear"]
    assert len(legs) == 3
    a = G.approach_away_vector_base(reference.command_pose6, cell.component(component).axis_map())
    assert np.dot(legs[0][:3] - start_tcp[:3], a) == pytest.approx(0.03, abs=1e-6)  # lift first by clearance
    rec = json.loads((run_dir / "records.jsonl").read_text().splitlines()[0])
    assert rec["component"] == component and rec["target_instance_id"] == f"{component}_slot_1"


def test_bound_plan_from_other_reference_is_refused(tmp_path):
    clk = FakeClock()
    cell_path = write_bound_cell(tmp_path)
    ref_a = make_reference(tmp_path, "ram", cell_path, clk)
    plan_a = make_plan(tmp_path, "ram", cell_path, ref_a)
    other = tmp_path / "ref_other.json"
    doc = json.loads(ref_a.read_text())
    doc["reference_id"] = "G_other"
    doc["tcp_pose_recorded"][0] += 0.01
    other.write_text(json.dumps(doc))
    rc = CAP.main(["run", "--cell", str(cell_path), "--collection", str(COLLECTION), "--component", "ram", "--reference", str(other), "--bound-plan", str(plan_a), "--run-root", str(tmp_path / "runs"), "--run-id", "mismatch", "--session", "train_session", "--sim"], clock=clk, sleep=clk.sleep)
    assert rc == 2


def test_reference_from_last_recording_frame_is_rejected(tmp_path):
    doc = {"schema_version": CAP.REFERENCE_SCHEMA, "reference_id": "r", "component": "ram", "board_id": "b", "target_instance_id": "i", "tcp_pose_fk": [0] * 6, "tcp_pose_recorded": [0] * 6, "joint_positions": [0] * 6, "tcp_transform": {"transform_id": "t"}, "method": "last_recording_frame"}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(C.UnboundConfigError):
        CAP.load_reference(p, "ram")


def test_derive_crop_refuses_upscaling_and_records_box():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        CAP.derive_crop(img, (640, 360), 200)
    crop, meta = CAP.derive_crop(img, (10, 10), 384)
    assert crop.shape == (256, 256, 3) and meta["shifted_to_fit"] and meta["native_box_xyxy"][0] == 0
    assert CAP.derive_full_frame(img).shape == (256, 256, 3)
