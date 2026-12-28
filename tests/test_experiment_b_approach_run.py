import json, time
import pickle
import threading
from pathlib import Path
import numpy as np, pytest
from PIL import Image
from frontier_disassembly import experiment_b as B
from frontier_disassembly import experiment_b_keyframes as K
from frontier_disassembly.cell import ScriptedOperator
from frontier_disassembly.experiment_a import DEFAULT_DONOR_ROOT

DONOR_ROOT = DEFAULT_DONOR_ROOT  # SEA_VLA_ROOT
needs_donor = pytest.mark.skipif(not DONOR_ROOT.exists(), reason="original pipeline not present")


@pytest.fixture(scope="module")
def donor():
    pytest.importorskip("zmq")
    if not DONOR_ROOT.exists():
        pytest.skip("original pipeline not present")
    return B.load_donor(DONOR_ROOT)


class SpyCamera(B.SimCamera):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.threads: list[int] = []
        self.degrade = threading.Event()  # once set, frames are too small for the ROI

    def read(self, img_size=None):
        self.threads.append(threading.get_ident())
        if self.degrade.is_set():
            self.reads += 1
            return self._clock(), np.zeros((480, 640, 3), dtype=np.uint8), np.zeros((480, 640, 1), dtype=np.uint16)
        return super().read(img_size)


class Harness:
    def __init__(self, shape=None, mutate_world=None):
        self.worlds: list[B.World] = []
        self.shape = shape
        self.mutate_world = mutate_world

    def __call__(self, cfg, donor_, confirm_hardware):
        w = B.build_sim_world(cfg, camera_cls=SpyCamera)
        if self.shape is not None:
            w.cam_wrist = SpyCamera("wrist", self.shape, seed=1)
            w.cam_base = SpyCamera("base", self.shape, seed=2)
        if self.mutate_world:
            self.mutate_world(w)
        self.worlds.append(w)
        return w


def load_frames(ep: Path):
    return [pickle.loads(p.read_bytes()) for p in sorted(ep.glob("frame_*.pkl"))]


EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "experiment_b.example.json"

def bound_cfg(tmp_path, name="cfg.json", mutate=None):
    cfg = json.loads(EXAMPLE.read_text())
    cfg["donor_root"] = str(DONOR_ROOT)
    cfg["workspace_bounds"] = {"low": [-1.0, -1.0, -0.5], "high": [1.0, 1.0, 1.0]}
    cfg["motion"]["settle"] = {"dq_threshold_rad": 0.002, "window_samples": 3, "min_duration_s": 0.05, "timeout_s": 3.0, "poll_s": 0.01}
    cfg["motion"]["gripper_settle_s"] = 0.01
    cfg["motion"]["blend_radius_m"] = 0.0  # one moveL per leg (these tests count legs and per-leg polls); blending is tested in test_experiment_b.py
    cfg["recording"].update({"hold_goal_s": 0.3, "hold_start_s": 0.2, "hold_preinsert_s": 0.2})
    cfg["keyframes"].update({"per_hold": 2, "approach_every_s": 0.1})
    cfg["components"]["cpu_fan"]["preinsert_height_mm"] = 8; cfg["components"]["ram"]["preinsert_height_mm"] = 15  # the shipped config has none; these tests exercise the split descent
    if mutate: mutate(cfg)
    p = tmp_path / name; p.write_text(json.dumps(cfg)); return p

def teach(tmp_path, cfg, comp="cpu_fan", board="boardA", name="G.json", **kw):
    out = tmp_path / name
    assert B.main(["teach", "--config", str(cfg), "--config-id", "p01", "--board-id", board, "--component", comp, "--out", str(out), "--sim"], **kw) == 0
    return out

def test_teach_v2_commands_the_component_gripper_and_records_it(tmp_path):
    cfg = bound_cfg(tmp_path); h = Harness(); ref = json.loads(teach(tmp_path, cfg, world_builder=h).read_text())
    assert ref["schema_version"] == "experiment_b_reference.v2" and ref["board_id"] == "boardA"
    assert ref["gripper_raw_commanded"] == 150 and ref["gripper_raw"] == 150 and h.worlds[0].robot.gripper_raw == 150
    assert B.load_reference(tmp_path / "G.json", "p01", "cpu_fan", "sim", require_v2=True)["gripper_raw"] == 150

def test_teach_records_the_gripper_read_at_G_after_the_operator_confirms(tmp_path):
    cfg = bound_cfg(tmp_path); moved = Harness(mutate_world=lambda w: setattr(w.robot, "get_actual_gripper_pos", lambda: 160))  # teleop moved it after the check
    ref = json.loads(teach(tmp_path, cfg, world_builder=moved).read_text())
    assert ref["gripper_raw_commanded"] == 150 and ref["gripper_raw"] == 160

def test_teach_refuses_when_the_gripper_does_not_reach_the_value(tmp_path, capsys):
    cfg = bound_cfg(tmp_path)
    stuck = Harness(mutate_world=lambda w: setattr(w.robot, "set_gripper", lambda pos: None))
    rc = B.main(["teach", "--config", str(cfg), "--config-id", "p01", "--board-id", "boardA", "--component", "cpu_fan", "--out", str(tmp_path / "x.json"), "--sim"], world_builder=stuck)
    assert rc == 2 and "gripper" in capsys.readouterr().err and not (tmp_path / "x.json").exists()

def test_teach_requires_board_id_and_validates_it(tmp_path):
    cfg = bound_cfg(tmp_path)
    with pytest.raises(SystemExit): B.main(["teach", "--config", str(cfg), "--config-id", "p01", "--component", "cpu_fan", "--out", str(tmp_path / "x.json"), "--sim"])
    assert B.main(["teach", "--config", str(cfg), "--config-id", "p01", "--board-id", "bad id!", "--component", "cpu_fan", "--out", str(tmp_path / "y.json"), "--sim"]) == 2

def test_approach_mode_refuses_v1_reference_and_config_before_any_client(tmp_path, capsys):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    v1 = json.loads(ref.read_text()); v1["schema_version"] = "experiment_b_reference.v1"; [v1.pop(k) for k in ("board_id", "gripper_raw", "gripper_raw_commanded")]
    (tmp_path / "G1.json").write_text(json.dumps(v1))
    common = ["run", "--config-id", "p01", "--component", "cpu_fan", "--mode", "approach", "--num-excursions", "2", "--output-root", str(tmp_path / "out"), "--dry-run"]
    assert B.main(common + ["--config", str(cfg), "--reference", str(tmp_path / "G1.json")]) == 2 and "board_id" in capsys.readouterr().err
    c1 = json.loads(cfg.read_text()); c1["schema_version"] = "experiment_b.v1"; c1.pop("approach"); c1.pop("keyframes"); (tmp_path / "c1.json").write_text(json.dumps(c1))
    assert B.main(common + ["--config", str(tmp_path / "c1.json"), "--reference", str(ref)]) == 2 and "experiment_b.v2" in capsys.readouterr().err

def test_gripper_problem_uses_the_tolerance():
    assert B.gripper_problem(141, 141, 12) is None and B.gripper_problem(154, 141, 12) and B.gripper_problem(153, 141, 12) is None


@needs_donor
def test_teach_sets_the_gripper_at_the_donor_teleop_speed(tmp_path):
    h = Harness(); teach(tmp_path, bound_cfg(tmp_path), world_builder=h)
    assert [c for c in h.worlds[0].robot.calls if c[0] in ("set_gripper_speed", "set_gripper")] == [("set_gripper_speed", {"speed": 80}), ("set_gripper", {"pos": 150})]
    assert B.TELEOP_GRIPPER_SPEED == B.donor_constant(DONOR_ROOT, "TELEOP_GRIPPER_SPEED", "scripts/run_collection.py")


@needs_donor
def test_buffer_seam_labels_segments_and_hands_keyframes_to_the_writer(tmp_path, donor):
    cfg = json.loads(bound_cfg(tmp_path).read_text()); world = B.build_sim_world(cfg)
    label = B.SegmentLabel(); label.set("b_setup_excursion", "scripted_b_setup", 1, None, moving=True)
    policy = K.KeyframePolicy(per_hold=2, every_s=0.1); policy.start_segment("move", None, t0=time.time())
    writer = K.KeyframeWriter("png", tmp_path / "staging"); writer.start()
    buf = B.make_sampling_buffer_class(donor, label, (policy, writer))()
    rec = B.make_roi_recorder_class(donor)(buffer=buf, robot=world.obs_recorder, cam_wrist=world.cam_wrist, cam_base=world.cam_base, poll_hz=1000.0)
    rec.start(); buf.start(); rec.set_phase(B.RECORDER_GATE_PHASE)
    assert B._wait_for_frames(buf, 6, 3.0, clock=time.time, sleep=time.sleep)
    label.set("b_hold_at_start", "scripted_b_hold", 2, "start"); policy.start_segment("hold", 0.3, t0=time.time())
    assert B._wait_for_frames(buf, 15, 3.0, clock=time.time, sleep=time.sleep)
    rec.set_phase(None); time.sleep(0.05); rec.stop(); world.close()
    frames = list(buf.frames); out = writer.finish()
    assert out["failed"] == 0 and 2 <= out["written"] < len(frames)
    assert all((f["phase"], f["control_source"], f["segment_index"], f["segment_role"]) == ("b_setup_excursion", "scripted_b_setup", 1, None) for f in frames[:6])
    assert all(f["phase"] == "b_hold_at_start" and f["segment_index"] == 2 and f["segment_role"] == "start" for f in frames[6:15])
    assert all("wrist_native" not in f and "base_native" not in f for f in frames)
    assert all(f["phase_label"] == f["phase"] for f in frames)
    for kf in out["files"]:
        f = frames[kf["index"]]
        assert kf["wrist_timestamp"] == f["wrist_timestamp"] and kf["state"]["phase"] == f["phase"] and kf["state"]["joint_positions"] == f["joint_positions"]
        native = np.asarray(Image.open(tmp_path / "staging" / kf["wrist_file"]))
        assert np.array_equal(np.array(Image.fromarray(native[95:450, 555:1180]).resize((256, 256), Image.LANCZOS)), f["wrist_roi_rgb"])  # stored at the policy size


def run_approach(tmp_path, cfg, ref, n=2, *, operator=None, harness=None, comp="cpu_fan", run_id="r1", extra=()):
    harness = harness or Harness()
    rc = B.main(["run", "--config", str(cfg), "--config-id", "p01", "--component", comp, "--reference", str(ref), "--mode", "approach", "--num-excursions", str(n),
                 "--output-root", str(tmp_path / "out"), "--run-id", run_id, "--seed", "5", "--sim", *extra], operator=operator or ScriptedOperator(), world_builder=harness)
    return rc, harness

def manifest(tmp_path, run_id="r1"): return json.loads((tmp_path / "out" / "p01" / "_auto_runs" / run_id / "run_manifest.json").read_text())

def test_dry_run_prints_scripts_and_ledger_without_clients_or_donor(tmp_path, capsys):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg, comp="ram"); capsys.readouterr()  # drop teach's own JSON
    def no_donor(root): raise AssertionError("dry-run must not import the donor")
    rc = B.main(["run", "--config", str(cfg), "--config-id", "p01", "--component", "ram", "--reference", str(ref), "--mode", "approach", "--num-excursions", "3", "--output-root", str(tmp_path / "out"), "--dry-run"], donor_loader=no_donor)
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and len(out["plans"]) == 3 and out["ledger_remaining"] == 150 and out["params"]["clearance_mm"] == 19 and "g_yaw_deg" in out
    assert [n for n, _ in out["scripts"][0][1]["legs"]] == ["setup_rise", "setup_lateral"]

@needs_donor
def test_approach_run_writes_self_contained_excursions_with_three_views_keyframes_and_records(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg, comp="ram"); G = json.loads(ref.read_text())["tcp_pose"]
    rc, h = run_approach(tmp_path, cfg, ref, n=2, comp="ram")
    m = manifest(tmp_path)
    assert rc == 0 and m["mode"] == "approach" and m["board_id"] == "boardA" and m["summary"]["completed_excursions"] == 2 and m["summary"]["stop_reason"] == "plan_exhausted"
    calls = [c for c in h.worlds[0].robot.calls if c[0] == "move_linear"]
    assert all(c[1]["speed"] == 0.05 and c[1]["accel"] == 0.1 for c in calls) and h.worlds[0].robot.gripper_raw == 166
    for v in m["visits"]:
        assert v["visit_outcome"] == "settled_at_goal" and v["keyframes"]["failed"] == 0
        ep = Path(v["episode_dir"]); frames = load_frames(ep); meta = json.loads((ep / "episode_meta.json").read_text())
        assert [(s["phase"], s["role"]) for s in meta["segments"]] == [("b_hold_at_goal", "pre"), ("b_setup_excursion", None), ("b_hold_at_start", "start"), ("b_scripted_approach", None), ("b_hold_at_preinsert", "preinsert"), ("b_scripted_approach", None), ("b_hold_at_goal", "post")]
        assert meta["segments"][0]["start"] == 0 and meta["segments"][-1]["end"] == len(frames) - 1
        assert all(f["phase"] not in ("teleop", "skill", "correction", "zone_transfer", "skill_resume") and "wrist_native" not in f for f in frames)
        assert {f["control_source"] for f in frames} == {"scripted_b_setup", "scripted_b_approach", "scripted_b_hold"}
        assert meta["views_per_frame"] == {"base": "base_rgb", "wrist": "wrist_rgb", "wrist_roi": "wrist_roi_rgb"} and meta["gripper_raw_commanded"] == 166 == meta["gripper_raw_measured"]
        natives = sorted((ep / "native").glob("frame_*_wrist.png")); recs = [json.loads(l) for l in (ep / "records.jsonl").read_text().splitlines()]
        assert len(natives) == len(recs) == meta["keyframes"]["written"] >= 8 and all((ep / r["images"]["base_native"]["path"]).exists() for r in recs)
        assert {r["phase"] for r in recs} >= {"b_hold_at_goal", "b_hold_at_start", "b_hold_at_preinsert", "b_scripted_approach"} and all(r["schema_version"] == "judge_capture.v1" and r["board_id"] == "boardA" for r in recs)
        assert all(r["provenance"]["simulated"] is True and r["provenance"]["world_mode"] == "sim" for r in recs)  # the judge export refuses sim rows
        assert all(r["settled"] is True for r in recs if r["phase"].startswith("b_hold")) and all(r["moving"] is True for r in recs if r["phase"] in ("b_scripted_approach", "b_setup_excursion"))
        assert np.allclose(frames[-1]["tcp_pose"][:3], v["goal_pose"][:3], atol=1e-4) and abs(v["goal_offset_mm_tool"]["x"]) <= 5 and abs(v["goal_offset_mm_tool"]["y"]) <= 30
        assert np.allclose(meta["start_pose_measured"][:3], meta["start_pose_requested"][:3], atol=1e-4)
    led = json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())
    assert led["cells"]["boardA|p01|ram"]["completed"] == 2 and led["cells"]["boardA|p01|ram"]["planned"] == 150

@needs_donor
def test_start_outside_outer_box_or_gripper_mismatch_is_refused_with_zero_motion(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    far = Harness(mutate_world=lambda w: w.robot.move_linear([w.robot.tcp[0] + 0.2, *w.robot.tcp[1:]], 0.05, 0.1))
    rc, h = run_approach(tmp_path, cfg, ref, harness=far)
    assert rc == 2 and "outer" in capsys.readouterr().err and h.worlds[0].robot.count("move_linear") == 1
    stuck = Harness(mutate_world=lambda w: setattr(w.robot, "set_gripper", lambda pos: None))
    rc, h = run_approach(tmp_path, cfg, ref, harness=stuck, run_id="r2")
    assert rc == 2 and "gripper" in capsys.readouterr().err and h.worlds[0].robot.count("move_linear") == 0
    assert not (tmp_path / "out" / "CAMPAIGN_LEDGER.json").exists()  # no GO, no ledger entry

@needs_donor
def test_operator_s_mid_excursion_keeps_the_episode_and_counts_incomplete(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    # polls: opening = top 0, legs 1-3 (rise, lateral, descend_to_preinsert), preinsert hold 4, insert 5 (the post hold is not polled);
    # excursion 0 = top 6, pre hold 7, setup legs 8-9, start hold 10, then its approach legs: 12 is inside the first approach
    rc, h = run_approach(tmp_path, cfg, ref, n=3, operator=ScriptedOperator(keys_by_poll={12: "s"}))
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["stop_reason"] == "operator_stop" and m["summary"]["completed_excursions"] + m["summary"]["incomplete_excursions"] < 3
    stopped = [v for v in m["visits"] if v["visit_outcome"] == "operator_stop"]
    assert len(stopped) == 1 and Path(stopped[0]["episode_dir"]).exists()
    assert json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]["boardA|p01|cpu_fan"]["incomplete"] == 1

@needs_donor
def test_operator_s_during_a_hold_stops_at_the_end_of_that_hold(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    # poll 7 is excursion 0's pre hold (opening = polls 0-5, its post hold unpolled; excursion 0's top = 6): no setup leg may follow it
    rc, h = run_approach(tmp_path, cfg, ref, n=2, operator=ScriptedOperator(keys_by_poll={7: "s"}))
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["stop_reason"] == "operator_stop" and [v["visit_outcome"] for v in m["visits"]] == ["operator_stop"]
    meta = json.loads((Path(m["visits"][0]["episode_dir"]) / "episode_meta.json").read_text())
    assert [(s["phase"], s["role"]) for s in meta["segments"]] == [("b_hold_at_goal", "pre")]
    assert h.worlds[0].robot.count("move_linear") == 4  # the opening's four legs only

@needs_donor
def test_operator_s_during_the_post_hold_keeps_the_excursion_complete_and_starts_no_other(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    # excursion 0 = top 6, pre hold 7, setup 8-9, start hold 10, approach legs 11-13, preinsert hold 14, insert 15, post hold (not polled):
    # a key typed in that post hold is read at poll 16, excursion 1's top, before any of its motion
    rc, h = run_approach(tmp_path, cfg, ref, n=2, operator=ScriptedOperator(keys_by_poll={16: "s"}))
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["stop_reason"] == "operator_stop" and [v["visit_outcome"] for v in m["visits"]] == ["settled_at_goal"]
    assert (m["summary"]["completed_excursions"], m["summary"]["incomplete_excursions"]) == (1, 0)
    cell = json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]["boardA|p01|cpu_fan"]
    assert (cell["completed"], cell["incomplete"]) == (1, 0)

@needs_donor
def test_keyframe_failure_is_a_fault_not_a_gap(tmp_path, donor, monkeypatch):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    monkeypatch.setattr(K, "encode_native", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    rc, h = run_approach(tmp_path, cfg, ref, n=2)
    m = manifest(tmp_path)
    assert rc == 3 and m["summary"]["stop_reason"] == "fault" and "keyframe" in m["summary"]["fault"]
    assert m["opening"]["visit_outcome"] != "settled_at_goal" and m["opening"]["keyframes"]["failed"] > 0 and m["visits"] == []  # the recorded opening fails first

@needs_donor
def test_hard_abort_q_runs_the_stop_stack_and_exits_3(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    rc, h = run_approach(tmp_path, cfg, ref, n=2, operator=ScriptedOperator(keys_by_poll={1: "q"}))
    assert rc == 3 and manifest(tmp_path)["summary"]["stop_reason"] == "hard_abort_operator" and h.worlds[0].robot.count("move_joints") == 0

def test_live_without_tty_refuses_before_the_donor_loads(tmp_path, capsys):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    class NoTTY(ScriptedOperator):
        def is_tty(self): return False
    rc = B.main(["run", "--config", str(cfg), "--config-id", "p01", "--component", "cpu_fan", "--reference", str(ref), "--mode", "approach", "--num-excursions", "1", "--output-root", str(tmp_path / "out"), "--live", "--confirm-hardware"],
                operator=NoTTY(), donor_loader=lambda root: (_ for _ in ()).throw(AssertionError("donor must not load")))
    assert rc == 2 and "TTY" in capsys.readouterr().err

@needs_donor
def test_missing_keyframe_staging_dir_is_a_fault_like_a_failed_store(tmp_path, donor, monkeypatch):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg)
    monkeypatch.setattr(K.KeyframeWriter, "start", lambda self: self.thread.start())  # staging dir never created (unwritable target)
    rc, h = run_approach(tmp_path, cfg, ref, n=2)
    m = manifest(tmp_path)
    assert rc == 3 and m["summary"]["stop_reason"] == "fault" and "keyframe" in m["summary"]["fault"]
    assert m["visits"] == [] and m["opening"]["visit_outcome"] != "settled_at_goal" and m["opening"]["keyframes"]["failed"] > 0

@needs_donor
def test_opening_is_recorded_onto_G_and_every_excursion_ends_on_a_fresh_goal(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg, comp="ram"); G = json.loads(ref.read_text())["tcp_pose"]
    rc, h = run_approach(tmp_path, cfg, ref, n=2, comp="ram")
    m = manifest(tmp_path); o = m["opening"]
    assert rc == 0 and m["opening_goal"] == G and o["visit_outcome"] == "settled_at_goal" and o["excursion_index"] == -1 and o["sample_id"] == "r1_opening"
    ep = Path(o["episode_dir"]); frames = load_frames(ep); meta = json.loads((ep / "episode_meta.json").read_text())
    assert meta["demo_sources_available"] == ["recorded_approach"] and meta["excursion_index"] == -1
    assert m["start_vs_reference_rotation_deg"] == pytest.approx(0.0, abs=1e-3) and meta["start_vs_reference_rotation_deg"] == pytest.approx(0.0, abs=1e-3)
    assert [(s["phase"], s["role"]) for s in meta["segments"]] == [("b_scripted_approach", None), ("b_hold_at_preinsert", "preinsert"), ("b_scripted_approach", None), ("b_hold_at_goal", "post")]
    assert np.allclose(frames[-1]["tcp_pose"][:3], G[:3], atol=1e-4)
    recs = [json.loads(l) for l in (ep / "records.jsonl").read_text().splitlines()]
    assert recs and all(r["provenance"]["excursion_index"] == -1 and r["provenance"]["demo_sources_available"] == ["recorded_approach"] for r in recs)
    first = load_frames(Path(m["visits"][0]["episode_dir"]))[0]
    assert np.allclose(first["tcp_pose"][:3], G[:3], atol=1e-4)  # excursion 0 starts on G ...
    assert all(not np.allclose(v["goal_pose"][:3], G[:3], atol=1e-6) for v in m["visits"])  # ... and ends on a sampled goal
    assert m["summary"]["completed_excursions"] == 2 and json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]["boardA|p01|ram"]["completed"] == 2

@needs_donor
def test_no_frame_in_the_post_hold_is_not_settled_and_faults(tmp_path, donor, monkeypatch):
    cfg = bound_cfg(tmp_path); ref = teach(tmp_path, cfg); h = Harness(); real_set = B.SegmentLabel.set
    def set_(self, phase, control_source, index, role=None, moving=False):
        if role == "post":  # both cameras stop publishing as the goal hold begins; let an in-flight frame land first
            for cam in (h.worlds[0].cam_wrist, h.worlds[0].cam_base):
                t = cam._clock(); cam._clock = lambda t=t: t
            time.sleep(0.1)
        real_set(self, phase, control_source, index, role, moving)
    monkeypatch.setattr(B.SegmentLabel, "set", set_)
    rc, _ = run_approach(tmp_path, cfg, ref, n=1, harness=h)
    m = manifest(tmp_path)
    assert rc == 3 and m["summary"]["stop_reason"] == "fault" and m["opening"]["visit_outcome"] != "settled_at_goal" and m["visits"] == []

def test_shell_run_is_refused_before_any_client_when_shell_values_are_unbound(tmp_path, capsys):
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update(shell_mm="UNBOUND", shell_min_height_mm="UNBOUND")); ref = teach(tmp_path, cfg); capsys.readouterr()
    rc, h = run_approach(tmp_path, cfg, ref, extra=("--shell",))
    assert rc == 2 and "shell_mm" in capsys.readouterr().err and h.worlds == [] and not (tmp_path / "out" / "p01" / "_auto_runs").exists()

@needs_donor
def test_shell_sim_run_records_a_separate_ledger_cell_and_marks_starts(tmp_path, donor):
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update(shell_mm=6.0, shell_min_height_mm=3.0)); ref = teach(tmp_path, cfg)
    rc, _ = run_approach(tmp_path, cfg, ref, n=2, extra=("--shell",))
    m = manifest(tmp_path)
    assert rc == 0 and m["shell_starts"] is True and m["summary"]["completed_excursions"] == 2
    for v in m["visits"]:
        assert json.loads((Path(v["episode_dir"]) / "episode_meta.json").read_text())["start_in_shell"] is True
    cells = json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]
    assert list(cells) == ["boardA|p01|cpu_fan|shell"] and cells["boardA|p01|cpu_fan|shell"]["planned"] == 20 and cells["boardA|p01|cpu_fan|shell"]["completed"] == 2
    rc, _ = run_approach(tmp_path, cfg, ref, n=1, run_id="r2")
    cells = json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]
    assert rc == 0 and manifest(tmp_path, "r2")["shell_starts"] is False and sorted(cells) == ["boardA|p01|cpu_fan", "boardA|p01|cpu_fan|shell"]


# ---------------------------------------------------------------------------
# collect: one placement, one flow
# ---------------------------------------------------------------------------

import re


def _boom(*a, **k):
    raise AssertionError("must not be called")


def small_budget(c):
    c["approach"]["budget"].update(excursions_per_cell=2, shell_excursions_per_cell=1)


def teach_all(tmp_path, cfg):
    d = tmp_path / "refs"
    assert B.main(["teach-all", "--config", str(cfg), "--config-id", "p01", "--board-id", "boardA", "--out-dir", str(d), "--sim"]) == 0
    return d


def collect(tmp_path, cfg, refs, *mode, operator=None, harness=None, **kw):
    harness = harness if harness is not None else Harness()
    rc = B.main(["collect", "--config", str(cfg), "--config-id", "p01", "--board-id", "boardA", "--refs", str(refs), "--output-root", str(tmp_path / "out"), *(mode or ("--sim",))],
                operator=operator if operator is not None else ScriptedOperator(), world_builder=harness, **kw)
    return rc, harness


def ledger_cells(tmp_path): return json.loads((tmp_path / "out" / "CAMPAIGN_LEDGER.json").read_text())["cells"]


@needs_donor
def test_collect_runs_every_component_in_order_with_transfers_and_boundaries_then_resumes_from_the_ledger(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    op = ScriptedOperator(confirmations=["GO"] * 5)
    away = json.loads(cfg.read_text())["sim"]["joints_rad"]; away = np.array([away[0] + 0.1, *away[1:]])  # base joint 0.1 rad off HOME: the first homing always moves
    rc, h = collect(tmp_path, cfg, refs, operator=op, harness=Harness(mutate_world=lambda w: setattr(w.robot, "q", away.copy())))
    out = capsys.readouterr().out
    assert rc == 0 and len(h.worlds) == 1 and op.confirmations == [] and len(op.prompts) == 5  # one start + four boundaries
    assert [next(c for c in B.COMPONENT_ORDER if f"Remove the {c} " in p) for p, _ in op.prompts[1:]] == list(B.COMPONENT_ORDER[:4])
    assert "cpu_fan DONE: approach 2/2, shell 1/1 (ledger)" in op.prompts[1][0] and "start ram" in op.prompts[1][0]
    assert "campaign complete for board boardA, config p01" in out
    cells = ledger_cells(tmp_path)
    for c in B.COMPONENT_ORDER:
        assert cells[f"boardA|p01|{c}"]["completed"] == 2 and cells[f"boardA|p01|{c}|shell"]["completed"] == 1
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    for c in B.COMPONENT_ORDER:
        assert len(list(runs.glob(f"collect_*_{c}"))) == 1 and len(list(runs.glob(f"collect_*_{c}_shell"))) == 1
    cmd_dir = [p for p in runs.iterdir() if re.fullmatch(r"collect_\d{8}_\d{6}", p.name)]
    events = [json.loads(l) for l in (cmd_dir[0] / "journal.jsonl").read_text().splitlines()]
    transfers = [e for e in events if e["event"] == "b_transfer"]
    assert [e["component"] for e in transfers] == list(B.COMPONENT_ORDER) and all(e["ok"] for e in transfers)
    homes = [e for e in events if e["event"] == "b_home"]  # every component starts from HOME (lift, then the donor moveJ)
    assert [e["component"] for e in homes] == list(B.COMPONENT_ORDER) and all(hm["ts"] < tr["ts"] for hm, tr in zip(homes, transfers))
    home_joints = json.loads((Path(json.loads(cfg.read_text())["donor_root"]) / "configs" / "home_position.json").read_text())["joints_rad"]
    home_calls = [c[1]["joints"] for c in h.worlds[0].robot.calls if c[0] == "move_joints"]
    # sim: every G was taught at HOME, so later components may find the arm within 0.02 rad of HOME and skip the moveJ;
    # the first component started away from HOME and always homes
    assert not homes[0]["skipped"] and len(home_calls) == sum(not e["skipped"] for e in homes) and all(hc == pytest.approx(home_joints) for hc in home_calls)
    for e in transfers:  # each transfer is journaled before that component's first run starts
        first = json.loads(next(runs.glob(f"collect_*_{e['component']}")).joinpath("journal.jsonl").read_text().splitlines()[0])
        assert e["ts"] < first["ts"]
    op2 = ScriptedOperator()
    rc, h2 = collect(tmp_path, cfg, refs, operator=op2)
    out = capsys.readouterr().out
    assert rc == 0 and op2.prompts == [] and h2.worlds == [] and all(f"{c} done" in out for c in B.COMPONENT_ORDER)


@needs_donor
def test_collect_ends_cleanly_when_the_operator_declines_at_the_first_boundary(tmp_path, donor):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg)
    rc, h = collect(tmp_path, cfg, refs, operator=ScriptedOperator(confirmations=["GO", "no"]))
    assert rc == 0 and sorted(ledger_cells(tmp_path)) == ["boardA|p01|cpu_fan", "boardA|p01|cpu_fan|shell"]


@needs_donor
def test_collect_dry_run_prints_the_plan_and_builds_no_world(tmp_path, capsys):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    rc = B.main(["collect", "--config", str(cfg), "--config-id", "p01", "--board-id", "boardA", "--refs", str(refs), "--output-root", str(tmp_path / "out"), "--dry-run"],
                world_builder=_boom, donor_loader=_boom)
    plan = json.loads(capsys.readouterr().out)
    assert rc == 0 and plan["order"] == list(B.COMPONENT_ORDER)
    assert [(r["component"], r["remaining_approach"], r["remaining_shell"]) for r in plan["components"]] == [(c, 2, 1) for c in B.COMPONENT_ORDER]
    assert "transfer" in plan and plan["refs"]["cpu"] == str(refs / "cpu_G.json")


@needs_donor
def test_collect_refuses_a_transfer_whose_transit_height_leaves_the_workspace_before_any_motion(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=lambda c: (small_budget(c), c["approach"]["start_box_mm"].__setitem__("z", ["UNBOUND", 50.0])))  # low starts: only the transfer lift leaves the box
    refs = teach_all(tmp_path, cfg)
    c = json.loads(cfg.read_text()); G = json.loads((refs / "cpu_fan_G.json").read_text())["tcp_pose"]
    c["workspace_bounds"]["high"][2] = G[2] + 0.08; cfg.write_text(json.dumps(c))  # the lift goes to G.z + 0.10
    rc, h = collect(tmp_path, cfg, refs, operator=ScriptedOperator(confirmations=["GO"]))
    assert rc == 2 and "workspace_bounds" in capsys.readouterr().err and h.worlds[0].robot.count("move_linear") == 0


@needs_donor
def test_collect_ends_on_the_run_outcome_an_unsettled_excursion_is_a_fault_never_a_done(tmp_path, donor, monkeypatch, capsys):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    real = B.wait_settled; calls = []
    def ws(obs, settle, **kw):  # inside collect only the run's holds call B.wait_settled: 6 = excursion 0's post hold (opening: 2)
        r = real(obs, settle, **kw); calls.append(1)
        if len(calls) == 6:
            r.settled, r.reason = False, "injected"
        return r
    monkeypatch.setattr(B, "wait_settled", ws)
    op = ScriptedOperator(confirmations=["GO"] * 5)
    rc, h = collect(tmp_path, cfg, refs, operator=op)
    assert rc == 3 and len(op.prompts) == 1 and "DONE" not in capsys.readouterr().out  # the start prompt only: no boundary, no DONE
    assert ledger_cells(tmp_path)["boardA|p01|cpu_fan"]["incomplete"] == 1 and not list((tmp_path / "out" / "p01" / "_auto_runs").glob("collect_*_cpu_fan_shell"))


@needs_donor
def test_collect_s_inside_a_run_ends_the_command_with_exit_0(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    # polls: transfer legs 0-2, then cpu_fan's approach run: opening 3-8, excursion 0 top 9, its pre hold 10
    op = ScriptedOperator(keys_by_poll={10: "s"}, confirmations=["GO"] * 5)
    rc, h = collect(tmp_path, cfg, refs, operator=op)
    assert rc == 0 and len(op.prompts) == 1 and "run collect again to resume" in capsys.readouterr().out
    assert sorted(ledger_cells(tmp_path)) == ["boardA|p01|cpu_fan"]


# ---------------------------------------------------------------------------
# collect --auto-remove: the skill removes the part
# ---------------------------------------------------------------------------

import csv
import types
from frontier_disassembly.cell import FakeRobot

REPO = Path(__file__).resolve().parents[1]
DIRECT_CSV = REPO / "configs" / "skills" / "graphic_card_direct.csv"
needs_direct_csv = pytest.mark.skipif(not DIRECT_CSV.is_file(), reason="graphic_card_direct.csv is not in this repository")
ZONES = {"cpu_fan": "yellow", "ram": "blue", "connector": "yellow", "graphic_card": "green"}


def csv_rows(path):
    with open(path) as f:
        return list(csv.reader(f))[1:]


def auto_budget(c):
    c["approach"]["auto_remove"]["excursions_per_cell"] = 2
    c["approach"]["budget"]["shell_excursions_per_cell"] = 1
    # sim teaches every G at the sim start; the shipped one is HOME, 0.35 m up, where the fake arm cannot reach cpu_fan's high lift: start 0.2 m lower
    r = FakeRobot(c["sim"]["joints_rad"], B.SIM_TRANSFORM); p = list(r.tcp); p[2] -= 0.2
    c["sim"]["joints_rad"] = [float(v) for v in r._ik(p)]


def auto_setup(tmp_path):
    """Small budgets, G 0.2 m below HOME, and a workspace that holds the SEA-VLA zones (teach-all binds it from the cpu G)."""
    cfg = bound_cfg(tmp_path, mutate=auto_budget); refs = teach_all(tmp_path, cfg)
    c = json.loads(cfg.read_text()); c["workspace_bounds"] = {"low": [-1.0, -1.0, -0.5], "high": [1.0, 1.0, 1.0]}; cfg.write_text(json.dumps(c))
    return cfg, refs


def holding(raw):
    return Harness(mutate_world=lambda w: setattr(w.robot, "gripper_holding_raw", raw))


@pytest.fixture
def fast_skill(monkeypatch):
    """The donor executor sleeps for real (grasp settle, gripper commands); the fake arm arrives at once."""
    mod = B.load_skill_executor(DONOR_ROOT)
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(time=time.time, sleep=lambda s: None))
    return mod


def command_events(tmp_path):
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    return [json.loads(l) for d in sorted(p for p in runs.iterdir() if re.fullmatch(r"collect_\d{8}_\d{6}", p.name)) for l in (d / "journal.jsonl").read_text().splitlines()]


def removal_windows(robot):
    """The robot calls of each skill execution: from the executor's gripper speed 30 to its restore to 255."""
    out, cur = [], None
    for m, a in robot.calls:
        if m == "set_gripper_speed" and a["speed"] == 30:
            cur = []
        elif m == "set_gripper_speed" and a["speed"] == 255 and cur is not None:
            out.append(cur); cur = None
        elif cur is not None:
            cur.append((m, a))
    return out


def dedupe(seq):
    return [v for i, v in enumerate(seq) if i == 0 or v != seq[i - 1]]


@needs_donor
@needs_direct_csv
def test_collect_auto_remove_removes_every_part_but_cpu_with_its_skill_and_carries_it_to_the_csv_zone(tmp_path, donor, fast_skill, capsys):
    cfg, refs = auto_setup(tmp_path); capsys.readouterr()
    op = ScriptedOperator(confirmations=["GO"])
    rc, h = collect(tmp_path, cfg, refs, "--sim", "--auto-remove", operator=op, harness=holding(200))
    out = capsys.readouterr().out
    plan, _ = json.JSONDecoder().raw_decode(out)
    assert plan["auto_remove"] is True and [(r["component"], r["remaining_approach"], r["removal_pending"]) for r in plan["components"]] == [(c, 2, False) for c in B.COMPONENT_ORDER]
    assert rc == 0 and len(h.worlds) == 1 and op.confirmations == [] and len(op.prompts) == 1  # unattended: the start Enter only
    lines = out.splitlines()
    announced = [next(i for i, l in enumerate(lines) if l == f"{c} collected: removing it with its skill (zone {ZONES[c]})") for c in B.COMPONENT_ORDER[:4]]
    assert announced == sorted(announced)
    for c in B.COMPONENT_ORDER[:4]:
        assert f"{c} DONE: approach 2/2, shell 1/1, removed (skill ok)" in out
    assert "cpu DONE: approach 2/2, shell 1/1 (ledger)" in out and "campaign complete for board boardA, config p01" in out
    cells = ledger_cells(tmp_path)
    assert all(cells[f"boardA|p01|{c}"]["removal"]["ok"] is True and cells[f"boardA|p01|{c}"]["removal"]["skill"] == c for c in B.COMPONENT_ORDER[:4])
    assert "removal" not in cells["boardA|p01|cpu"] and all(cells[f"boardA|p01|{c}"]["planned"] == 2 for c in B.COMPONENT_ORDER)
    events = command_events(tmp_path)
    removals = [e for e in events if e["event"] == "b_removal"]
    assert [e["component"] for e in removals] == list(B.COMPONENT_ORDER[:4]) and all(e["ok"] and e["info"]["grasp_verified"] for e in removals)
    homes = {e["component"]: e["ts"] for e in events if e["event"] == "b_home"}
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    for e, nxt in zip(removals, B.COMPONENT_ORDER[1:]):
        shell_end = json.loads(next(runs.glob(f"collect_*_{e['component']}_shell")).joinpath("journal.jsonl").read_text().splitlines()[-1])["ts"]
        assert shell_end < e["ts"] < homes[nxt]
    windows = removal_windows(h.worlds[0].robot)
    assert len(windows) == 4
    for comp, win in zip(B.COMPONENT_ORDER[:4], windows):
        rows = csv_rows(DIRECT_CSV if comp == "graphic_card" else DONOR_ROOT / "configs" / "skills" / f"{comp}.csv")
        assert dedupe([a["pos"] for m, a in win if m == "set_gripper"]) == dedupe([int(r[13]) for r in rows]), comp
        last = [a["pose"] if m == "move_linear" else a["path"][-1][:6] for m, a in win if m in ("move_linear", "move_linear_path")][-1]
        assert last[:3] == pytest.approx([float(v) for v in rows[-1][7:10]], abs=1e-4), comp  # the zone's last absolute row
    gc = windows[3]
    assert [m for m, _ in gc].count("move_joints") == 1  # the donor's wrist reset before the first absolute row


@needs_donor
@needs_direct_csv
def test_collect_auto_remove_grasp_failure_exits_3_and_a_rerun_retries_the_removal_first(tmp_path, donor, fast_skill, capsys):
    cfg, refs = auto_setup(tmp_path); capsys.readouterr()
    op = ScriptedOperator(confirmations=["GO"])
    rc, h = collect(tmp_path, cfg, refs, "--sim", "--auto-remove", operator=op, harness=holding(None))  # nothing held: the fingers close to 230 >= 220
    captured = capsys.readouterr()
    assert rc == 3 and len(op.prompts) == 1 and "cpu_fan collected: removing it with its skill (zone yellow)" in captured.out and "grasp_verified" in captured.err and "re-run collect --auto-remove" in captured.err
    removal = ledger_cells(tmp_path)["boardA|p01|cpu_fan"]["removal"]
    assert removal["ok"] is False and removal["info"]["grasp_verified"] is False and sorted(ledger_cells(tmp_path)) == ["boardA|p01|cpu_fan", "boardA|p01|cpu_fan|shell"]
    n_before = len(command_events(tmp_path))
    op2 = ScriptedOperator(confirmations=["GO"])
    rc, h2 = collect(tmp_path, cfg, refs, "--sim", "--auto-remove", operator=op2, harness=holding(200))
    out = capsys.readouterr().out
    plan, _ = json.JSONDecoder().raw_decode(out)
    assert plan["components"][0] == {"component": "cpu_fan", "remaining_approach": 0, "remaining_shell": 0, "shell_skipped": None, "done": False, "removal_pending": True}
    assert rc == 0 and "campaign complete" in out and len(op2.prompts) == 1 and "cpu_fan collected: removing it with its skill (zone yellow)" in out
    after = command_events(tmp_path)[n_before:]
    seq = [e for e in after if e["event"] in ("b_home", "b_transfer", "b_removal") or (e["event"] == "route_leg" and e["leg"] == "approach_descend")]
    assert [(e["event"], e.get("component")) for e in seq[:4]] == [("b_home", "cpu_fan"), ("b_transfer", "cpu_fan"), ("route_leg", None), ("b_removal", "cpu_fan")]
    G = json.loads((refs / "cpu_fan_G.json").read_text())["tcp_pose"]
    assert seq[2]["requested_pose"] == pytest.approx(G) and seq[3]["ok"] is True
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    assert len(list(runs.glob("collect_*_cpu_fan"))) == 1 and len(list(runs.glob("collect_*_cpu_fan_shell"))) == 1  # no new approach run for it
    assert ledger_cells(tmp_path)["boardA|p01|cpu_fan"]["removal"]["ok"] is True


# ---------------------------------------------------------------------------
# the above run (starts straight above the goal)
# ---------------------------------------------------------------------------


def above_budget(c):
    small_budget(c); c["approach"]["budget"]["above_excursions_per_cell"] = 2; c["approach"]["above_mm"] = [1.0, 20.0]
    for comp in ("cpu_fan", "ram"): c["components"][comp]["preinsert_height_mm"] = None  # bound_cfg sets them; an above run needs none


@needs_donor
def test_collect_adds_the_above_run_with_its_own_ledger_cell_and_only_the_recorded_descent(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=above_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    op = ScriptedOperator(confirmations=["GO"] * 5)
    rc, h = collect(tmp_path, cfg, refs, operator=op)
    out = capsys.readouterr().out
    assert rc == 0 and "its shell run and its above run" in op.prompts[0][0]
    assert "cpu_fan DONE: approach 2/2, shell 1/1, above 2/2 (ledger)" in op.prompts[1][0] and "cpu DONE: approach 2/2, shell 1/1, above 2/2 (ledger)" in out
    cells = ledger_cells(tmp_path)
    for c in B.COMPONENT_ORDER:
        assert (cells[f"boardA|p01|{c}"]["completed"], cells[f"boardA|p01|{c}|shell"]["completed"], cells[f"boardA|p01|{c}|above"]["completed"]) == (2, 1, 2)
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    man = json.loads(next(runs.glob("collect_*_connector_above")).joinpath("run_manifest.json").read_text())
    assert man["above_starts"] is True and man["shell_starts"] is False and len(man["visits"]) == 2 and man["summary"]["stop_reason"] == "plan_exhausted"
    for v in man["visits"]:
        assert v["start_above"] is True and v["demo_sources_available"] == ["recorded_approach"] and v["visit_outcome"] == "settled_at_goal"
        assert v["start_offset_mm_tool"]["x"] == 0.0 == v["start_offset_mm_tool"]["y"] and 1.0 <= v["start_offset_mm_tool"]["z"] <= 20.0
        assert v["start_pose_measured"][:2] == pytest.approx(v["goal_pose"][:2], abs=1e-6) and v["start_pose_measured"][2] > v["goal_pose"][2]
        meta = json.loads((Path(v["episode_dir"]) / "episode_meta.json").read_text())
        assert meta["start_above"] is True and meta["demo_sources_available"] == ["recorded_approach"]
        assert [(s["phase"], s["role"]) for s in meta["segments"]][-2:] == [("b_scripted_approach", None), ("b_hold_at_goal", "post")]
    plain = json.loads(next(runs.glob("collect_*_connector")).joinpath("run_manifest.json").read_text())
    assert plain["above_starts"] is False and all(v["start_above"] is False and v["demo_sources_available"] == ["recorded_approach", "time_reversed_setup"] for v in plain["visits"])
    rc, h2 = collect(tmp_path, cfg, refs, operator=ScriptedOperator())
    assert rc == 0 and h2.worlds == [] and "connector done: approach 2/2, shell 1/1, above 2/2 (ledger)" in capsys.readouterr().out


@needs_donor
def test_collect_dry_run_lists_the_above_run_only_for_a_config_that_has_its_budget(tmp_path, capsys):
    cfg = bound_cfg(tmp_path, mutate=above_budget); refs = teach_all(tmp_path, cfg); capsys.readouterr()
    args = ["collect", "--config-id", "p01", "--board-id", "boardA", "--refs", str(refs), "--output-root", str(tmp_path / "out"), "--dry-run"]
    assert B.main(args + ["--config", str(cfg)], world_builder=_boom, donor_loader=_boom) == 0
    assert [(r["remaining_approach"], r["remaining_shell"], r["remaining_above"]) for r in json.loads(capsys.readouterr().out)["components"]] == [(2, 1, 2)] * 5
    old = bound_cfg(tmp_path, name="old.json", mutate=small_budget)
    assert B.main(args + ["--config", str(old)], world_builder=_boom, donor_loader=_boom) == 0
    assert all("remaining_above" not in r for r in json.loads(capsys.readouterr().out)["components"])


def test_run_above_plans_one_vertical_descent_per_excursion_and_refuses_what_it_cannot_run(tmp_path, capsys):
    cfg = bound_cfg(tmp_path, mutate=above_budget); ref = teach(tmp_path, cfg, comp="connector"); capsys.readouterr()
    common = ["run", "--config-id", "p01", "--component", "connector", "--reference", str(ref), "--num-excursions", "3", "--output-root", str(tmp_path / "out"), "--dry-run"]
    assert B.main(common + ["--config", str(cfg), "--mode", "approach", "--above"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "straight above the goal, 1 to 20 mm" in plan["starts"] and plan["params"]["above_mm"] == [1.0, 20.0] and len(plan["plans"]) == 3
    for pl, script in zip(plan["plans"], plan["scripts"]):
        assert pl["start_above"] and pl["rotation"] is None and [leg[0] for leg in script[3]["legs"]] == ["approach_descend"]
    assert B.main(common + ["--config", str(cfg), "--mode", "approach", "--above", "--shell"]) == 2 and "two kinds of start" in capsys.readouterr().err
    old = bound_cfg(tmp_path, name="old.json", mutate=small_budget)
    assert B.main(common + ["--config", str(old), "--mode", "approach", "--above"]) == 2 and "approach.above_mm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        B.main(common + ["--config", str(cfg), "--mode", "static", "--num-positions", "2", "--above"])


@needs_donor
def test_above_run_with_the_blended_setup_settles_on_its_starts_and_goals(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=lambda c: (above_budget(c), c["motion"].__setitem__("blend_radius_m", 0.01))); ref = teach(tmp_path, cfg, comp="connector")
    rc = B.main(["run", "--config", str(cfg), "--config-id", "p01", "--component", "connector", "--reference", str(ref), "--mode", "approach", "--above", "--num-excursions", "3",
                 "--output-root", str(tmp_path / "out"), "--sim"], operator=ScriptedOperator(confirmations=["GO"]), world_builder=Harness())
    man = json.loads(next((tmp_path / "out" / "p01" / "_auto_runs").glob("approach_*_connector")).joinpath("run_manifest.json").read_text())
    assert rc == 0 and man["summary"]["completed"] == 3 and man["summary"]["fault"] is None
    for v in man["visits"]:
        assert v["visit_outcome"] == "settled_at_goal" and v["start_pose_measured"] == pytest.approx(v["start_pose_requested"], abs=1e-6)


@needs_donor
def test_collect_transfer_ends_at_the_height_of_lateral_travel_over_G(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=small_budget); refs = teach_all(tmp_path, cfg)
    rc, h = collect(tmp_path, cfg, refs, operator=ScriptedOperator(confirmations=["GO", "no"]))
    runs = tmp_path / "out" / "p01" / "_auto_runs"
    cmd_dir = next(p for p in runs.iterdir() if re.fullmatch(r"collect_\d{8}_\d{6}", p.name))
    tr = next(json.loads(l) for l in (cmd_dir / "journal.jsonl").read_text().splitlines() if json.loads(l)["event"] == "b_transfer")
    G = json.loads((refs / "cpu_fan_G.json").read_text())["tcp_pose"]
    assert rc == 0 and tr["component"] == "cpu_fan" and tr["target"][2] == pytest.approx(G[2] + 0.008)  # the fan's region tops out at G: 0 + clearance 8
    c = json.loads(cfg.read_text()); geom = B.component_geometry(c, "connector")[0]
    from frontier_disassembly import experiment_b_approach as A
    assert A.z_ref(G, geom) + c["components"]["connector"]["approach_clearance_mm"] / 1000 == pytest.approx(G[2] + 0.015)  # a region that tops out 5 mm over G: 5 + 10
