"""Manual raw SOURCE expert-approach recorder (``capture expert``): public CLI and persisted records.

CPU/inert only: fake arm, fake cameras, no sockets, no devices. The simulated joystick is a scripted
owner; the real JoystickAgent is exercised in test_v2_cell_io.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frontier_disassembly import capture as CAP
from frontier_disassembly import cell as C
from frontier_disassembly import expert as E
from test_cell import EXAMPLE_CELL, TEST_TRANSFORM

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

TASK_LEVEL_KEYS = ("region", "axis_map", "crop", "gripper", "reference_path", "path_constraints")
TOP_LEVEL_TASK_KEYS = ("workspace_bounds", "anchor_return_tolerance", "anchor_reset_route", "path_constraints")


def expert_cell_raw(*, config_id: str = "cfg_A1", native: tuple[int, int] = (320, 240), home_gripper: int | None = None, fresh_wait_s: float | None = None) -> dict:
    """The example cell with only physical endpoints + identity + transform bound; every task-level binding ABSENT."""
    raw = json.loads(EXAMPLE_CELL.read_text())
    raw["board_id"] = "source_board_A"
    raw["source_config_id"] = config_id
    raw["tcp_transform"] = dict(TEST_TRANSFORM)
    raw["cameras"]["native"] = {"width": native[0], "height": native[1]}
    for k in TOP_LEVEL_TASK_KEYS:
        raw.pop(k, None)
    for comp in raw["components"].values():
        for k in TASK_LEVEL_KEYS:
            comp.pop(k, None)
    raw["components"]["ram"]["target_instance_id"] = "ram_slot_1"
    if home_gripper is not None:
        raw["home"]["gripper_pos"] = home_gripper
    if fresh_wait_s is not None:
        raw["motion"]["fresh_obs_max_wait_s"] = fresh_wait_s
    return raw


def write_cell(tmp_path: Path, raw: dict) -> Path:
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    return p


def run_cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), CUDA_VISIBLE_DEVICES="")
    return subprocess.run([PY, "-m", "frontier_disassembly.capture", *args], capture_output=True, text=True, env=env, cwd=str(REPO), input=stdin if stdin is not None else "", timeout=300)


def expert_args(cell: Path, run_root: Path, *extra: str, component: str = "ram") -> list[str]:
    return ["expert", "--cell", str(cell), "--component", component, "--operator-id", "op_test", "--run-root", str(run_root), *extra]


# ---------------------------------------------------------------------------
# Public CLI: what is required, what is not
# ---------------------------------------------------------------------------


def test_cli_sim_records_with_every_task_binding_absent(tmp_path):
    raw = expert_cell_raw()
    # prove the fixture really has everything task-level absent/unbound
    for k in TOP_LEVEL_TASK_KEYS:
        assert k not in raw
    for comp in raw["components"].values():
        for k in TASK_LEVEL_KEYS:
            assert k not in comp
    cell = write_cell(tmp_path, raw)
    r = run_cli(*expert_args(cell, tmp_path / "runs", "--sim"), stdin="r\ny\nlooked fine\nquit\n")
    assert r.returncode == 0, r.stderr
    (run_dir,) = list((tmp_path / "runs").iterdir())
    manifest = json.loads((run_dir / "expert_manifest.json").read_text())
    assert manifest["exit_code"] == 0 and manifest["split"] == "unassigned" and manifest["source_config_id"] == "cfg_A1"
    for k in ("components.*.region", "components.*.axis_map", "components.*.crop", "workspace_bounds", "anchor_return_tolerance", "anchor_reset_route", "path_constraints", "reference"):
        assert k in manifest["not_required_for_manual_raw_recording"]
    assert manifest["recorder_profile"]["cadence_claim"].startswith("none")
    (seg_dir,) = list((run_dir / "segments").iterdir())
    seg = json.loads((seg_dir / "segment.json").read_text())
    assert seg["status"] == "recorded" and seg["operator_acceptance"] == "success" and seg["bc_candidate"] is True
    assert seg["reference_id"] is None and seg["split"] == "unassigned"
    assert json.loads((seg_dir / "expert_review.json").read_text())["notes"] == "looked fine"


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda r: r.pop("source_config_id"), "source_config_id"),
        (lambda r: r.__setitem__("source_config_id", "UNBOUND"), "source_config_id"),
        (lambda r: r["components"]["ram"].__setitem__("target_instance_id", "UNBOUND"), "target_instance_id"),
        (lambda r: r["components"]["ram"].pop("target_instance_id"), "target_instance_id"),
        (lambda r: r.__setitem__("tcp_transform", json.loads(EXAMPLE_CELL.read_text())["tcp_transform"]), "tcp_transform"),
        (lambda r: r.__setitem__("board_id", "UNBOUND"), "board_id"),
    ],
)
def test_cli_refuses_when_identity_or_transform_is_missing(tmp_path, mutate, needle):
    raw = expert_cell_raw()
    mutate(raw)
    cell = write_cell(tmp_path, raw)
    r = run_cli(*expert_args(cell, tmp_path / "runs", "--sim"), stdin="r\ny\n\nquit\n")
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "REFUSED" in r.stderr and needle in r.stderr
    assert not (tmp_path / "runs").exists()  # refused before any run directory or client existed


def test_cli_refuses_live_without_confirmation_and_without_a_tty(tmp_path):
    raw = expert_cell_raw()
    (tmp_path / "map.json").write_text("{}")
    raw["joystick"].update(donor_root=str(tmp_path), default_button_map=str(tmp_path / "map.json"), correction_button_map=str(tmp_path / "map.json"))
    cell = write_cell(tmp_path, raw)
    r = run_cli(*expert_args(cell, tmp_path / "runs", "--live"))
    assert r.returncode == 2 and "confirm-hardware" in r.stderr
    r = run_cli(*expert_args(cell, tmp_path / "runs", "--live", "--confirm-hardware"), stdin="")
    assert r.returncode == 2 and "TTY" in r.stderr
    assert not (tmp_path / "runs").exists()  # no run dir, hence no client was ever built


def test_manual_recording_never_goes_through_generic_cell_validation(tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise AssertionError("generic CellConfig.validate/problems must not gate manual raw recording")

    monkeypatch.setattr(C.CellConfig, "validate", boom)
    monkeypatch.setattr(C.CellConfig, "problems", boom)
    monkeypatch.setattr(C.ComponentProfile, "problems", boom)
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    rc = run.go(["r", "y", "", "quit"])
    assert rc == 0


# ---------------------------------------------------------------------------
# In-process harness around the public ``main`` (injection seam is the CLI's own)
# ---------------------------------------------------------------------------


class PollingOwner(C.JoystickOwner):
    """Holds joystick ownership (like a human driving) until the operator hook reports ``q``."""

    def __init__(self, robot, max_s: float = 6.0):
        self.robot = robot
        self.max_s = max_s

    def run_until_finish(self, operator, journal):
        t0 = time.time()
        while time.time() - t0 < self.max_s:
            if operator.poll() == "q":
                raise C.HardAbortRequested("operator/guard q")
            self.robot.command_cartesian_velocity([0.0, 0.0, -0.005, 0, 0, 0], acceleration=0.5, time_running=0.1, gripper_vel=0.0)
            time.sleep(0.05)
        return {"finish_event": "finish_recording", "finish_event_at": time.time(), "moves_applied": 0, "closed": True, "button_map_restored": True}


class AbortingOwner(C.JoystickOwner):
    def __init__(self, robot):
        self.robot = robot

    def run_until_finish(self, operator, journal):
        self.robot.command_cartesian_velocity([0.0, 0.0, -0.01, 0, 0, 0], acceleration=0.5, time_running=0.1, gripper_vel=0.0)
        time.sleep(0.25)
        raise C.HardAbortRequested("operator q during joystick ownership")


class GripperOwner(C.JoystickOwner):
    """Drives down, and part-way through the operator closes/opens the gripper to a genuine raw 255 via the robot."""

    def __init__(self, robot, command_log, set_raw: int):
        self.robot, self.log, self.set_raw = robot, command_log, set_raw

    def run_until_finish(self, operator, journal):
        for i in range(12):
            gv = 1.0 if i == 5 else 0.0
            if i == 5:
                self.robot.set_gripper(self.set_raw)
            self.robot.command_cartesian_velocity([0.0, 0.0, -0.01, 0, 0, 0], acceleration=0.5, time_running=0.1, gripper_vel=gv)
            if self.log is not None:
                self.log({"t": time.time(), "type": "velocity", "velocity": [0.0, 0.0, -0.01, 0, 0, 0], "gripper_vel": gv})
            time.sleep(0.1)
        return {"finish_event": "finish_recording", "finish_event_at": time.time(), "moves_applied": 12, "closed": True, "button_map_restored": True}


class RunHarness:
    """Runs ``capture expert --sim`` in-process through ``capture.main`` with the CLI's own injection seams."""

    def __init__(self, tmp_path: Path, monkeypatch, raw: dict, *, fps: float = 10.0, writer_threads: int = 2, queue_max: int = 24):
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.cell_path = write_cell(tmp_path, raw)
        self.cell = C.load_cell_config(self.cell_path)
        self.fps, self.writer_threads, self.queue_max = fps, writer_threads, queue_max
        self.clients: list[C.Clients] = []
        self.observers: list[C.Observer] = []
        self.camera_reader_threads: dict[int, set[int]] = {}
        orig_build = E.build_sim_clients

        def capture_clients(*a, **k):
            c = orig_build(*a, **k)
            self.clients.append(c)
            return c

        monkeypatch.setattr(E, "build_sim_clients", capture_clients)
        orig_read = C.FakeCamera.read
        reads = self.camera_reader_threads

        def spy_read(cam, img_size=None):
            reads.setdefault(id(cam), set()).add(threading.get_ident())
            return orig_read(cam, img_size)

        monkeypatch.setattr(C.FakeCamera, "read", spy_read)
        self.observer_wrapper = None
        self.joystick_factory = None
        self.op = None
        self.run_dir: Path | None = None

    def _observer_builder(self):
        obs = C.build_sim_observer(self.cell, self.clients[0])
        if self.observer_wrapper is not None:
            obs = self.observer_wrapper(obs)
        self.observers.append(obs)
        return obs

    def go(self, answers: list[str | None], extra: tuple[str, ...] = (), phase_keys=None) -> int:
        self.op = C.ScriptedOperator(answers=answers, phase_keys=phase_keys)
        injected = {"operator": self.op, "observer_builder": self._observer_builder}
        if self.joystick_factory is not None:
            injected["joystick_owner_factory"] = lambda log: self.joystick_factory(self.clients[0].robot, log)
        args = expert_args(self.cell_path, self.tmp_path / "runs", "--sim", "--fps", str(self.fps), "--writer-threads", str(self.writer_threads), "--queue-max", str(self.queue_max), *extra)
        rc = CAP.main(args, **injected)
        dirs = list((self.tmp_path / "runs").iterdir())
        assert len(dirs) == 1
        self.run_dir = dirs[0]
        return rc

    def segments(self) -> list[Path]:
        return sorted((self.run_dir / "segments").iterdir())

    def segment(self, i: int = 0) -> dict:
        return json.loads((self.segments()[i] / "segment.json").read_text())

    def frames(self, i: int = 0) -> list[dict]:
        return [json.loads(l) for l in (self.segments()[i] / "frames.jsonl").read_text().splitlines() if l.strip()]

    def journal(self) -> list[dict]:
        return [json.loads(l) for l in (self.run_dir / "journal.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------------------
# Persisted-record contract
# ---------------------------------------------------------------------------


def test_every_frame_has_native_png_pair_with_matching_hash_and_contiguous_indices(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["r", "y", "", "quit"]) == 0
    seg_dir = run.segments()[0]
    rows = run.frames()
    seg = run.segment()
    assert len(rows) >= 8
    assert [r["frame_index"] for r in rows] == list(range(len(rows)))  # contiguous
    cam = run.observers[0].cameras
    for r in rows:
        for key, cam_name in (("wrist_native", "wrist"), ("base_native", "base")):
            ref = r["images"][key]
            p = seg_dir / ref["path"]
            assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == ref["sha256"]
            img = np.asarray(Image.open(p))
            assert img.shape == (240, 320, 3) and (ref["width"], ref["height"]) == (320, 240)  # native size, never resized
            # lossless: identical to the camera's source array outside the stamped 8-pixel read counter
            src = cam[cam_name]._base_img
            assert np.array_equal(img[1:], src[1:]) and np.array_equal(img[0, 8:], src[0, 8:])
        assert r["state_timestamp_source"] == "robot_obs_buffer_sample"
        assert r["control_source"] == "human_joystick:op_test"
    n_png = len(list((seg_dir / "images" / "native").glob("f*__*.png")))
    assert n_png == 2 * len(rows)  # no image without a row, no row without both images
    # producer timestamps advance strictly (no duplicated camera frame recorded twice)
    wts = [r["wrist_timestamp"] for r in rows]
    assert all(b > a for a, b in zip(wts, wts[1:]))
    rec = seg["recorder"]
    assert rec["frame_indices_contiguous"] is True and rec["native_lossless_every_frame"] is True
    assert rec["frames_written"] == rec["frames_accepted_for_write"] == len(rows) and rec["frames_lost_after_acceptance"] == 0
    assert seg["frames_file_sha256"] == CAP.file_hash(seg_dir / "frames.jsonl")


def test_cadence_drops_and_stale_are_measured_from_timestamps_not_assumed(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw(), fps=8.0)
    assert run.go(["r", "y", "", "quit"]) == 0
    rec = run.segment()["recorder"]
    rows = run.frames()
    ts = np.array([r["wrist_timestamp"] for r in rows])
    d = np.diff(ts)
    assert rec["requested_fps"] == 8.0
    assert rec["achieved_fps_producer_time"] == pytest.approx((len(ts) - 1) / (ts[-1] - ts[0]), rel=1e-9)  # recomputed independently from the persisted rows
    assert rec["dt_median_s"] == pytest.approx(float(np.median(d))) and rec["dt_max_s"] == pytest.approx(float(d.max()))
    for k in ("dt_wrist_timestamp", "dt_base_timestamp", "dt_state_timestamp", "dt_captured_at"):
        assert rec[k]["n"] == len(rows)
    assert rec["dropped_writer_queue_full"] == len(rec["drops"]) == 0
    assert rec["stale_skipped"] == 0 and rec["gaps_filled_from_commands"] is False
    assert rec["timestamps_are_producer_timestamps"] is True
    assert "0.1 s" in rec["gripper_note"]  # the observed gripper may lag by the donor cache TTL
    # the achieved rate is the measured one; the recorder never rewrites it to the request
    assert abs(rec["achieved_fps_producer_time"] - 8.0) < 1.5


def test_recorder_owns_separate_connections_and_never_touches_the_motion_client(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["r", "y", "", "quit"]) == 0
    seg = run.segment()
    robot = run.clients[0].robot
    obs = run.observers[0]
    rec_ident = seg["recorder"]["recorder_thread_ident"]
    main_ident = threading.get_ident()
    assert rec_ident is not None and rec_ident != main_ident
    # zero calls from the recorder thread on the motion client (the arm object IS the sim's robot AND obs-port client)
    assert rec_ident not in robot.call_threads and len(robot.call_threads) == len(robot.calls)
    assert any(m == "command_cartesian_velocity" for m, _ in robot.calls)  # the motion client really was used, by the joystick owner
    # the recorder used a DISTINCT observer: its own read-only obs view and its own cameras
    assert obs is not None and obs.obs is not run.clients[0].obs and obs.owner == "recorder" and seg["recorder"]["observer_owner"] == "recorder"
    obs_threads = {t for _, t in obs.obs.calls}
    assert rec_ident in obs_threads and obs_threads <= {rec_ident, main_ident}  # main only for the pre-start warm-up
    for name in ("wrist", "base"):
        mine = run.camera_reader_threads[id(obs.cameras[name])]
        theirs = run.camera_reader_threads[id(run.clients[0].cameras[name])]
        assert rec_ident in mine and rec_ident not in theirs  # recorder never read the main-thread cameras
        assert obs.cameras[name] is not run.clients[0].cameras[name]
    assert obs.obs.closed and all(c.closed for c in obs.cameras.values())  # recorder connections released
    assert not run.clients[0].robot.closed or run.journal()[-1]["event"]  # (main clients are closed by cmd_expert at exit)


def test_pre_motion_and_post_stop_states_are_settled_fresh_and_measured(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["r", "y", "", "quit"]) == 0
    seg_dir = run.segments()[0]
    seg, rows = run.segment(), run.frames()
    pre = json.loads((seg_dir / "pre_motion_state.json").read_text())
    post = json.loads((seg_dir / "post_stop_state.json").read_text())
    for st in (pre, post):
        assert st["settle"]["settled"] is True and st["settle"]["reason"] == "settled"
        assert st["freshness"]["fresh"] is True and st["freshness"]["ages_measured_after_blocking_reads"] is True
        for k in ("wrist_native", "base_native"):
            ref = st["images"][k]
            assert hashlib.sha256((seg_dir / ref["path"]).read_bytes()).hexdigest() == ref["sha256"]
    q_final = run.clients[0].robot.q
    assert np.allclose(post["joint_positions"], q_final, atol=1e-9)
    assert not np.allclose(pre["joint_positions"], post["joint_positions"], atol=1e-4)  # the arm really moved in between
    assert np.allclose(pre["joint_positions"], rows[0]["joint_positions"], atol=1e-9)  # first recorded frame IS the pre-motion hold
    assert pre["captured_at"] < rows[0]["captured_at"] and rows[-1]["captured_at"] < post["captured_at"]
    phases = {p["phase"]: p for p in seg["phases"]}
    assert list(phases)[0] == "pre_motion_settled" and list(phases)[-1] == "post_stop_settled"
    assert {"recording_pre_motion_hold", "expert_approach", "post_stop_settle"} <= set(phases)
    a, b = phases["expert_approach"]["frames"]
    assert phases["recording_pre_motion_hold"]["frames"] == [0, a - 1] and phases["post_stop_settle"]["frames"][0] == b + 1
    assert seg["quality_flags"] == {k: True for k in seg["quality_flags"]} and seg["quality_ok"] is True
    # operator/teacher provenance and the deferred-conversion rules
    assert seg["teacher"]["kind"] == "human_operator_joystick" and seg["teacher"]["scripted_teacher"] is False
    assert seg["trained_on"] is False and "candidate only" in seg["training_status"]
    assert seg["bc_targets_rule"].startswith("future BC uses observed successors")
    assert seg["tcp_transform"]["transform_id"] == TEST_TRANSFORM["transform_id"]


def test_stop_is_only_a_segment_annotation_and_commands_are_logged_separately(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["r", "y", "", "quit"]) == 0
    seg_dir = run.segments()[0]
    seg, rows = run.segment(), run.frames()
    sb = seg["stop_boundary"]
    assert sb["authority"] == "operator_R34_finish_recording" and "semantic annotation only" in sb["encoding"]
    assert sb["frame_index_at_or_before"] is not None and sb["finish_event_at"] is not None
    # no STOP sentinel anywhere in the observation rows or states
    def keys_of(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys_of(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys_of(v)

    assert "stop" not in json.dumps(rows).lower()
    for name in ("pre_motion_state.json", "post_stop_state.json"):
        assert not [k for k in keys_of(json.loads((seg_dir / name).read_text())) if "stop" in k.lower()]
    assert all(r["gripper_raw_observed"] == 3 for r in rows)  # the fake arm's real gripper value; STOP did not touch it
    cmds = [json.loads(l) for l in (seg_dir / "joystick_commands.jsonl").read_text().splitlines()]
    assert cmds and all(c["kind"] == "commanded_not_observed" and c["type"] == "velocity" for c in cmds)
    assert all("joint_positions" not in c for c in cmds)  # commands never masquerade as observations


@pytest.mark.parametrize("start_raw", [3, 255])
def test_an_observed_gripper_255_is_recorded_as_255_not_erased_or_converted(tmp_path, monkeypatch, start_raw):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw(home_gripper=start_raw))
    run.joystick_factory = lambda robot, log: GripperOwner(robot, log, set_raw=255)
    assert run.go(["r", "y", "", "quit"]) == 0
    seg_dir = run.segments()[0]
    rows = run.frames()
    raws = [r["gripper_raw_observed"] for r in rows]
    norms = [r["gripper_norm_observed"] for r in rows]
    assert raws[-1] == 255 and 255 in raws
    assert norms[-1] == pytest.approx(1.0)  # as read from the obs channel, not rescaled
    assert set(raws) <= {3, 255}  # nothing synthesized in between, nothing erased
    if start_raw == 3:
        assert raws[0] == 3  # the transition is visible in the data
    pre = json.loads((seg_dir / "pre_motion_state.json").read_text())
    post = json.loads((seg_dir / "post_stop_state.json").read_text())
    assert pre["gripper_raw_observed"] == start_raw and post["gripper_raw_observed"] == 255
    assert run.segment()["observed_gripper_values_preserved_as_read"] is True
    # the commanded gripper velocity is logged as a command only
    cmds = [json.loads(l) for l in (seg_dir / "joystick_commands.jsonl").read_text().splitlines()]
    assert any(c["gripper_vel"] == 1.0 and c["kind"] == "commanded_not_observed" for c in cmds)


def test_acceptance_matrix_and_bc_candidate_only_for_accepted_quality_ok_segments(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["r", "y", "", "r", "n", "bad approach", "r", "?", "", "quit"]) == 0
    segs = [run.segment(i) for i in range(3)]
    assert [s["operator_acceptance"] for s in segs] == ["success", "failure", "uncertain"]
    assert [s["bc_candidate"] for s in segs] == [True, False, False]
    assert all(s["quality_ok"] for s in segs)  # quality alone is never enough
    assert "operator_acceptance_failure" in segs[1]["bc_blockers"] and "operator_acceptance_uncertain" in segs[2]["bc_blockers"]
    assert len({s["segment_id"] for s in segs}) == 3
    index = [json.loads(l) for l in (run.run_dir / "segments_index.jsonl").read_text().splitlines()]
    assert [i["bc_candidate"] for i in index] == [True, False, False]
    review = json.loads((run.segments()[1] / "expert_review.json").read_text())
    assert review["acceptance"] == "failure" and review["notes"] == "bad approach"
    assert review["segment_canonical_sha256"] == CAP.canonical_hash(segs[1])
    assert all(s["split"] == "unassigned" for s in segs)


def test_setup_motion_is_journaled_but_never_recorded_as_data_or_bc(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    assert run.go(["", "r", "y", "", "quit"]) == 0
    seg = run.segment()
    setup = seg["setup_motion_before_pre_state"]
    assert setup["performed"] is True and setup["bc_data"] is False and setup["densely_recorded"] is False
    assert (run.run_dir / setup["commands_file"]).exists()
    ev = [e["event"] for e in run.journal()]
    assert ev.index("setup_begin") < ev.index("setup_end") < ev.index("recording_start")
    rows = run.frames()
    assert min(r["captured_at"] for r in rows) > seg["recording_started_at"] - 1e-3  # nothing from before recording started
    # only recording frames exist as per-frame images (setup wrote none)
    assert len(list((run.segments()[0] / "images" / "native").glob("f*__*.png"))) == 2 * len(rows)
    assert len(run.segments()) == 1


# ---------------------------------------------------------------------------
# Failure handling: truthful, bounded, no continuation
# ---------------------------------------------------------------------------


def test_hard_abort_during_recording_halts_without_reset_and_is_not_bc(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    run.joystick_factory = lambda robot, log: AbortingOwner(robot)
    rc = run.go(["r", "y", "", "quit"])
    assert rc == 3
    seg = run.segment()
    assert seg["status"] == "aborted" and seg["bc_candidate"] is False and "hard abort" in seg["fault"]
    assert not (run.segments()[0] / "expert_review.json").exists()  # nothing accepted, nothing reviewed
    calls = [m for m, _ in run.clients[0].robot.calls]
    assert {"speed_stop", "stop_linear", "servo_stop"} <= set(calls)  # full stop stack
    assert "move_joints" not in calls and "move_linear" not in calls  # no HOME / reset / continuation after the fault
    assert (run.run_dir / "expert_manifest.json").exists() and json.loads((run.run_dir / "expert_manifest.json").read_text())["exit_code"] == 3
    assert any(e["event"] == "expert_halt" for e in run.journal())
    assert seg["recorder"]["recorder_thread_stopped"] is True


def test_recorder_failure_stops_the_arm_instead_of_continuing_unrecorded(tmp_path, monkeypatch):
    class FlakyView(C.ReadOnlyObsView):
        def __init__(self, inner):
            self.__dict__.update(inner.__dict__)
            self.n = 0

        def get_observations_at(self, t):
            self.n += 1
            if self.n > 3:
                raise RuntimeError("obs server vanished")
            return super().get_observations_at(t)

    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    run.observer_wrapper = lambda o: C.Observer(obs=FlakyView(o.obs), cameras=o.cameras, mode=o.mode, owner="recorder")
    run.joystick_factory = lambda robot, log: PollingOwner(robot)
    t0 = time.time()
    rc = run.go(["r", "y", "", "quit"])
    assert rc == 3 and time.time() - t0 < 20  # the guard turned the recorder failure into a stop, well before the joystick owner's 6 s cap
    seg = run.segment()
    assert seg["status"] == "aborted" and "recorder failed" in seg["fault"] and seg["bc_candidate"] is False
    assert any("obs server vanished" in e for e in seg["recorder"]["errors"])
    assert seg["recorder"]["recorder_failure_stopped_arm"] is True
    assert {"speed_stop", "stop_linear", "servo_stop"} <= {m for m, _ in run.clients[0].robot.calls}
    # frames captured before the failure are kept and honest (3 observations succeeded)
    assert len(run.frames()) == seg["recorder"]["frames_written"] <= 3


def test_stale_frames_are_counted_and_skipped_never_filled(tmp_path, monkeypatch):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw(fresh_wait_s=0.05))

    def freeze(o):
        for cam in o.cameras.values():
            cam.freeze()  # warm-up has already seen real timestamps; from here the producer is dead
        return o

    # the observer's producer publishes nothing new after creation: at most one frame can ever be accepted
    run.observer_wrapper = freeze
    assert run.go(["r", "y", "", "quit"]) == 0
    seg = run.segment()
    rec = seg["recorder"]
    assert rec["stale_skipped"] >= 3
    assert any("cameras_did_not_advance" in s["reasons"] for s in rec["stale"])
    assert rec["frames_written"] <= 1  # a frozen producer yields at most one new frame; nothing is interpolated or repeated
    assert rec["frames_written"] == len(run.frames())
    assert seg["bc_candidate"] is False and seg["quality_flags"]["at_least_two_frames"] is False


def test_writer_queue_overflow_is_reported_as_drops_with_real_time_gaps(tmp_path, monkeypatch):
    real_save = E.save_png_lossless

    def slow_save(*a, **k):
        time.sleep(0.4)
        return real_save(*a, **k)

    monkeypatch.setattr(E, "save_png_lossless", slow_save)
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw(), fps=10.0, writer_threads=1, queue_max=1)
    assert run.go(["r", "y", "", "quit"]) == 0
    rec = run.segment()["recorder"]
    rows = run.frames()
    assert rec["dropped_writer_queue_full"] > 0 and rec["dropped_writer_queue_full"] == len(rec["drops"])
    assert rec["frame_indices_contiguous"] is True  # indices count ACCEPTED frames only
    assert rec["frames_written"] == rec["frames_accepted_for_write"] == len(rows)
    dropped_ts = {d["wrist_timestamp"] for d in rec["drops"]}
    assert dropped_ts.isdisjoint({r["wrist_timestamp"] for r in rows})  # dropped frames are absent, not backfilled
    assert rec["dt_max_s"] > 1.5 * (1.0 / 10.0)  # the real gap shows up in the measured timing
    assert rec["achieved_fps_producer_time"] < 10.0


def test_recorder_stop_is_bounded_when_a_read_blocks_forever(tmp_path):
    release = threading.Event()

    class BlockingObs:
        def get_observations_at(self, t):
            release.wait(30)
            raise RuntimeError("released")

    cams = {n: C.FakeCamera(n, shape=(24, 32, 3), seed=i) for i, n in enumerate(("wrist", "base"))}
    observer = C.Observer(obs=BlockingObs(), cameras=cams, mode="sim", owner="recorder")
    rec = E.FrameRecorder(observer, tmp_path / "seg", transform=None, fps=10.0, max_age_s=0.5, max_wait_s=0.1, control_source="t", join_timeout_s=0.5)
    rec.start()
    time.sleep(0.2)
    t0 = time.time()
    stats = rec.stop()
    try:
        assert time.time() - t0 < 5.0  # bounded, did not wait for the blocked read
        assert stats["recorder_thread_stopped"] is False
        assert any("did_not_stop" in e for e in stats["errors"])
        assert stats["native_lossless_every_frame"] is False and stats["frames_written"] == 0
        assert (tmp_path / "seg" / "frames.jsonl").exists()
    finally:
        release.set()


def test_recorder_refuses_a_non_recorder_owned_observer(tmp_path):
    cams = {n: C.FakeCamera(n, shape=(24, 32, 3)) for n in ("wrist", "base")}
    with pytest.raises(ValueError):
        E.FrameRecorder(C.Observer(obs=object(), cameras=cams, mode="sim", owner="main"), tmp_path, transform=None, fps=10.0, max_age_s=0.5, max_wait_s=0.1, control_source="t")
    with pytest.raises(ValueError):
        E.FrameRecorder(C.Observer(obs=object(), cameras=cams, mode="sim"), tmp_path, transform=None, fps=0.0, max_age_s=0.5, max_wait_s=0.1, control_source="t")


def test_unsettled_pre_motion_state_refuses_the_demo_without_motion(tmp_path, monkeypatch):
    # a persistently jittering arm never settles; the demo must be refused before the joystick is enabled
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw())
    orig = E.wait_settled

    def never_settled(*a, **k):
        r = orig(*a, **k)
        r.settled = False
        r.reason = "forced_unsettled_for_test"
        return r

    monkeypatch.setattr(E, "wait_settled", never_settled)
    assert run.go(["r", "quit"]) == 0
    assert not (run.run_dir / "segments").exists() or not list((run.run_dir / "segments").iterdir())
    assert any(e["event"] == "demo_refused" and e["reason"] == "pre_motion_state_not_settled_or_not_fresh" for e in run.journal())
    assert "command_cartesian_velocity" not in [m for m, _ in run.clients[0].robot.calls]  # joystick never enabled
    assert run.observers[0].obs.closed  # the recorder's connections were released on refusal


# ---------------------------------------------------------------------------
# Measured cadence at native 1280x720 (informational numbers + self-consistency)
# ---------------------------------------------------------------------------


def test_native_1280x720_sim_recorder_reports_measured_throughput(tmp_path, monkeypatch, capsys):
    run = RunHarness(tmp_path, monkeypatch, expert_cell_raw(native=(1280, 720)), fps=10.0)
    assert run.go(["r", "y", "", "quit"]) == 0
    rec = run.segment()["recorder"]
    rows = run.frames()
    first = json.loads((run.segments()[0] / "frames.jsonl").read_text().splitlines()[0])
    assert first["images"]["wrist_native"]["width"] == 1280 and first["images"]["wrist_native"]["height"] == 720
    assert rec["frames_written"] == len(rows) and rec["native_lossless_every_frame"] is True
    with capsys.disabled():
        print(f"\n[measured sim recorder @1280x720 random-noise frames, requested 10 Hz] frames={rec['frames_written']} achieved={rec['achieved_fps_producer_time']:.2f} Hz dt_median={rec['dt_median_s']*1e3:.1f} ms dt_max={rec['dt_max_s']*1e3:.1f} ms drops={rec['dropped_writer_queue_full']} stale={rec['stale_skipped']} over_period={rec['loop_iterations_over_period']}")


def test_expert_problems_lists_exactly_the_physical_identity_transform_requirements():
    raw = expert_cell_raw()
    cell = C.CellConfig(raw=raw)
    assert E.expert_problems(cell, "ram", live=False) == []
    assert E.expert_problems(cell, "cpu", live=False)  # cpu has no target_instance_id bound in this cell
    bad = json.loads(json.dumps(raw))
    bad["cameras"]["wrist"]["port"] = "UNBOUND"
    bad["robot"]["obs_port"] = None
    p = E.expert_problems(C.CellConfig(raw=bad), "ram", live=False)
    assert any("cameras.wrist.port" in x for x in p) and any("robot.obs_port" in x for x in p)
    # live additionally needs the canonical joystick paths; sim does not
    nojoy = json.loads(json.dumps(raw))
    nojoy["joystick"]["correction_button_map"] = "UNBOUND"
    assert E.expert_problems(C.CellConfig(raw=nojoy), "ram", live=False) == []
    assert any("joystick.correction_button_map" in x for x in E.expert_problems(C.CellConfig(raw=nojoy), "ram", live=True))
