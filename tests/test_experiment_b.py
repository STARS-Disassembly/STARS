"""Experiment B automatic adapter: inert fakes at the donor seam (no sockets, no hardware).

Pure-logic tests run under any interpreter. Donor-seam tests import the ORIGINAL pipeline
(SEA-VLA scripts/run_collection.py) and therefore need zmq.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import experiment_b as B
from frontier_disassembly import experiment_b_approach as A
from frontier_disassembly.cell import ScriptedOperator
from frontier_disassembly.experiment_a import DEFAULT_DONOR_ROOT

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "configs" / "experiment_b.example.json"
DONOR_ROOT = DEFAULT_DONOR_ROOT  # SEA_VLA_ROOT
DONOR_FILES = [DONOR_ROOT / "scripts" / "run_collection.py", DONOR_ROOT / "src" / "data" / "episode_buffer.py", DONOR_ROOT / "src" / "data" / "dataset_writer.py", DONOR_ROOT / "configs" / "home_position.json"]
needs_donor = pytest.mark.skipif(not DONOR_ROOT.exists(), reason="original pipeline not present")
PHASE, SOURCE = "b_auto_interval_sampling", "scripted_b_interval"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "absent"


def rotated_joints(deg=90.0):
    q = list(json.loads(EXAMPLE.read_text())["sim"]["joints_rad"])
    q[5] += math.radians(deg)  # wrist 3: rotates G about the vertical base Z, tool position unchanged
    return q


def bound_cfg(tmp_path: Path, *, y=(-20.0, 20.0), z=(-3.0, 8.0), name="cfg.json", component="cpu_fan", mutate=None) -> Path:
    """SYNTHETIC test values layered on the shipped v2 example (every component bound; workspace_bounds replaced here)."""
    cfg = json.loads(EXAMPLE.read_text())
    cfg["donor_root"] = str(DONOR_ROOT)
    cfg["workspace_bounds"] = {"low": [-1.0, -1.0, -0.5], "high": [1.0, 1.0, 1.0]}
    if component == "cpu_fan":
        cfg["components"]["cpu_fan"]["intervals_mm"].update(y=list(y), z=list(z))
    elif component == "ram":
        cfg["components"]["ram"]["strip"] = {"long_axis_tool": "x", "half_length_mm": 30.0, "half_width_mm": 4.0, "z_mm": [0.0, 5.0]}
    cfg["sim"]["joints_rad"] = rotated_joints()
    cfg["components"]["cpu_fan"]["preinsert_height_mm"] = 8; cfg["components"]["ram"]["preinsert_height_mm"] = 15  # the shipped config has none; these tests exercise the split descent
    cfg["motion"]["settle"] = {"dq_threshold_rad": 0.002, "window_samples": 3, "min_duration_s": 0.05, "timeout_s": 3.0, "poll_s": 0.01}
    cfg["motion"]["gripper_settle_s"] = 0.01
    cfg["motion"]["blend_radius_m"] = 0.0  # one moveL per leg; the blended path has its own tests
    cfg["recording"] = {"hold_frames": 2, "hold_timeout_s": 3.0, "hold_goal_s": 0.2}
    if mutate:
        mutate(cfg)
    p = tmp_path / name
    p.write_text(json.dumps(cfg))
    return p


# ---------------------------------------------------------------------------
# pure logic
# ---------------------------------------------------------------------------


def test_example_binds_every_component_and_refuses_only_workspace_bounds():
    cfg = B.load_config(EXAMPLE)
    assert cfg["schema_version"] == "experiment_b.v2"
    for comp in B.COMPONENTS:
        geom, problems = B.component_geometry(cfg, comp)
        assert problems == [] and geom is not None and geom["axis_frame"] == "tool", comp
    assert cfg["components"]["cpu_fan"]["intervals_mm"]["x"] == [-5.0, 5.0]
    for comp in B.COMPONENTS:
        probs, g = B.run_problems(cfg, comp)
        assert probs and all(p.startswith("workspace_bounds") for p in probs), (comp, probs)  # the only refusal left
    assert cfg["donor_root"] == "SEA-VLA"  # the original pipeline: a path to set
    assert cfg["motion"]["linear_speed"] == 0.05 and cfg["motion"]["linear_accel"] == 0.1  # the donor moveL values
    assert not any(k in json.dumps(cfg).replace("no lift", "") for k in ("low_zone", "escape", "transfer_clearance", "train_session"))  # v2 legitimately has start_rotation_deg
    assert cfg["components"]["ram"]["strip"] == {"long_axis_tool": "y", "half_length_mm": 30.0, "half_width_mm": 5.0, "z_mm": [0.0, 0.0]} and "intervals_mm" not in cfg["components"]["ram"]


def test_geometry_validation_rejects_malformed_and_reference_outside_region():
    cfg = B.load_config(EXAMPLE)
    cfg["components"]["cpu_fan"]["intervals_mm"] = {"x": [-5.0, 5.0], "y": [2.0, 9.0], "z": [3.0, 1.0]}
    geom, problems = B.component_geometry(cfg, "cpu_fan")
    assert geom is None and any("does not contain the taught reference" in p for p in problems) and any("min > max" in p for p in problems)
    cfg["components"]["cpu_fan"]["intervals_mm"]["y"] = "bad"
    assert any("must be [min_mm, max_mm]" in p for p in B.component_geometry(cfg, "cpu_fan")[1])
    cfg["components"]["ram"]["strip"] = {"long_axis_tool": "z", "half_length_mm": -1, "half_width_mm": 4, "z_mm": [1.0, 2.0]}
    probs = B.component_geometry(cfg, "ram")[1]
    assert any("'x' or 'y'" in p for p in probs) and any("half_length_mm must be a positive" in p for p in probs) and any("containing the taught reference" in p for p in probs)


def test_sampling_stays_inside_the_bound_region_and_is_deterministic():
    box = {"kind": "box", "intervals_mm": {"x": (-5.0, 5.0), "y": (-20.0, 20.0), "z": (0.0, 8.0)}}
    a = B.sample_offsets_mm(box, 500, 7)
    assert a == B.sample_offsets_mm(box, 500, 7) and a != B.sample_offsets_mm(box, 500, 8)
    for o in a:
        assert all(box["intervals_mm"][ax][0] <= o[ax] <= box["intervals_mm"][ax][1] for ax in B.AXES)
    assert min(o["x"] for o in a) < -4.0 and max(o["x"] for o in a) > 4.0  # the whole interval is used
    strip = {"kind": "strip", "long_axis": "y", "half_length_mm": 30.0, "half_width_mm": 4.0, "z_mm": (0.0, 5.0)}
    for o in B.sample_offsets_mm(strip, 300, 1):
        assert abs(o["y"]) <= 30.0 and abs(o["x"]) <= 4.0 and 0.0 <= o["z"] <= 5.0  # long axis y, short axis x
    assert max(abs(o["y"]) for o in B.sample_offsets_mm(strip, 300, 1)) > 20.0
    with pytest.raises(Exception):
        B.sample_offsets_mm(box, 0, 1)


@pytest.mark.parametrize("deg", [0.0, 90.0, -90.0, 33.0])
def test_rotated_reference_rotates_tool_frame_offsets(deg):
    from scipy.spatial.transform import Rotation

    R = Rotation.from_rotvec([0, 0, math.radians(deg)]) * Rotation.from_rotvec([math.pi, 0, 0])
    ref = [0.1, -0.5, 0.3, *R.as_rotvec()]
    off = {"x": 5.0, "y": 0.0, "z": 2.0}
    t = B.target_pose(ref, off, {"axis_frame": "tool"})
    assert np.allclose(np.array(t[:3]) - np.array(ref[:3]), [0.005 * math.cos(math.radians(deg)), 0.005 * math.sin(math.radians(deg)), 0.002], atol=1e-9)  # tool X follows G's yaw (90 deg: base +Y), up is +Z
    assert t[3:] == ref[3:]  # orientation untouched
    assert np.allclose(np.array(B.target_pose(ref, off)[:3]) - np.array(ref[:3]), [0.005, 0.0, 0.002], atol=1e-12)  # v1 (no geometry): base frame, never rotated


@needs_donor
def test_lift_constant_is_read_from_the_donor_source_not_copied():
    assert B.donor_constant(DONOR_ROOT) == 0.10
    with pytest.raises(Exception):
        B.donor_constant(DONOR_ROOT, "NOT_A_CONSTANT")


def test_transfer_legs_lift_then_lateral_with_rotation_then_vertical_descent():
    ori_cur, ori_tgt = [0.1, 0.2, 3.0], [0.0, 0.0, 3.1]
    cur, tgt = [0.30, -0.40, 0.350, *ori_cur], [0.31, -0.39, 0.345, *ori_tgt]  # target 5 mm lower than the start
    legs = B.transfer_legs(cur, tgt, 0.10)
    assert [n for n, _ in legs] == ["lift", "lateral", "descend"]
    lift, lateral, descend = (np.array(p) for _, p in legs)
    assert np.allclose(lift[:2], cur[:2]) and lift[2] == pytest.approx(0.450) and np.allclose(lift[3:], ori_cur)  # exactly +0.10 base Z, orientation unchanged
    assert np.allclose(lateral[:2], tgt[:2]) and lateral[2] == pytest.approx(0.450) and np.allclose(lateral[3:], ori_tgt)  # at height, G's orientation adopted HERE
    assert np.allclose(descend[:2], lateral[:2]) and np.allclose(descend[3:], lateral[3:]) and np.allclose(descend, tgt)  # purely vertical, x/y/orientation constant, exactly the target
    up = B.transfer_legs(cur, [0.31, -0.39, 0.370, *ori_tgt], 0.10)  # higher target: lateral height = max(current, target)+0.10
    assert up[0][1][2] == pytest.approx(0.450) and up[1][1][2] == pytest.approx(0.470) and up[1][1][2] >= min(cur[2], 0.370) + 0.10 and up[1][1][2] >= up[0][1][2]
    chain = B.plan_transfers(cur, [tgt, [0.32, -0.38, 0.355, *ori_tgt]], 0.10)
    assert len(chain) == 2 and np.allclose(chain[1][0][1][:3], [0.31, -0.39, 0.345 + 0.10])  # the second transfer starts at the first endpoint
    with pytest.raises(Exception):
        B.transfer_legs(cur, tgt, 0.0)


def _boom(*a, **k):
    raise AssertionError("must not be called")


def _teach_sim(tmp_path, cfg_path, comp="cpu_fan", config_id="config_001", name="G.json"):
    out = tmp_path / name
    assert B.main(["teach", "--config", str(cfg_path), "--config-id", config_id, "--board-id", "boardA", "--component", comp, "--out", str(out), "--sim"]) == 0
    return out


def test_bind_workspace_binds_the_envelope_from_the_cpu_reference(tmp_path, capsys):
    cfg = tmp_path / "experiment_b.json"; cfg.write_text(EXAMPLE.read_text())
    ref = _teach_sim(tmp_path, cfg, comp="cpu", name="G_cpu.json")
    assert B.main(["bind-workspace", "--config", str(cfg), "--reference", str(ref)]) == 0
    x, y, z = json.loads(ref.read_text())["tcp_pose"][:3]
    wb = json.loads(cfg.read_text())["workspace_bounds"]
    assert wb["low"] == pytest.approx([x - 0.5, y - 0.5, z - 0.005]) and wb["high"] == pytest.approx([x + 0.5, y + 0.5, z + 0.5])
    capsys.readouterr()
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu", "--reference", str(ref), "--mode", "approach", "--num-excursions", "2", "--output-root", str(tmp_path / "out"), "--dry-run"])
    assert rc == 0 and "workspace_bounds" not in capsys.readouterr().err

def test_unbound_component_is_refused_before_any_donor_import_client_or_motion(tmp_path, capsys):
    ref = _teach_sim(tmp_path, bound_cfg(tmp_path, name="full.json"))
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"]["intervals_mm"].update(y="UNBOUND"))
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "2", "--output-root", str(tmp_path / "out"), "--sim"], world_builder=_boom, donor_loader=_boom)
    err = capsys.readouterr().err
    assert rc == 2 and "REFUSED" in err and "intervals_mm.y UNBOUND" in err and "nothing was moved" in err
    assert not (tmp_path / "out").exists()
    for comp in B.COMPONENTS:  # the shipped example (workspace and most intervals unbound) is refused everywhere, live included
        rc = B.main(["run", "--config", str(EXAMPLE), "--config-id", "config_001", "--component", comp, "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out2"), "--live", "--confirm-hardware"], world_builder=_boom, donor_loader=_boom)
        assert rc == 2
    assert not (tmp_path / "out2").exists()
    ram_cfg = bound_cfg(tmp_path, component="ram", name="ram_unb.json", mutate=lambda c: c["components"]["ram"]["strip"].update(long_axis_tool="UNBOUND"))
    assert B.main(["run", "--config", str(ram_cfg), "--config-id", "config_001", "--component", "ram", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out3"), "--sim"], world_builder=_boom, donor_loader=_boom) == 2


def test_live_needs_confirmation_and_never_accepts_a_sim_taught_reference(tmp_path, capsys):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)

    def args(reference, *mode):
        return ["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(reference), "--num-positions", "1", "--output-root", str(tmp_path / "out"), *mode]

    assert B.main(args(ref, "--live"), world_builder=_boom, donor_loader=_boom) == 2
    assert B.main(args(ref, "--live", "--confirm-hardware"), world_builder=_boom, donor_loader=_boom) == 2
    assert "taught in 'sim' mode" in capsys.readouterr().err
    other = json.loads(ref.read_text())
    other["config_id"] = "config_002"
    (tmp_path / "G2.json").write_text(json.dumps(other))
    assert B.main(args(tmp_path / "G2.json", "--sim"), world_builder=_boom, donor_loader=_boom) == 2
    assert "needs its own taught reference" in capsys.readouterr().err


def test_output_root_is_never_a_raw_data_tree(tmp_path, capsys):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "data" / "raw_data"), "--sim"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and "never to a raw_data tree" in capsys.readouterr().err


@needs_donor
def test_dry_run_prints_the_plan_without_clients(tmp_path, capsys):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    capsys.readouterr()
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "4", "--output-root", str(tmp_path / "out"), "--dry-run"], world_builder=_boom, donor_loader=_boom)
    plan = json.loads(capsys.readouterr().out)
    assert rc == 0 and plan["mode"] == "dry_run" and len(plan["offsets_mm"]) == 4 and plan["bounds_mm"]["x"] == [-5.0, 5.0]
    assert plan["lift_z_m"] == 0.10 and plan["lift_source"].endswith("POST_TRIAL_LIFT_Z_M") and not (tmp_path / "out").exists()


@needs_donor
def test_workspace_must_admit_every_endpoint_and_its_lifted_waypoint(tmp_path, capsys):
    cfg = bound_cfg(tmp_path, mutate=lambda c: c.update(workspace_bounds={"low": [-1, -1, -0.5], "high": [1, 1, 0.4]}))  # reference z ~0.354: endpoints fit, +0.10 does not
    ref = _teach_sim(tmp_path, cfg)
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "2", "--output-root", str(tmp_path / "out"), "--sim"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and "lifted waypoints" in capsys.readouterr().err and not (tmp_path / "out").exists()


@needs_donor
def test_every_transfer_waypoint_is_admitted_before_the_first_motion(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    d = json.loads(ref.read_text())
    d["tcp_pose"][2] -= 0.02  # taught reference 2 cm BELOW where the arm is: the first lift starts from the higher pose
    low = tmp_path / "G_low.json"
    low.write_text(json.dumps(d))
    z = d["tcp_pose"][2]
    # endpoints + 0.10 (the cheap pre-check) fit under 'high', but the chained first LIFT (arm z + 0.10 = G z + 0.12) does not
    cfg2 = bound_cfg(tmp_path, name="ws.json", mutate=lambda c: c.update(workspace_bounds={"low": [-1, -1, -0.5], "high": [1, 1, z + 0.115]}))
    rc, h = run_b(tmp_path, cfg2, low, n=3)
    m = manifest(tmp_path)
    assert rc == 2 and m["summary"]["stop_reason"] == "refused_before_motion" and "transfer waypoints outside workspace_bounds" in m["summary"]["fault"]
    assert [c[0] for c in h.worlds[0].robot.calls].count("move_linear") == 0 and h.worlds[0].cam_wrist.closed


def test_ram_is_never_a_plain_box_and_the_donor_must_be_the_original_pipeline(tmp_path, capsys):
    ref = _teach_sim(tmp_path, bound_cfg(tmp_path, name="full.json"))
    cfg = bound_cfg(tmp_path, component="ram", name="ram_box.json", mutate=lambda c: (c["components"]["ram"].__setitem__("intervals_mm", {"x": [-6, 6], "y": [-6, 6], "z": [-1, 1]}), c["components"]["ram"].__setitem__("strip", {k: "UNBOUND" for k in ("long_axis_tool", "half_length_mm", "half_width_mm", "z_mm")})))
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "ram", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out"), "--sim"], world_builder=_boom, donor_loader=_boom)
    err = capsys.readouterr().err
    assert rc == 2 and "components.ram.strip.long_axis_tool UNBOUND" in err and "z_mm UNBOUND" in err
    # a collection-runtime donor_root is refused by the real loader before anything is imported or built (exit 2)
    other = tmp_path / "collection-runtime"  # a pipeline of the same name without the FrameRecorder
    (other / "scripts").mkdir(parents=True)
    (other / "scripts" / "run_collection.py").write_text("")
    vla = bound_cfg(tmp_path, name="vla.json", mutate=lambda c: c.update(donor_root=str(other)))
    mods = set(sys.modules)
    rc = B.main(["run", "--config", str(vla), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out"), "--sim"], operator=ScriptedOperator(), world_builder=_boom)
    assert rc == 2 and not (tmp_path / "out").exists()
    capsys.readouterr()
    with pytest.raises(B.UnboundConfigError, match="not the original collection pipeline"):
        B.load_donor(other)  # identity pin: no FrameRecorder -> never imported
    assert not (set(sys.modules) - mods) & {"src", "sea_vla_run_collection"}
    for bad in (DONOR_ROOT / "data" / "b_test", DONOR_ROOT / "data" / "raw_data"):
        cfg2 = bound_cfg(tmp_path, name="ok.json")
        rc = B.main(["run", "--config", str(cfg2), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "1", "--output-root", str(bad), "--sim"], world_builder=_boom, donor_loader=_boom)
        assert rc == 2 and "never to a raw_data tree or under" in capsys.readouterr().err and not bad.exists()


@needs_donor
def test_live_without_a_tty_is_refused_before_any_client(tmp_path, capsys):
    from frontier_disassembly.cell import TerminalOperator

    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    doc = json.loads(ref.read_text())
    doc["mode"] = "live"  # a live-taught reference, so only the TTY rule can refuse
    live_ref = tmp_path / "G_live.json"
    live_ref.write_text(json.dumps(doc))
    with open("/dev/null") as devnull:
        op = TerminalOperator(fd=devnull.fileno())
        assert not op.is_tty()
        rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(live_ref), "--num-positions", "1", "--output-root", str(tmp_path / "out"), "--live", "--confirm-hardware"], operator=op, world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and "interactive TTY" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_teach_refuses_overwrite_and_records_mode(tmp_path):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    doc = json.loads(ref.read_text())
    assert doc["schema_version"] == B.REFERENCE_SCHEMAS[1] and doc["mode"] == "sim" and doc["config_id"] == "config_001" and len(doc["tcp_pose"]) == 6
    assert B.main(["teach", "--config", str(cfg), "--config-id", "config_001", "--board-id", "boardA", "--component", "cpu_fan", "--out", str(ref), "--sim"]) == 2
    assert B.main(["teach", "--config", str(cfg), "--config-id", "bad id!", "--board-id", "boardA", "--component", "cpu_fan", "--out", str(tmp_path / "x.json"), "--sim"]) == 2


# ---------------------------------------------------------------------------
# donor seam (needs zmq: the real original pipeline module is imported and run against inert fakes)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def donor():
    pytest.importorskip("zmq")
    if not DONOR_ROOT.exists():
        pytest.skip("original pipeline not present")
    return B.load_donor(DONOR_ROOT)


@needs_donor
def test_importing_the_original_pipeline_has_no_hardware_side_effects():
    pytest.importorskip("zmq")
    code = (
        "import sys, threading; sys.path.insert(0, %r)\n"
        "t0 = threading.active_count(); mods0 = set(sys.modules)\n"
        "from frontier_disassembly import experiment_b as B\n"
        "d = B.load_donor(%r)\n"
        "new = set(sys.modules) - mods0\n"
        "assert threading.active_count() == t0, 'import started a thread'\n"
        "assert not [m for m in new if m.split('.')[0] in ('rtde_control', 'rtde_receive', 'rtde_io', 'serial', 'pyrealsense2', 'depthai')], 'hardware library imported'\n"
        "pg = sys.modules.get('pygame'); assert pg is None or not pg.get_init(), 'pygame initialised'\n"
        "assert sys.modules['src'].__file__.startswith(%r), sys.modules['src'].__file__\n"
        "assert not any('collection-runtime' in p for p in sys.path), 'collection-runtime on sys.path'\n"
        "assert not any(getattr(m, '__file__', None) and 'collection-runtime' in str(m.__file__) for m in sys.modules.values()), 'collection-runtime module imported'\n"
        "print('INERT_OK', d.identity['entry_sha256'][:8])\n"
    ) % (str(REPO / "src"), str(DONOR_ROOT), str(DONOR_ROOT))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode == 0 and "INERT_OK" in r.stdout, r.stderr[-1500:]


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


def on_first_move(world, action):
    """Run `action` the first time the motion client is told to move (i.e. mid-leg, after the preflight)."""
    orig = world.robot.move_linear
    fired = []

    def wrapper(*a, **k):
        if not fired:
            fired.append(1)
            action()
        return orig(*a, **k)

    world.robot.move_linear = wrapper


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


def run_b(tmp_path, cfg, ref, n=3, *, operator=None, harness=None, extra=(), seed=5, run_id="r1", comp="cpu_fan"):
    harness = harness or Harness()
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", comp, "--reference", str(ref), "--num-positions", str(n), "--output-root", str(tmp_path / "out"), "--run-id", run_id, "--seed", str(seed), "--sim", *extra], operator=operator or ScriptedOperator(), world_builder=harness)
    return rc, harness


def load_frames(ep: Path):
    return [pickle.loads(p.read_bytes()) for p in sorted(ep.glob("frame_*.pkl"))]


def manifest(tmp_path, run_id="r1"):
    return json.loads((tmp_path / "out" / "config_001" / "_auto_runs" / run_id / "run_manifest.json").read_text())


@needs_donor
def test_auto_run_samples_inside_region_tool_frame_with_yawed_g_and_labels_never_teleop(tmp_path, donor):
    before = {str(p): sha(p) for p in DONOR_FILES}
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    G = json.loads(ref.read_text())["tcp_pose"]
    rc, h = run_b(tmp_path, cfg, ref, n=3)
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["stop_reason"] == "plan_exhausted" and m["summary"]["completed"] == 3
    assert m["control_source"] == SOURCE and m["phase_label"] == PHASE and m["static_sampling_motion_is_not_bc"] is True
    assert m["mode"] == "static" and m["world_mode"] == "sim"
    assert m["preflight"]["frames"] >= 1 and m["preflight"]["drop_count"] == 0 and m["preflight"]["wrist_native_shape"] == [720, 1280, 3]
    assert abs(m["start_vs_reference_rotation_deg"]) < 1e-3
    iv = m["plan"]["bounds_mm"]
    dirs = []
    calls = [c for c in h.worlds[0].robot.calls if c[0] == "move_linear"]
    assert len(calls) == 9  # three moveL legs per sample, each through execute_linear_legs
    assert all(c[1]["speed"] == 0.05 and c[1]["accel"] == 0.1 for c in calls)  # the donor moveL speed/accel
    lift_m = m["plan"]["lift_z_m"]
    assert lift_m == 0.10
    for n_, (off, visit) in enumerate(zip(m["plan"]["offsets_mm"], m["visits"])):
        assert all(iv[a][0] <= off[a] <= iv[a][1] for a in B.AXES) and visit["visit_outcome"] == "settled_at_sample" and visit["dropped_frames"] == 0
        # ENDPOINT is inside the region; the transfer is rise (donor lift) -> lateral at that height -> vertical descent
        assert np.allclose(visit["target_pose"], A.offset_pose(G, off), atol=1e-12)  # the in-region tool-frame offset, G's orientation
        (n1, lift), (n2, lateral), (n3, descend) = visit["legs"]
        start, tgt = np.array(visit["start_pose"]), np.array(visit["target_pose"])
        assert (n1, n2, n3) == ("lift", "lateral", "descend")
        assert np.allclose(lift[:2], start[:2], atol=1e-9) and lift[2] == pytest.approx(start[2] + lift_m) and np.allclose(lift[3:], start[3:])  # exactly +0.10 base Z, current orientation kept
        assert np.allclose(lateral[:2], tgt[:2], atol=1e-9) and lateral[2] == pytest.approx(max(start[2], tgt[2]) + lift_m) and lateral[2] >= min(start[2], tgt[2]) + lift_m and lateral[2] >= lift[2]  # never below the lifted height
        assert np.allclose(lateral[3:], G[3:])  # G's orientation is adopted on the lateral leg
        assert np.allclose(descend[:2], lateral[:2]) and np.allclose(descend[3:], lateral[3:]) and np.allclose(descend, tgt)  # purely vertical onto the in-interval target
        assert [np.allclose(c[1]["pose"], leg) for c, leg in zip(calls[3 * n_: 3 * n_ + 3], (lift, lateral, descend))] == [True] * 3  # exactly what was commanded
        ep = Path(visit["episode_dir"])
        dirs.append(ep)
        frames = load_frames(ep)
        assert len(frames) >= 2
        meta = json.loads((ep / "episode_meta.json").read_text())
        assert meta["control_source"] == SOURCE and meta["phase_label"] == PHASE and meta["component"] == "cpu_fan" and meta["config_id"] == "config_001"
        assert meta["fps"] == B.measured_fps(frames) and "measured" in meta["fps_note"]
        assert meta["views_per_frame"] == {"base": "base_rgb", "wrist": "wrist_rgb", "wrist_roi": "wrist_roi_rgb"}
        assert meta["third_view"]["original_view_order"] == ["base", "wrist"] and meta["third_view"]["order_index"] == 2
        assert [s["phase"] for s in meta["phase_segments"]] == [PHASE]
        assert meta["offsets_frame"] == "tool_yaw_at_G" and meta["target_offset_mm"] == off and meta["bounds_mm"] == iv and visit["offset_mm"] == off
        for f in frames:  # never teleop/skill/correction, never empty; identity on every stored frame
            assert f["phase"] == PHASE and f["phase"] not in ("teleop", "skill", "correction", "zone_transfer", "skill_resume", "", None) and f["control_source"] == SOURCE
            ident = f["sample_identity"]
            assert ident["config_id"] == "config_001" and ident["component"] == "cpu_fan" and ident["sample_id"] == visit["sample_id"] and ident["target_offset_mm"] == off and ident["reference_hash"] == m["reference_hash"]
        # settled where the TOOL-frame offset says: G is yawed 90 deg about base Z and the region rotates with it
        assert np.allclose(frames[-1]["tcp_pose"][:3], A.offset_pose(G, off)[:3], atol=1e-4)
    assert len({str(d) for d in dirs}) == 3 and len({d.parent.parent for d in dirs}) == 3  # distinct episode dirs, one sub-root per sample
    assert {str(p): sha(p) for p in DONOR_FILES} == before  # donor sources, donor HOME configs: byte-identical
    assert m["donor"]["entry_sha256"] == sha(DONOR_FILES[0]) and m["donor"]["pipeline"]["view_order"] == ["base", "wrist"]


@needs_donor
def test_original_two_views_are_what_the_donor_stores_and_the_third_is_the_same_native_frame(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc, h = run_b(tmp_path, cfg, ref, n=1)
    assert rc == 0
    w = h.worlds[0]
    frames = load_frames(Path(manifest(tmp_path)["visits"][0]["episode_dir"]))
    resize = donor.module._resize_rgb
    for f in frames:
        for cam, key in ((w.cam_wrist, "wrist"), (w.cam_base, "base")):
            ts = f[f"{key}_timestamp"]
            idx = int(round(ts * cam.fps))
            native = cam._base.copy()
            native[0, :8, 0] = idx % 256  # exactly what SimCamera.read() returned for this timestamp
            assert f[f"{key}_rgb"].tobytes() == resize(native).tobytes()  # donor LANCZOS 256x256, byte-identical
            if key == "wrist":
                # stored at the policy size, by the one resize the export used on the 355x625 crop
                assert f["wrist_roi_rgb"].shape == (256, 256, 3) and f["wrist_roi_stored_shape"] == [256, 256]
                from PIL import Image as _Image
                assert np.array_equal(f["wrist_roi_rgb"], np.array(_Image.fromarray(native[95:450, 555:1180]).resize((256, 256), _Image.LANCZOS)))
                assert f["wrist_roi_timestamp"] == ts and f["wrist_roi_bbox_xyxy"] == [555, 95, 1180, 450]
                assert f["wrist_roi_source"] == "same_native_wrist_frame" and f["wrist_roi_native_shape"] == [720, 1280, 3]

    class FixedObs:
        def get_observations_at(self, t):
            return {"joint_positions": np.arange(7) / 10.0, "ee_pos_quat": np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]), "gripper_position": np.array([0.5]), "obs_timestamp": 5.0}

    native_w = np.random.default_rng(3).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    native_b = np.random.default_rng(4).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    plain = donor.module.FrameRecorder(buffer=None, robot=FixedObs(), cam_wrist=None, cam_base=None)
    ours = B.make_roi_recorder_class(donor)(buffer=None, robot=FixedObs(), cam_wrist=None, cam_base=None)
    a, b = plain._build_frame(1.0, native_w, 1.1, native_b), ours._build_frame(1.0, native_w, 1.1, native_b)
    for k, v in a.items():  # the subclass leaves every original field (both resized views and the state) byte-identical
        assert (np.asarray(v).tobytes() == np.asarray(b[k]).tobytes()) if isinstance(v, np.ndarray) else v == b[k], k
    assert set(b) - set(a) >= {"wrist_roi_rgb", "wrist_roi_timestamp", "wrist_roi_bbox_xyxy", "sample_identity"} and list(b)[: len(a)] == list(a)  # originals first, third view appended
    for bad in ((480, 640, 3), (1080, 1920, 3)):  # a larger frame CONTAINS the rectangle but is still refused: exactly 720x1280 only
        with pytest.raises(ValueError, match="required exactly"):
            ours._build_frame(1.0, np.zeros(bad, dtype=np.uint8), 1.1, native_b)
    with pytest.raises(ValueError, match="native base frame"):  # the base camera must be 1280x720 too, so the preflight refuses it before motion
        ours._build_frame(1.0, native_w, 1.1, np.zeros((480, 640, 3), dtype=np.uint8))
    assert ours.drop_count == 3


@needs_donor
def test_no_extra_camera_reads_all_reads_are_the_donor_recorder_thread(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc, h = run_b(tmp_path, cfg, ref, n=2)
    assert rc == 0
    w = h.worlds[0]
    main_ident = threading.get_ident()
    for cam in (w.cam_wrist, w.cam_base):
        assert cam.reads == len(cam.threads) > 0 and main_ident not in cam.threads and len(set(cam.threads)) == 1
    assert set(w.cam_wrist.threads) == set(w.cam_base.threads)  # the preflight uses the recorder itself: no extra read


@needs_donor
@pytest.mark.parametrize("shape", [(480, 640, 3), (1080, 1920, 3)])
def test_wrong_native_shape_is_refused_by_the_recorder_preflight_with_zero_motion(tmp_path, donor, shape):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc, h = run_b(tmp_path, cfg, ref, n=2, harness=Harness(shape=shape))
    assert rc != 0
    assert [c[0] for c in h.worlds[0].robot.calls].count("move_linear") == 0
    assert not list((tmp_path / "out" / "config_001").glob("*_s0*"))  # no sample was stored
    m = manifest(tmp_path)
    assert m["summary"]["stop_reason"] == "refused_before_motion" and m["preflight"]["drop_count"] > 0 and h.worlds[0].cam_wrist.closed


@needs_donor
def test_roi_failure_mid_run_aborts_with_exit_3_and_counts_dropped_frames(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)

    def degrade_on_move(w):
        on_first_move(w, w.cam_wrist.degrade.set)  # the preflight passed; the stream degrades during the first leg

    rc, h = run_b(tmp_path, cfg, ref, n=3, harness=Harness(mutate_world=degrade_on_move))
    m = manifest(tmp_path)
    assert rc == 3 and "dropped frame" in m["summary"]["fault"] and m["summary"]["completed"] == 0
    assert m["visits"][0]["dropped_frames"] > 0 and m["summary"]["dropped_frames_total"] > 0
    for v in m["visits"]:
        for f in (load_frames(Path(v["episode_dir"])) if "episode_dir" in v else []):
            assert f["wrist_roi_rgb"].shape == (256, 256, 3)  # whatever was stored is a real ROI at the stored size; nothing padded


@needs_donor
def test_obs_failure_once_mid_leg_is_a_counted_drop_and_stops_the_run(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)

    def flaky_obs(w):
        orig = w.obs_recorder.get_observations_at
        state = {"armed": False, "fired": False}

        def get_at(t):
            if state["armed"] and not state["fired"]:
                state["fired"] = True
                raise RuntimeError("obs socket hiccup")
            return orig(t)

        w.obs_recorder.get_observations_at = get_at
        on_first_move(w, lambda: state.update(armed=True))

    rc, h = run_b(tmp_path, cfg, ref, n=3, harness=Harness(mutate_world=flaky_obs))
    m = manifest(tmp_path)
    assert rc == 3 and m["visits"][0]["dropped_frames"] == 1 and "obs socket hiccup" in m["summary"]["fault"] and m["summary"]["completed"] == 0


@needs_donor
def test_start_xy_outside_the_operator_footprint_is_refused_with_zero_motion(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    # 5 cm away along tool X and tool Y, and just past the +-5 mm tool-X boundary (G is yawed ~90 deg: base Y, inside +-20 mm)
    for i, (x, y) in enumerate(((50.0, 0.0), (0.0, -50.0), (5.1, 0.0))):
        d = json.loads(ref.read_text())
        d["tcp_pose"] = A.offset_pose(d["tcp_pose"], {"x": x, "y": y, "z": 0.0})  # the arm stays at the old G: tool-frame offset (-x, -y)
        far = tmp_path / f"G_far_{i}.json"
        far.write_text(json.dumps(d))
        rc, h = run_b(tmp_path, cfg, far, n=1, run_id=f"far_{i}")
        m = manifest(tmp_path, f"far_{i}")
        assert rc == 2 and [c[0] for c in h.worlds[0].robot.calls].count("move_linear") == 0 and h.worlds[0].cam_wrist.closed
        assert m["summary"]["stop_reason"] == "refused_before_motion" and "outside the configured region's XY footprint" in m["summary"]["fault"] and "Move the arm into the region" in capsys.readouterr().err


@needs_donor
@pytest.mark.parametrize("dz", [-0.02, 0.02])
def test_start_inside_the_xy_footprint_but_low_or_high_in_z_runs_with_the_lift_handling_height(tmp_path, donor, dz):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    d = json.loads(ref.read_text())
    d["tcp_pose"][2] -= dz  # taught reference dz above/below the arm: same XY, different z
    other = tmp_path / "G_z.json"
    other.write_text(json.dumps(d))
    rc, h = run_b(tmp_path, cfg, other, n=1)
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["completed"] == 1
    (n1, lift), (n2, lateral), (n3, descend) = m["visits"][0]["legs"]
    start, tgt = np.array(m["visits"][0]["start_pose"]), np.array(m["visits"][0]["target_pose"])
    assert np.allclose(lift[:2], start[:2]) and lift[2] == pytest.approx(start[2] + 0.10) and lateral[2] == pytest.approx(max(start[2], tgt[2]) + 0.10) and np.allclose(descend, tgt)


def test_help_text_labels_only_the_lift_and_speeds_as_donor_proven(capsys):
    with pytest.raises(SystemExit):
        B.main(["--help"])
    out = capsys.readouterr().out
    assert "ONLY the 0.10 m lift" in out and "NOT donor behaviour" in out and "0.1 m/s^2" in out and "0.2 m/s^2" not in out and "XY footprint" in out


@needs_donor
def test_rotation_difference_to_g_is_shown_journaled_and_recorded(tmp_path, donor, capsys):
    from scipy.spatial.transform import Rotation

    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    d = json.loads(ref.read_text())
    R = Rotation.from_rotvec([0, 0, math.radians(20)]) * Rotation.from_rotvec(d["tcp_pose"][3:])
    d["tcp_pose"][3:] = [float(v) for v in R.as_rotvec()]
    rot = tmp_path / "G_rot.json"
    rot.write_text(json.dumps(d))
    op = ScriptedOperator()
    rc, h = run_b(tmp_path, cfg, rot, n=1, operator=op)
    m = manifest(tmp_path)
    assert rc == 0 and m["start_vs_reference_rotation_deg"] == pytest.approx(20.0, abs=0.1)
    assert any("20.0" in t and "adopts G's orientation" in t for t in op.shown) and "differs from the taught orientation by 20." in capsys.readouterr().out
    journal = [json.loads(l) for l in (tmp_path / "out" / "config_001" / "_auto_runs" / "r1" / "journal.jsonl").read_text().splitlines()]
    assert any(e["event"] == "start_rotation_difference" and abs(e["deg"] - 20.0) < 0.1 for e in journal)
    meta = json.loads((Path(m["visits"][0]["episode_dir"]) / "episode_meta.json").read_text())
    assert meta["start_vs_reference_rotation_deg"] == pytest.approx(20.0, abs=0.1)


@needs_donor
def test_operator_s_stops_after_the_leg_and_keeps_the_visit_evidence(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc, h = run_b(tmp_path, cfg, ref, n=4, operator=ScriptedOperator(keys_by_poll={5: "s"}))  # polls: visit = top + after each of its 3 legs
    m = manifest(tmp_path)
    assert rc == 0 and m["summary"]["stop_reason"] == "operator_stop" and m["summary"]["completed"] == 1
    assert [v["visit_outcome"] for v in m["visits"]] == ["settled_at_sample", "operator_stop"]
    calls = [c[0] for c in h.worlds[0].robot.calls]
    assert calls.count("move_linear") == 4 and "move_joints" not in calls  # 3 legs + the lift of the interrupted visit; never homes
    assert Path(m["visits"][1]["episode_dir"]).exists()  # the interrupted visit is saved and labelled, never counted


@needs_donor
def test_hard_abort_q_runs_the_full_stop_stack_without_home(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)
    rc, h = run_b(tmp_path, cfg, ref, n=3, operator=ScriptedOperator(keys_by_poll={4: "q"}))
    m = manifest(tmp_path)
    assert rc == 3 and m["summary"]["stop_reason"] == "hard_abort_operator" and m["summary"]["completed"] == 1
    calls = [c[0] for c in h.worlds[0].robot.calls]
    assert {"speed_stop", "stop_linear", "servo_stop"} <= set(calls) and "move_joints" not in calls and calls.count("move_linear") == 3


@needs_donor
def test_robot_fault_exits_3_with_the_fault_in_the_manifest_and_no_retry(tmp_path, donor):
    cfg = bound_cfg(tmp_path)
    ref = _teach_sim(tmp_path, cfg)

    def inject(w):
        w.robot.fail_methods = {"move_linear": RuntimeError("ZMQ timeout")}

    rc, h = run_b(tmp_path, cfg, ref, n=2, harness=Harness(mutate_world=inject))
    m = manifest(tmp_path)
    assert rc == 3 and m["summary"]["stop_reason"] == "fault" and "ZMQ timeout" in m["summary"]["fault"]
    assert [c[0] for c in h.worlds[0].robot.calls].count("move_linear") == 1


@needs_donor
def test_ram_strip_is_sampled_inside_its_strip_and_recorded(tmp_path, donor):
    cfg = bound_cfg(tmp_path, component="ram", name="ram.json")
    ref = _teach_sim(tmp_path, cfg, comp="ram")
    rc, h = run_b(tmp_path, cfg, ref, n=2, comp="ram")
    assert rc == 0
    m = manifest(tmp_path)
    assert m["plan"]["region_shape_intent"] == "strip_along_slot" and m["plan"]["geometry"]["kind"] == "strip" and m["plan"]["bounds_mm"]["x"] == [-30.0, 30.0] and m["plan"]["bounds_mm"]["y"] == [-4.0, 4.0]
    meta = json.loads((Path(m["visits"][0]["episode_dir"]) / "episode_meta.json").read_text())
    assert meta["region_shape_intent"] == "strip_along_slot" and meta["component"] == "ram"


@needs_donor
def test_static_shell_is_refused_until_bound_and_labels_outside(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update(shell_mm="UNBOUND", shell_min_height_mm="UNBOUND")); ref = _teach_sim(tmp_path, cfg)
    rc, _ = run_b(tmp_path, cfg, ref, n=1, extra=("--shell",)); assert rc == 2 and "shell_min_height_mm" in capsys.readouterr().err
    cfg2 = bound_cfg(tmp_path, name="cfg2.json", mutate=lambda c: c["components"]["cpu_fan"].update(shell_mm=10.0, shell_min_height_mm=8.0))
    rc, h = run_b(tmp_path, cfg2, ref, n=2, extra=("--shell",), run_id="shell")
    m = manifest(tmp_path, "shell"); assert rc == 0 and all(v["inside_success_region"] is False for v in m["visits"]) and m["board_id"] == "boardA"
    ep = Path(m["visits"][0]["episode_dir"]); meta = json.loads((ep / "episode_meta.json").read_text())
    assert meta["inside_success_region"] is False and (ep / "records.jsonl").exists() and len(list((ep / "native").glob("*_wrist.png"))) == meta["keyframes"]["written"] >= 1


@needs_donor
def test_static_run_sets_the_gripper_and_writes_board_id_and_hold_keyframe_records_v1_reference_keeps_working(tmp_path, donor):
    cfg = bound_cfg(tmp_path); ref = _teach_sim(tmp_path, cfg)
    r = json.loads(ref.read_text()); r["gripper_raw_commanded"] = 50; ref.write_text(json.dumps(r))  # the reference value is a record only: the config's 150 is commanded
    rc, h = run_b(tmp_path, cfg, ref, n=2)
    m = manifest(tmp_path)
    assert rc == 0 and m["board_id"] == "boardA" and m["gripper"]["commanded"] == 150 and m["gripper"]["ok"] and m["plan"]["inside_success_region"] is True
    assert [c for c in h.worlds[0].robot.calls if c[0] == "set_gripper"] == [("set_gripper", {"pos": 150})]
    for v in m["visits"]:
        ep = Path(v["episode_dir"]); meta = json.loads((ep / "episode_meta.json").read_text())
        recs = [json.loads(l) for l in (ep / "records.jsonl").read_text().splitlines()]
        assert v["inside_success_region"] is True and meta["inside_success_region"] is True and meta["board_id"] == "boardA" and v["keyframes"] == meta["keyframes"]
        assert 1 <= len(recs) == v["keyframes"]["written"] <= 3 and v["keyframes"]["failed"] == 0 and len(list((ep / "native").glob("*_base.png"))) == len(recs)  # per_hold 3
        assert all(r["phase"] == PHASE and r["control_source"] == SOURCE and r["settled"] is True and r["moving"] is False and r["inside_success_region"] is True and r["board_id"] == "boardA" for r in recs)
        assert all(r["provenance"]["mode"] == "static" and r["provenance"]["excursion_index"] == v["index"] and r["parent_id"] == v["sample_id"] for r in recs)
        assert all(max(abs(e) for e in r["geometry"]["error_to_goal_mm_tool"].values()) < 0.5 for r in recs)  # settled at the visit's own target
        for r in recs:  # the capture image layout the judge reader verifies
            for key in ("wrist_native", "base_native"):
                assert r["images"][key]["sha256"] == sha(ep / r["images"][key]["path"]) and (r["images"][key]["width"], r["images"][key]["height"]) == (1280, 720)
        frames = load_frames(ep)
        assert {f["sample_identity"]["inside_success_region"] for f in frames} == {True} and frames[-1]["segment_role"] == "hold"
    v1 = json.loads(ref.read_text()); v1["schema_version"] = "experiment_b_reference.v1"; [v1.pop(k) for k in ("board_id", "gripper_raw", "gripper_raw_commanded")]
    (tmp_path / "G1.json").write_text(json.dumps(v1))
    rc, h = run_b(tmp_path, cfg, tmp_path / "G1.json", n=1, run_id="v1ref")
    m = manifest(tmp_path, "v1ref"); ep = Path(m["visits"][0]["episode_dir"])
    assert rc == 0 and m["board_id"] is None and "gripper" not in m and not [c for c in h.worlds[0].robot.calls if c[0] in ("set_gripper", "set_gripper_speed")]
    assert json.loads((ep / "episode_meta.json").read_text())["board_id"] is None and all(json.loads(l)["board_id"] is None for l in (ep / "records.jsonl").read_text().splitlines())


def test_static_mode_refuses_a_v1_config_before_any_client(tmp_path, capsys):
    cfg = bound_cfg(tmp_path); ref = _teach_sim(tmp_path, cfg)
    c1 = json.loads(cfg.read_text()); c1["schema_version"] = "experiment_b.v1"; c1.pop("approach"); c1.pop("keyframes"); (tmp_path / "c1.json").write_text(json.dumps(c1))
    rc = B.main(["run", "--config", str(tmp_path / "c1.json"), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out"), "--sim"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and "experiment_b.v2" in capsys.readouterr().err and not (tmp_path / "out").exists()


SHELL = {"shell_mm": 10.0, "shell_min_height_mm": 8.0}


@pytest.mark.parametrize("over,message", [
    ({"shell_mm": 0.0}, "components.cpu_fan.shell_mm=0.0 must be > 0"),
    ({"shell_min_height_mm": 9.0}, "components.cpu_fan.shell_min_height_mm=9.0 must be <= approach_clearance_mm=8"),
    ({"approach_clearance_mm": "UNBOUND"}, "components.cpu_fan.approach_clearance_mm"),
])
def test_static_shell_refuses_a_bad_shell_before_any_client(tmp_path, capsys, over, message):
    ref = _teach_sim(tmp_path, bound_cfg(tmp_path, name="full.json"))
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update({**SHELL, **over}))
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "2", "--output-root", str(tmp_path / "out"), "--shell", "--dry-run"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and message in capsys.readouterr().err


def test_static_shell_refuses_zero_positions_like_the_region_path(tmp_path, capsys):
    ref = _teach_sim(tmp_path, bound_cfg(tmp_path, name="full.json"))
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update(SHELL))
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "0", "--output-root", str(tmp_path / "out"), "--shell", "--dry-run"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and "--num-positions must be >= 1" in capsys.readouterr().err


@pytest.mark.parametrize("mutate,field", [
    (lambda c: c["components"]["cpu_fan"].update(gripper_raw="UNBOUND"), "components.cpu_fan.gripper_raw"),
    (lambda c: c["approach"].update(gripper_tolerance_counts="UNBOUND"), "approach.gripper_tolerance_counts"),
])
def test_static_run_with_a_v2_reference_refuses_an_unbound_gripper_before_any_client(tmp_path, capsys, mutate, field):
    ref = _teach_sim(tmp_path, bound_cfg(tmp_path, name="full.json"))
    cfg = bound_cfg(tmp_path, mutate=mutate)
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "2", "--output-root", str(tmp_path / "out"), "--dry-run"], world_builder=_boom, donor_loader=_boom)
    assert rc == 2 and field in capsys.readouterr().err


@needs_donor
def test_live_go_prompt_of_a_shell_run_names_the_outside_shell(tmp_path, donor):
    cfg = bound_cfg(tmp_path, mutate=lambda c: c["components"]["cpu_fan"].update(SHELL)); ref = _teach_sim(tmp_path, cfg)
    r = json.loads(ref.read_text()); r["mode"] = "live"; ref.write_text(json.dumps(r))
    op = ScriptedOperator()  # no typed GO: the run is declined after the prompt
    rc = B.main(["run", "--config", str(cfg), "--config-id", "config_001", "--component", "cpu_fan", "--reference", str(ref), "--num-positions", "1", "--output-root", str(tmp_path / "out"), "--run-id", "live", "--shell", "--live", "--confirm-hardware"], operator=op, world_builder=Harness())
    assert rc == 0 and manifest(tmp_path, "live")["summary"]["stop_reason"] == "operator_declined_start"
    assert len(op.prompts) == 1 and "outside shell" in op.prompts[0][0] and "inside the configured" not in op.prompts[0][0]


@needs_donor
def test_live_teach_sets_the_gripper_then_waits_for_one_typed_go_and_sim_never_waits(tmp_path, donor, capsys):
    cfg = bound_cfg(tmp_path)
    argv = lambda out, *mode: ["teach", "--config", str(cfg), "--config-id", "config_001", "--board-id", "boardA", "--component", "cpu_fan", "--out", str(tmp_path / out), *mode]
    h = Harness()

    class Op(ScriptedOperator):
        def confirm(self, prompt, expected):
            self.calls_at_prompt = [c[0] for c in h.worlds[0].robot.calls]
            return super().confirm(prompt, expected)

    op = Op(confirmations=["GO"])
    assert B.main(argv("G.json", "--live", "--confirm-hardware"), operator=op, world_builder=h) == 0
    assert len(op.prompts) == 1 and op.prompts[0][1] == "GO" and "set_gripper" in op.calls_at_prompt and (tmp_path / "G.json").exists()  # gripper first, then the wait
    declined = ScriptedOperator()
    assert B.main(argv("x.json", "--live", "--confirm-hardware"), operator=declined, world_builder=Harness()) == 2 and len(declined.prompts) == 1 and not (tmp_path / "x.json").exists()
    assert "not taught" in capsys.readouterr().err
    sim = ScriptedOperator()
    assert B.main(argv("s.json", "--sim"), operator=sim) == 0 and sim.prompts == []


def test_terminal_confirm_takes_enter_as_yes_and_anything_else_as_no():
    import io, os
    from frontier_disassembly.cell import TerminalOperator
    for typed, want in ((b"\n", True), (b"\r", True), (b"x\n", False), (b"GO\n", False), (b"", False)):
        r, w = os.pipe(); os.write(w, typed); os.close(w)
        assert TerminalOperator(fd=r, out=io.StringIO()).confirm("p", "GO") is want, typed
        os.close(r)


class _Stick:
    """Fake donor JoystickAgent: a steady +x push; already calibrated."""
    calibration_complete = True

    def __init__(self):
        self.closed = False

    def act(self, obs):
        return {"type": "velocity", "velocity": [0.02, 0.0, 0.0, 0.0, 0.0, 0.0], "acceleration": 0.5, "time": 0.1, "gripper_vel": 0.0}

    def close(self):
        self.closed = True


@needs_donor
def test_live_teach_drives_the_arm_with_the_donor_joystick_until_enter_then_speed_stops(tmp_path, donor):
    import time as _t
    cfg = bound_cfg(tmp_path)
    argv = lambda out: ["teach", "--config", str(cfg), "--config-id", "config_001", "--board-id", "boardA", "--component", "cpu_fan", "--out", str(tmp_path / out), "--live", "--confirm-hardware"]
    h = Harness(); sticks = []

    class Op(ScriptedOperator):
        def confirm(self, prompt, expected):
            _t.sleep(0.08)  # the joystick thread ticks while the operator is at the sticks
            self.calls_at_prompt = [c[0] for c in h.worlds[0].robot.calls]
            return super().confirm(prompt, expected)

    op = Op(confirmations=["GO"])
    assert B.main(argv("G.json"), operator=op, world_builder=h, joystick_factory=lambda: sticks.append(_Stick()) or sticks[-1]) == 0
    names = [c[0] for c in h.worlds[0].robot.calls]
    assert names.index("set_gripper") < names.index("command_cartesian_velocity") and "command_cartesian_velocity" in op.calls_at_prompt  # gripper first, then the stick drives
    assert names.index("speed_stop") > max(i for i, n in enumerate(names) if n == "command_cartesian_velocity") and sticks[-1].closed  # speed_stop after the last velocity command
    assert "set_freedrive_mode" not in names and (tmp_path / "G.json").exists()
    h2 = Harness()
    assert B.main(argv("x.json"), operator=ScriptedOperator(), world_builder=h2, joystick_factory=lambda: sticks.append(_Stick()) or sticks[-1]) == 2  # declined: the stick is still released
    assert "speed_stop" in [c[0] for c in h2.worlds[0].robot.calls] and sticks[-1].closed and not (tmp_path / "x.json").exists()


# ---------------------------------------------------------------------------
# teach-all: the whole placement in COMPONENT_ORDER
# ---------------------------------------------------------------------------


def _teach_all(cfg, out_dir, *mode, **kw):
    return B.main(["teach-all", "--config", str(cfg), "--config-id", "config_001", "--board-id", "boardA", "--out-dir", str(out_dir), *(mode or ("--sim",))], **kw)


def test_teach_all_sim_writes_the_references_in_order_skips_existing_and_binds_the_workspace(tmp_path, capsys, monkeypatch):
    assert B.COMPONENT_ORDER == ("cpu_fan", "ram", "connector", "graphic_card", "cpu")
    cfg = bound_cfg(tmp_path); d = tmp_path / "refs"; d.mkdir()
    _teach_sim(tmp_path, cfg, comp="ram", name="refs/ram_G.json"); ram_before = (d / "ram_G.json").read_text(); capsys.readouterr()
    written = []; real = B.write_json
    monkeypatch.setattr(B, "write_json", lambda p, doc: written.append(Path(p).name) or real(p, doc))
    assert _teach_all(cfg, d) == 0
    out = capsys.readouterr().out
    assert written == ["cpu_fan_G.json", "connector_G.json", "graphic_card_G.json", "cpu_G.json"] and (d / "ram_G.json").read_text() == ram_before
    assert "ram" in out and "skipped" in out
    for comp in B.COMPONENT_ORDER:
        ref = json.loads((d / f"{comp}_G.json").read_text())
        assert ref["component"] == comp and ref["board_id"] == "boardA" and ref["config_id"] == "config_001" and ref["schema_version"] == "experiment_b_reference.v2"
    cpu = json.loads((d / "cpu_G.json").read_text())["tcp_pose"]
    wb = json.loads(cfg.read_text())["workspace_bounds"]
    assert wb["low"][2] == pytest.approx(cpu[2] - 0.005) and wb["high"][2] == pytest.approx(cpu[2] + 0.5)


@needs_donor
def test_live_teach_all_uses_one_joystick_and_prompts_once_per_component_in_order(tmp_path, donor):
    cfg = bound_cfg(tmp_path); h = Harness(); sticks = []

    class Op(ScriptedOperator):
        def confirm(self, prompt, expected):
            self.calls_at_prompt.append([c[0] for c in h.worlds[0].robot.calls])
            return super().confirm(prompt, expected)

    op = Op(confirmations=["GO"] * 5); op.calls_at_prompt = []
    assert _teach_all(cfg, tmp_path / "refs", "--live", "--confirm-hardware", operator=op, world_builder=h, joystick_factory=lambda: sticks.append(_Stick()) or sticks[-1]) == 0
    assert len(h.worlds) == 1 and len(sticks) == 1 and sticks[0].closed
    assert [next(c for c in B.COMPONENT_ORDER if f"G for {c} (" in p) for p, _ in op.prompts] == list(B.COMPONENT_ORDER)
    assert [names.count("set_gripper") for names in op.calls_at_prompt] == [1, 2, 3, 4, 5]  # the component's gripper is set before its joystick phase
    calls = h.worlds[0].robot.calls
    comps = json.loads(cfg.read_text())["components"]
    assert [c[1]["pos"] for c in calls if c[0] == "set_gripper"] == [comps[c]["gripper_raw"] for c in B.COMPONENT_ORDER]
    events = [c[0] for c in calls if c[0] in ("set_gripper", "speed_stop")]
    assert [e for i, e in enumerate(events) if i == 0 or e != events[i - 1]] == ["set_gripper", "speed_stop"] * 5  # speed_stop after each joystick phase


# ---------------------------------------------------------------------------
# blended multi-leg moves (fewer stops, smoother paths)
# ---------------------------------------------------------------------------


def _legs_runtime(tmp_path, blend, keys=None):
    """A sim B runtime and a rise -> lateral -> descend step from the current TCP."""
    import time
    from frontier_disassembly.cell import CellConfig
    cfg = json.loads(bound_cfg(tmp_path, mutate=lambda c: c["motion"].update(blend_radius_m=blend)).read_text())
    world = B.build_sim_world(cfg)
    op = ScriptedOperator(keys_by_poll=keys)
    journal, rt = B.run_runtime(tmp_path / "run", CellConfig(raw=cfg), world, op, False, clock=time.time, sleep=time.sleep)
    p0 = np.asarray(world.robot.tcp, dtype=float)
    up = p0 + [0, 0, 0.05, 0, 0, 0]
    over = up + [0.03, 0, 0, 0, 0, 0]
    down = over - [0, 0, 0.05, 0, 0, 0]
    return world, op, journal, rt, [("rise", up), ("lateral", over), ("descend", down)]


def _events(journal, name):
    return [e for e in journal.events if e["event"] == name]


def test_blended_step_is_one_move_linear_path_with_blend_on_all_but_the_last_waypoint(tmp_path):
    from frontier_disassembly.capture import execute_linear_legs
    from frontier_disassembly.cell import MotionOwnership
    world, op, journal, rt, legs = _legs_runtime(tmp_path, 0.01)
    res = execute_linear_legs(rt, MotionOwnership(journal), legs, tag="t")
    assert res["ok"] and res["fault"] is None
    paths = [a for m, a in world.robot.calls if m == "move_linear_path"]
    assert len(paths) == 1 and world.robot.count("move_linear") == 0
    path = paths[0]["path"]
    assert [wp[:6] for wp in path] == [[float(v) for v in p] for _, p in legs]
    assert [wp[6:] for wp in path] == [[0.05, 0.1, 0.01], [0.05, 0.1, 0.01], [0.05, 0.1, 0.0]]  # speed, accel, blend
    assert paths[0]["asynchronous"] is False
    assert np.allclose(world.robot.tcp[:3], legs[-1][1][:3], atol=1e-6)
    ev = _events(journal, "route_path")
    assert len(ev) == 1 and ev[0]["legs"] == ["rise", "lateral", "descend"] and ev[0]["waypoints"] == path
    assert "elapsed_s" in ev[0] and ev[0]["settle"]["settled"] and _events(journal, "route_leg") == []
    assert op.polls == 1


@pytest.mark.parametrize("blend,n_legs", [(0.0, 3), (0.01, 1)])
def test_unblended_or_single_leg_step_keeps_one_move_linear_per_leg(tmp_path, blend, n_legs):
    from frontier_disassembly.capture import execute_linear_legs
    from frontier_disassembly.cell import MotionOwnership
    world, op, journal, rt, legs = _legs_runtime(tmp_path, blend)
    res = execute_linear_legs(rt, MotionOwnership(journal), legs[:n_legs], tag="t")
    assert res["ok"] and world.robot.count("move_linear_path") == 0 and world.robot.count("move_linear") == n_legs
    assert len(_events(journal, "route_leg")) == n_legs and _events(journal, "route_path") == [] and op.polls == n_legs


def test_s_typed_before_a_blended_path_is_read_after_the_whole_path(tmp_path):
    from frontier_disassembly.capture import execute_linear_legs
    from frontier_disassembly.cell import MotionOwnership
    world, op, journal, rt, legs = _legs_runtime(tmp_path, 0.01, keys={0: "s"})
    res = execute_linear_legs(rt, MotionOwnership(journal), legs, tag="t")
    assert res["operator_stop"] and not res["ok"] and not res["hard_abort"]
    assert world.robot.count("move_linear_path") == 1 and np.allclose(world.robot.tcp[:3], legs[-1][1][:3], atol=1e-6)  # not mid-path
    assert op.polls == 1


def test_blend_radius_is_clamped_to_the_shorter_adjacent_segment_and_zero_at_a_degenerate_one(tmp_path):
    # UR refuses a blend that is not smaller than half of either adjacent segment; B's legs can be millimetres long
    from frontier_disassembly.capture import execute_linear_legs
    from frontier_disassembly.cell import MotionOwnership
    world, op, journal, rt, _ = _legs_runtime(tmp_path, 0.01)
    p0 = np.asarray(world.robot.tcp, dtype=float)
    stay = p0.copy()                                   # degenerate first segment (already there)
    up = p0 + [0, 0, 0.05, 0, 0, 0]
    over = up + [0.03, 0, 0, 0, 0, 0]
    down = over - [0, 0, 0.008, 0, 0, 0]               # an 8 mm descent, like cpu_fan's clearance
    res = execute_linear_legs(rt, MotionOwnership(journal), [("stay", stay), ("rise", up), ("lateral", over), ("descend", down)], tag="t")
    assert res["ok"]
    blends = [wp[8] for wp in [a for m, a in world.robot.calls if m == "move_linear_path"][0]["path"]]
    assert blends[0] == 0.0 and blends[1] == pytest.approx(0.01) and blends[2] == pytest.approx(0.45 * 0.008) and blends[3] == 0.0
