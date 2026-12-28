"""Config-plan / config-run through the public capture CLI (sim transports only; no sockets).

Fixture widths and routes below are SYNTHETIC test values living only in tmp_path
files; the shipped example configs keep everything that was not given UNBOUND.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import capture as CAP
from frontier_disassembly import cell as C
from frontier_disassembly import geometry as G
from test_cell import FakeClock, bound_cell_raw

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_COLLECTION = REPO / "configs" / "collection.example.json"
REAL_PLAN = REPO / "tests" / "data" / "static_pose_candidates.csv"
HEADER = "component,plan_pose_id,planned_session,offset_axis_1_scaled,offset_axis_2_scaled,offset_approach_away_scaled,axis_1_mm_preview,axis_2_mm_preview,approach_away_mm_preview,rotation_about_named_profile_axis_deg,axis_binding,geometry_values,status\n"
CONFIG = "cfgA"

# (id, axis_1, axis_2, away, rotation_deg, expected endpoint status)
ROWS = [
    ("ram_x", 0.88, 0.0, 0.0, 0.0, "within_bound_envelope"),  # 4.4 mm along base X
    ("ram_up", 0.0, 0.0, 1.0, 0.0, "within_bound_envelope"),  # 5 mm along base +Z
    ("ram_hi", 5.0, 0.0, 5.0, 0.0, "within_bound_envelope"),  # 25 mm base X but 25 mm up (outside the 20 mm low zone)
    ("ram_low", 5.0, 0.0, 0.0, 0.0, "low_lateral_endpoint_interference_risk"),
    ("ram_rot", 0.5, 0.0, 0.0, 20.0, "target_binding_unbound"),  # rotation convention UNBOUND
]
EXECUTABLE = {"ram_x", "ram_up", "ram_hi"}


def write_plan(tmp_path: Path, rows=ROWS, name="plan.csv") -> Path:
    p = tmp_path / name
    p.write_text(HEADER + "".join(f"ram,{pid},train_session,{a1},{a2},{away},0,0,0,{rot},x,y,z\n" for pid, a1, a2, away, rot, _ in rows))
    return p


def rotated_joints(deg: float = 90.0) -> list[float]:
    q = list(bound_cell_raw()["home"]["joints_rad"])
    q[5] += math.radians(deg)  # wrist 3 about the (vertical) tool axis == rotation of G about base Z
    return q


def v2_cell_raw(bind_route: bool = True, config: str | None = CONFIG) -> dict:
    raw = bound_cell_raw()
    raw["source_config_id"] = config if config is not None else "UNBOUND"
    for comp in raw["components"].values():
        comp["base_region"].update({"tau_mm": {"x": 5.0, "y": 50.0, "z": 50.0}, "tau_rot_rad": 0.35, "direction_deadband_m": 0.0005})
    if bind_route:
        pc = raw["components"]["ram"]["path_constraints"]
        pc["escape_direction"] = {"frame": "base", "token": "+z"}
        pc["approach_direction"] = {"frame": "base", "token": "-z"}
        pc["transfer_clearance_m"] = 0.03
        pc["low_zone"]["height_mm"] = 20.0
        pc["low_zone"]["lateral_limits"][0]["free_halfwidth_mm"] = 15.0
        pc["low_zone"]["lateral_limits"][1]["free_halfwidth_mm"] = 30.0
    return raw


def v2_collection(tmp_path: Path, plan: Path, scale=5.0) -> Path:
    raw = json.loads(EXAMPLE_COLLECTION.read_text())
    raw["plan_csv"] = str(plan)
    for comp in raw["components"].values():
        comp["base_sampling"]["scale_mm"] = {"x": scale, "y": scale, "z": scale}
    p = tmp_path / "collection.json"
    p.write_text(json.dumps(raw))
    return p


class Env:
    def __init__(self, tmp_path: Path, *, rows=ROWS, bind_route=True, config=CONFIG, deg=90.0, mutate_cell=None):
        self.tmp = tmp_path
        self.clk = FakeClock()
        self.deg = deg
        self.cell_raw = v2_cell_raw(bind_route, config)
        if mutate_cell:
            mutate_cell(self.cell_raw)
        self.cell = tmp_path / "cell.json"
        self.cell.write_text(json.dumps(self.cell_raw))
        self.plan = write_plan(tmp_path, rows)
        self.collection = v2_collection(tmp_path, self.plan)
        self.overrides = {"joints_rad": rotated_joints(deg)}

    def teach(self, cell_path: Path | None = None) -> Path:
        # Reference taught with a fully bound legacy cell (teach-reference still requires the v1 bindings).
        raw = copy.deepcopy(self.cell_raw)
        raw["source_config_id"] = self.cell_raw["source_config_id"]
        tcell = self.tmp / "teach_cell.json"
        tcell.write_text(json.dumps(raw))
        out = self.tmp / "ref_ram.json"
        assert CAP.main(["teach-reference", "--cell", str(cell_path or tcell), "--component", "ram", "--reference-id", "G_ram_cfgA", "--out", str(out), "--sim"], operator=C.ScriptedOperator(), clock=self.clk, sleep=self.clk.sleep, sim_overrides=self.overrides) == 0
        self.ref = out
        return out

    def args(self, cmd: str, *extra: str, component="ram") -> list[str]:
        return [cmd, "--cell", str(self.cell), "--collection", str(self.collection), "--component", component, "--reference", str(self.ref), *extra]

    def plan_doc(self, out_name="rows.json") -> dict:
        out = self.tmp / out_name
        assert CAP.main(self.args("config-plan", "--out", str(out))) == 0
        return json.loads(out.read_text())

    def run(self, *extra: str, run_id="cfg_run", operator=None, overrides=None) -> int:
        return CAP.main(self.args("config-run", "--run-root", str(self.tmp / "runs"), "--run-id", run_id, "--sim", *extra), operator=operator or C.ScriptedOperator(), clock=self.clk, sleep=self.clk.sleep, sim_overrides=overrides or self.overrides)

    def records(self, run_id="cfg_run") -> list[dict]:
        p = self.tmp / "runs" / run_id / "records.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


# ---------------------------------------------------------------------------
# config-plan: statuses
# ---------------------------------------------------------------------------


def test_config_plan_classifies_rows_in_base_frame(tmp_path):
    env = Env(tmp_path)
    env.teach()
    doc = env.plan_doc()
    assert doc["frame"] == "robot_base" and doc["source_config_id"] == CONFIG
    status = {r["plan_pose_id"]: r["endpoint"]["status"] for r in doc["rows"]}
    assert status == {pid: st for pid, *_rest, st in ROWS}
    assert {r["plan_pose_id"] for r in doc["rows"] if r["executable"]} == EXECUTABLE
    by = {r["plan_pose_id"]: r for r in doc["rows"]}
    assert by["ram_x"]["offsets_base_mm"] == {"x": pytest.approx(4.4), "y": 0.0, "z": 0.0} and by["ram_x"]["offsets_frame"] == "robot_base"
    assert by["ram_rot"]["target_pose6"] is not None and not by["ram_rot"]["executable"]
    assert any(v.startswith("rotation_policy_unbound") for v in by["ram_rot"]["endpoint"]["violations"])
    assert doc["route"]["ready"] is True and doc["counts"]["executable"] == 3
    assert "not observed collisions" in doc["note"]
    # unassessed != unsafe: nothing in the plan is labelled "unsafe"
    assert "unsafe" not in json.dumps(doc["counts"])


def test_unbound_envelope_leaves_rows_unassessed_and_refuses_the_run(tmp_path, capsys):
    env = Env(tmp_path, bind_route=False)  # shipped path_constraints: base-frame facts only, numbers/routes UNBOUND
    env.teach()
    doc = env.plan_doc()
    assert doc["route"]["ready"] is False and doc["counts"]["executable"] == 0
    statuses = {r["plan_pose_id"]: r["endpoint"]["status"] for r in doc["rows"]}
    assert statuses["ram_x"] == statuses["ram_low"] == statuses["ram_hi"] == "endpoint_envelope_unassessed"
    assert statuses["ram_rot"] == "target_binding_unbound"
    assert any("escape_direction" in m for m in doc["route"]["missing"]) and any("transfer_clearance_m" in m for m in doc["route"]["missing"])
    rc = env.run(run_id="refused")
    assert rc == 2
    assert "automatic static motion refused" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "refused").exists()  # no run dir, no client was even built


def test_shipped_example_bindings_yield_no_executable_rows_for_any_component(tmp_path):
    """The live example binds only the given facts: with the real plan CSV nothing is executable."""
    for comp in ("cpu_fan", "ram", "graphic_card"):
        raw = bound_cell_raw()
        raw["source_config_id"] = "cfgLive"
        cell = tmp_path / f"cell_{comp}.json"
        cell.write_text(json.dumps(raw))
        col = json.loads(EXAMPLE_COLLECTION.read_text())
        col["plan_csv"] = str(REAL_PLAN)
        colp = tmp_path / f"col_{comp}.json"
        colp.write_text(json.dumps(col))
        clk = FakeClock()
        ref = tmp_path / f"ref_{comp}.json"
        assert CAP.main(["teach-reference", "--cell", str(cell), "--component", comp, "--reference-id", f"G_{comp}", "--out", str(ref), "--sim"], operator=C.ScriptedOperator(), clock=clk, sleep=clk.sleep) == 0
        out = tmp_path / f"rows_{comp}.json"
        assert CAP.main(["config-plan", "--cell", str(cell), "--collection", str(colp), "--component", comp, "--reference", str(ref), "--out", str(out)]) == 0
        doc = json.loads(out.read_text())
        assert doc["counts"]["candidates"] == 300 and doc["counts"]["executable"] == 0 and doc["route"]["ready"] is False
        # no real candidate row is rotation-free AND needs only the fan's bound x scale, so every row is unbound, none "unsafe"
        assert doc["counts"]["by_endpoint_status"] == {"target_binding_unbound": 300}
        assert CAP.main(["config-run", "--cell", str(cell), "--collection", str(colp), "--component", comp, "--reference", str(ref), "--run-root", str(tmp_path / "runs"), "--sim"], operator=C.ScriptedOperator(), clock=clk, sleep=clk.sleep) == 2


def test_only_low_lateral_rows_means_nothing_executes(tmp_path, capsys):
    env = Env(tmp_path, rows=[ROWS[3]])
    env.teach()
    assert env.run(run_id="lowlat") == 2
    assert "no executable rows" in capsys.readouterr().err
    assert env.records("lowlat") == []


def test_unsupported_geometry_is_refused_not_improvised(tmp_path, capsys):
    def tilt(raw):
        raw["components"]["ram"]["path_constraints"]["approach_direction"] = {"frame": "base", "token": "-x"}

    env = Env(tmp_path, mutate_cell=tilt)
    env.teach()
    assert env.run(run_id="tilted") == 2
    assert "not the reverse of escape_direction" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# config-run: records and the rotated-reference regression
# ---------------------------------------------------------------------------


def test_rotated_reference_base_x_request_is_measured_and_scored_as_base_x(tmp_path):
    env = Env(tmp_path, deg=90.0)
    ref_path = env.teach()
    ref = json.loads(ref_path.read_text())
    home_q = bound_cell_raw()["home"]["joints_rad"]
    X = C.load_cell_config(env.cell).tcp_transform()
    R_home = G.pose6_to_matrix(G.fk_tcp_pose6(home_q, X))[:3, :3]
    R_ref = G.pose6_to_matrix(ref["tcp_pose_fk"])[:3, :3]
    rv = G.matrix_to_rotvec(R_ref @ R_home.T)
    assert abs(rv[0]) < 5e-3 and abs(rv[1]) < 5e-3 and abs(abs(rv[2]) - math.pi / 2) < 5e-3  # G is rotated 90 deg about BASE Z

    assert env.run() == 0
    recs = {r["provenance"]["plan_pose_id"]: r for r in env.records()}
    assert set(recs) == EXECUTABLE
    fk_ref = np.array(ref["tcp_pose_fk"][:3])

    x = recs["ram_x"]
    assert x["provenance"]["requested_offsets_base_mm"] == {"x": pytest.approx(4.4), "y": 0.0, "z": 0.0}
    meas = np.array(x["tcp_pose"][:3])
    assert np.allclose(meas - fk_ref, [0.0044, 0.0, 0.0], atol=5e-5)  # the physical motion is along BASE X
    g = x["geometry"]
    assert g["frame"] == "robot_base"
    assert np.allclose(g["error_base_m"], [0.0044, 0.0, 0.0], atol=5e-5)
    assert g["axes"]["x"]["error_mm"] == pytest.approx(4.4, abs=0.05) and abs(g["axes"]["y"]["error_mm"]) < 0.05
    assert g["axes"]["x"]["normalized"] == pytest.approx(0.88, abs=0.01)  # scored against the base-X tolerance (5 mm)
    assert g["axes"]["y"]["normalized"] == pytest.approx(0.0, abs=0.01)  # NOT charged to the (wider) y tolerance
    assert g["readiness"]["d_shape"] == pytest.approx(0.88, abs=0.01) and g["readiness"]["translation_bin"] == 2
    # the goal-frame view of the same error is the ROTATED one and is only an informational, clearly named field
    goal = np.array(g["legacy_goal_frame"]["error_goal_m"])
    assert abs(goal[0]) < 1e-4 and abs(abs(goal[1]) - 0.0044) < 1e-4

    up = recs["ram_up"]
    assert np.allclose(up["geometry"]["error_base_m"], [0.0, 0.0, 0.005], atol=5e-5)  # upward == base +Z
    assert up["geometry"]["floor_ok"] is True and up["geometry"]["axes"]["z"]["error_mm"] == pytest.approx(5.0, abs=0.05)
    hi = recs["ram_hi"]
    assert np.allclose(hi["geometry"]["error_base_m"], [0.025, 0.0, 0.025], atol=5e-5)


def test_records_are_unassigned_and_carry_config_acquisition_reference_and_row_ids(tmp_path):
    env = Env(tmp_path)
    env.teach()
    assert env.run(run_id="acq1") == 0
    recs = env.records("acq1")
    assert len(recs) == 3
    manifest = json.loads((tmp_path / "runs" / "acq1" / "run_manifest.json").read_text())
    assert manifest["split"] == "unassigned" and manifest["source_config_id"] == CONFIG and manifest["summary"]["stop_reason"] == "plan_exhausted"
    assert manifest["base_sampling"]["scale_mm"] == {"x": 5.0, "y": 5.0, "z": 5.0} and manifest["base_region"]["tau_mm"]["x"] == 5.0
    ref_id = json.loads(env.ref.read_text())["reference_id"]
    for r in recs:
        assert r["schema_version"] == "judge_capture.v1" and r["split"] == "unassigned" and r["phase"] == "static_near_handoff"
        assert r["capture_session_id"] == "acq1" and r["parent_id"] == f"{CONFIG}:{ref_id}" and r["reference_id"] == ref_id
        p = r["provenance"]
        assert p["source_config_id"] == CONFIG and p["acquisition_run_id"] == "acq1" and p["plan_pose_id"] in EXECUTABLE
        assert p["planned_session"] is None and p["historical_planned_session"] == "train_session"
        assert p["requested_offsets_frame"] == "robot_base" and p["static_sampling_motion_is_not_bc"] is True
        assert p["endpoint_assessment"]["status"] == "within_bound_envelope" and p["label_pose_source"] == CAP.LABEL_POSE_SOURCE
        assert r["settled"] is True and r["tcp_pose_source"] == CAP.LABEL_POSE_SOURCE
        for k in ("wrist_native", "base_native"):
            assert (tmp_path / "runs" / "acq1" / r["images"][k]["path"]).exists()
    v = CAP.verify_run(tmp_path / "runs" / "acq1")
    assert v["images_checked"] == 6 and not v["sha_mismatch"]


def test_legacy_goal_frame_fields_appear_only_when_bound(tmp_path):
    env = Env(tmp_path)
    env.teach()

    def unbind(raw):
        for comp in raw["components"].values():
            comp["axis_map"] = {"long": "UNBOUND", "short": "UNBOUND", "approach_away": "UNBOUND"}
            comp["region"] = {k: "UNBOUND" for k in comp["region"]}
            comp["crop"] = {"center_px": "UNBOUND", "side_px": "UNBOUND"}

    assert env.run(run_id="bound_legacy") == 0
    g = env.records("bound_legacy")[0]["geometry"]["legacy_goal_frame"]
    assert g["component_axes"] == "bound" and len(g["error_component_mm"]) == 3

    # purpose-specific validation: no v1 axis_map / region / crop needed to capture (only shared contract, instance, gripper)
    raw2 = copy.deepcopy(env.cell_raw)
    unbind(raw2)
    env.cell.write_text(json.dumps(raw2))
    assert env.run(run_id="no_legacy") == 0
    recs = env.records("no_legacy")
    assert len(recs) == 3
    leg = recs[0]["geometry"]["legacy_goal_frame"]
    assert leg["component_axes"] == "unbound" and "error_component_mm" not in leg and "error_goal_m" in leg
    assert recs[0]["geometry"]["axes"]["x"]["normalized"] is not None  # base scoring is unaffected
    assert recs[0]["images"]["derived"]["wrist_crop"] is None  # crop unbound: native images still saved, no derived crop invented


def test_b_validation_refuses_what_b_really_needs(tmp_path, capsys):
    cases = {
        "source_config_id": lambda raw: raw.update(source_config_id="UNBOUND"),
        "target_instance_id": lambda raw: raw["components"]["ram"].update(target_instance_id="UNBOUND"),
        "gripper": lambda raw: raw["components"]["ram"].update(gripper={"capture_raw": "UNBOUND", "speed": 255}),
        "crop": lambda raw: raw["components"]["ram"].update(crop={"center_px": [640, 400], "side_px": 100}),
        "base_region": lambda raw: raw["components"]["ram"]["base_region"].update(tau_mm={"x": -1.0}),
        "tcp_transform": lambda raw: raw.update(tcp_transform={"path": "UNBOUND", "transform_id": "UNBOUND", "translation_m": "UNBOUND", "rotvec_rad": "UNBOUND"}),
    }
    for name, mutate in cases.items():
        d = tmp_path / name
        d.mkdir()
        env = Env(d)
        env.teach()
        raw = copy.deepcopy(env.cell_raw)
        mutate(raw)
        env.cell.write_text(json.dumps(raw))
        assert env.run(run_id="x") == 2, name
        err = capsys.readouterr().err
        assert "REFUSED" in err, name
        assert not (d / "runs" / "x").exists(), name


def test_reference_must_belong_to_this_config_target_and_transform(tmp_path, capsys):
    env = Env(tmp_path)
    ref = env.teach()
    doc = json.loads(ref.read_text())
    for key, value, needle in (("source_config_id", "cfgB", "needs its own G"), ("target_instance_id", "other_slot", "target_instance_id"), ("board_id", "other_board", "board")):
        bad = copy.deepcopy(doc)
        bad[key] = value
        p = tmp_path / f"bad_{key}.json"
        p.write_text(json.dumps(bad))
        env.ref = p
        assert env.run(run_id=f"bad_{key}") == 2
        assert needle in capsys.readouterr().err
    old = copy.deepcopy(doc)
    old.pop("source_config_id")  # a v1 reference carries no config: a config run must refuse it
    p = tmp_path / "bad_v1.json"
    p.write_text(json.dumps(old))
    env.ref = p
    assert env.run(run_id="bad_v1") == 2


def test_resume_is_exact_and_refuses_a_changed_binding(tmp_path):
    env = Env(tmp_path)
    env.teach()
    assert env.run("--max-poses", "1", run_id="res") == 0
    first = env.records("res")
    assert len(first) == 1
    run_dir = tmp_path / "runs" / "res"
    resume = env.args("config-run", "--run-root", str(tmp_path / "runs"), "--resume", str(run_dir), "--sim")
    assert CAP.main(resume, operator=C.ScriptedOperator(), clock=env.clk, sleep=env.clk.sleep, sim_overrides={"joints_rad": rotated_joints()}) == 0
    ids = [r["provenance"]["plan_pose_id"] for r in env.records("res")]
    assert len(ids) == 3 and set(ids) == EXECUTABLE
    assert (run_dir / "run_manifest.invocation_1.json").exists()  # earlier invocation receipt kept
    # a different sampling scale must not be mixed into the same run
    col = json.loads(env.collection.read_text())
    col["components"]["ram"]["base_sampling"]["scale_mm"] = {"x": 4.0, "y": 4.0, "z": 4.0}
    env.collection.write_text(json.dumps(col))
    assert CAP.main(resume, operator=C.ScriptedOperator(), clock=env.clk, sleep=env.clk.sleep, sim_overrides={"joints_rad": rotated_joints()}) == 2


def test_operator_stop_and_fault_paths_keep_records_and_exit_codes(tmp_path):
    env = Env(tmp_path)
    env.teach()
    rc = env.run(run_id="s_stop", operator=C.ScriptedOperator(keys_by_poll={4: "s"}))
    manifest = json.loads((tmp_path / "runs" / "s_stop" / "run_manifest.json").read_text())
    assert rc == 0 and manifest["summary"]["stop_reason"] == "operator_stop" and len(env.records("s_stop")) == 1
    rc = env.run(run_id="fault", overrides={"joints_rad": rotated_joints(), "fail_methods": {"move_linear": RuntimeError("ZMQ timeout")}})
    assert rc == 3 and env.records("fault") == []


def test_transfer_inside_low_zone_is_a_fault_not_a_move(tmp_path):
    # clearance 10 mm + target height 0 < 20 mm low zone: the lateral leg would skim the low zone
    def shallow(raw):
        raw["components"]["ram"]["path_constraints"]["transfer_clearance_m"] = 0.01

    env = Env(tmp_path, mutate_cell=shallow)
    env.teach()
    assert env.run(run_id="skim") == 3
    m = json.loads((tmp_path / "runs" / "skim" / "run_manifest.json").read_text())
    assert m["summary"]["fault"].startswith("transfer_lateral_leg_inside_low_zone")
    assert env.records("skim") == []


def test_live_requires_confirmation_before_any_client(tmp_path, capsys):
    env = Env(tmp_path)
    env.teach()
    called = []

    def builder(*a, **k):
        called.append(1)
        raise AssertionError("client builder must not run")

    rc = CAP.main(env.args("config-run", "--run-root", str(tmp_path / "runs"), "--live"), operator=C.ScriptedOperator(), clock=env.clk, sleep=env.clk.sleep, live_builder=builder)
    assert rc == 2 and called == []


