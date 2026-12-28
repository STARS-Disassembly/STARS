import dataclasses, json, math
from pathlib import Path
import numpy as np
import pytest
from frontier_disassembly import experiment_b as B
from frontier_disassembly import experiment_b_approach as A
from frontier_disassembly.geometry import matrix_to_pose6, pose6_to_matrix, rotation_geodesic_rad, WorkspaceBounds

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "experiment_b.example.json"

def test_example_config_is_v2_and_binds_every_operator_number():
    cfg = B.load_config(EXAMPLE)
    assert cfg["schema_version"] == "experiment_b.v2"
    rows = [("cpu_fan", 8, None, 150, 10.0), ("ram", 19, None, 166, 10.0), ("connector", 10, None, 144, 10.0), ("graphic_card", 20, None, 76, 10.0), ("cpu", 4, None, 227, 10.0)]
    for comp, clear, pre, grip, yaw in rows:
        p, problems = A.approach_params(cfg, comp)
        assert problems == [], (comp, problems)
        assert (p.clearance_mm, p.preinsert_mm, p.gripper_raw, p.yaw_deg) == (clear, pre, grip, yaw)
        assert p.start_box_xy_mm == 40.0 and p.start_z_mm == (clear, 40.0) and p.outer_box_xy_mm == 40.0 and p.outer_fraction == 0.0
        assert p.tilt_deg == 0.0 and p.rotation_min_lateral_mm == 15.0 and p.gripper_tolerance_counts == 12
        assert (p.hold_goal_s, p.hold_start_s, p.hold_preinsert_s) == (0.5, 0.2, 0.5) and p.excursions_per_cell == 150
        assert (p.keyframes_per_hold, p.keyframe_every_s, p.keyframe_format, p.wrist_native_10hz) == (3, 0.5, "png", False)
        assert p.approach_prompt
        c = cfg["components"][comp]
        assert c["shell_mm"] == 10.0 and c["shell_min_height_mm"] == c["approach_clearance_mm"]

def test_example_success_regions_are_the_operators_numbers_in_the_tool_frame():
    cfg = B.load_config(EXAMPLE)
    g = {c: B.component_geometry(cfg, c)[0] for c in B.COMPONENTS}
    assert g["cpu_fan"]["intervals_mm"] == {"x": (-5.0, 5.0), "y": (-8.0, 8.0), "z": (0.0, 0.0)}
    assert g["connector"]["intervals_mm"] == {"x": (-4.0, 4.0), "y": (-7.0, 7.0), "z": (0.0, 5.0)}
    assert g["graphic_card"]["intervals_mm"] == {"x": (-3.5, 6.0), "y": (-10.0, 10.0), "z": (0.0, 8.0)}
    assert g["cpu"]["intervals_mm"] == {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "z": (0.0, 3.0)}
    assert g["ram"] == {"kind": "strip", "long_axis": "y", "axis_frame": "tool", "half_length_mm": 30.0, "half_width_mm": 5.0, "z_mm": (0.0, 0.0)}
    assert [A.goal_z_ref_offset_mm(g[c]) for c in ("cpu_fan", "connector", "graphic_card", "cpu", "ram")] == [0.0, 5.0, 8.0, 3.0, 0.0]

@pytest.mark.parametrize("mutate,field,comp", [
    (lambda c: c["components"]["cpu"].__setitem__("approach_clearance_mm", "UNBOUND"), "components.cpu.approach_clearance_mm", "cpu"),
    (lambda c: c["components"]["cpu"].__setitem__("gripper_raw", 300), "components.cpu.gripper_raw", "cpu"),
    (lambda c: c["approach"]["start_box_mm"].__setitem__("xy", "UNBOUND"), "approach.start_box_mm.xy", "cpu"),
    (lambda c: c["components"]["ram"].__setitem__("preinsert_height_mm", 20), "preinsert_height_mm", "ram"),
    (lambda c: c["approach"].__setitem__("outer_fraction", 1.5), "approach.outer_fraction", "cpu"),
    (lambda c: c["keyframes"].__setitem__("format", "webp"), "keyframes.format", "cpu"),
    (lambda c: c["components"]["cpu"].__setitem__("gripper_raw", "UNBOUND"), "components.cpu.gripper_raw UNBOUND", "cpu"),
    (lambda c: c["components"]["ram"].__setitem__("preinsert_height_mm", "UNBOUND"), "components.ram.preinsert_height_mm UNBOUND", "ram"),
    (lambda c: c["approach"]["start_box_mm"].__setitem__("z", "UNBOUND"), "approach.start_box_mm.z UNBOUND", "cpu"),
    (lambda c: c["recording"].__setitem__("wrist_native_10hz", True), "recording.wrist_native_10hz", "cpu"),
])
def test_unbound_or_invalid_approach_values_are_reported_by_name(mutate, field, comp):
    cfg = json.loads(EXAMPLE.read_text()); mutate(cfg)
    p, problems = A.approach_params(cfg, comp)
    assert p is None and any(field in m for m in problems)

def test_v1_strip_key_on_a_v2_config_is_refused_as_unbound_tool_axis():
    cfg = json.loads(EXAMPLE.read_text())
    cfg["components"]["ram"]["strip"] = {"long_axis_base": "x", "half_length_mm": 30, "half_width_mm": 4, "z_mm": [0, 5]}
    geom, problems = B.component_geometry(cfg, "ram")
    assert geom is None and any("components.ram.strip.long_axis_tool UNBOUND" in m for m in problems)

def test_v1_config_and_v1_strip_key_still_load_for_static_mode(tmp_path):
    cfg = json.loads(EXAMPLE.read_text()); cfg["schema_version"] = "experiment_b.v1"; cfg.pop("approach"); cfg.pop("keyframes")
    cfg["components"]["ram"]["strip"] = {"long_axis_base": "x", "half_length_mm": 30, "half_width_mm": 4, "z_mm": [0, 5]}
    path = tmp_path / "v1.json"; path.write_text(json.dumps(cfg))
    assert B.load_config(path)["schema_version"] == "experiment_b.v1"
    assert B.component_geometry(B.load_config(path), "ram")[0]["axis_frame"] == "base"

G = [-0.10, -0.47, 0.087, 2.9755, -0.0029, 0.0127]   # a real expA_002 cpu_fan final pose

def _params(**over):
    cfg = B.load_config(EXAMPLE); p, pr = A.approach_params(cfg, over.pop("component", "cpu_fan")); assert pr == []
    return dataclasses.replace(p, **over)

def _yawed(G, deg):
    T = pose6_to_matrix(G); R = pose6_to_matrix([0, 0, 0, 0, 0, math.radians(deg)])[:3, :3]; T[:3, :3] = R @ T[:3, :3]; return list(matrix_to_pose6(T))

def test_offsets_follow_G_yaw():
    G90 = _yawed(G, 90.0)
    assert A.g_yaw_rad(G90) == pytest.approx(A.g_yaw_rad(G) + math.pi / 2)
    p = A.offset_pose(G90, {"x": 5.0, "y": 0.0, "z": 2.0})
    assert p[0] == pytest.approx(G90[0] + 0.005 * math.cos(A.g_yaw_rad(G90)), abs=1e-9) and p[1] == pytest.approx(G90[1] + 0.005 * math.sin(A.g_yaw_rad(G90)), abs=1e-9)
    assert p[2] == pytest.approx(G90[2] + 0.002) and p[3:] == pytest.approx(G90[3:])
    assert A.offset_pose(G90, {"x": 5.0, "y": 0.0, "z": 0.0}, axis_frame="base")[0] == pytest.approx(G90[0] + 0.005)
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu_fan")[0]
    assert B.target_pose(G90, {"x": 5.0, "y": 0.0, "z": 0.0}, geom) == pytest.approx(p[:2] + [G90[2]] + G90[3:])

def test_sampling_is_deterministic_inside_the_boxes_and_above_the_floor():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "graphic_card")[0]
    hemi = _params(component="graphic_card")  # shipped: starts uniform in the 40 mm hemisphere above the goal, no ring
    assert hemi.start_box_xy_mm == 40.0 and hemi.outer_fraction == 0.0 and hemi.start_z_mm == (20.0, 40.0)
    for e in A.sample_excursions(G, geom, hemi, 300, seed=3):
        s = e.start_offset_mm
        assert not e.start_in_outer and s["x"] ** 2 + s["y"] ** 2 + s["z"] ** 2 <= 40.0 ** 2 + 1e-9 and s["z"] >= hemi.clearance_mm and e.approach_height_mm == hemi.clearance_mm
    p = _params(component="graphic_card", outer_fraction=0.15, outer_box_xy_mm=80.0)  # the ring, when a config asks for it
    a = A.sample_excursions(G, geom, p, 400, seed=7); b = A.sample_excursions(G, geom, p, 400, seed=7)
    assert a == b and len(a) == 400 and [e.index for e in a] == list(range(400))
    outer = [e for e in a if e.start_in_outer]; assert 0.08 < len(outer) / 400 < 0.25
    for e in a:
        box = p.outer_box_xy_mm if e.start_in_outer else p.start_box_xy_mm
        assert abs(e.start_offset_mm["x"]) <= box and abs(e.start_offset_mm["y"]) <= box
        assert p.start_z_mm[0] <= e.start_offset_mm["z"] <= p.start_z_mm[1] and e.approach_height_mm == p.clearance_mm
        assert -6 <= e.goal_offset_mm["x"] <= 6 and -10 <= e.goal_offset_mm["y"] <= 10 and 0 <= e.goal_offset_mm["z"] <= 8
        s, g = e.start_offset_mm, e.goal_offset_mm  # the start is offset from its own goal (s = g + offset)
        assert e.goal_pose == pytest.approx(A.offset_pose(G, g)) and e.start_pose[:3] == pytest.approx(A.offset_pose(G, {"x": g["x"] + s["x"], "y": g["y"] + s["y"], "z": s["z"] + 8.0})[:3])
    assert any(abs(e.start_offset_mm["x"]) > 40 for e in outer)
    assert all(max(abs(e.start_offset_mm["x"]), abs(e.start_offset_mm["y"])) > 40 for e in outer)

def test_rotation_only_beyond_the_minimum_lateral_offset_and_within_amplitude():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu_fan")[0]; p = _params()
    plans = A.sample_excursions(G, geom, p, 300, seed=3)
    for e in plans:
        lat = math.hypot(e.start_offset_mm["x"], e.start_offset_mm["y"])
        if lat < p.rotation_min_lateral_mm:
            assert e.rotation is None and e.start_pose[3:] == pytest.approx(G[3:])
        else:
            assert e.rotation is not None and abs(e.rotation["yaw_deg"]) <= 30 and abs(e.rotation["tilt_deg"]) <= 5
            assert 0 < math.degrees(rotation_geodesic_rad(pose6_to_matrix(e.start_pose)[:3, :3], pose6_to_matrix(G)[:3, :3])) <= 35.1
    assert any(e.rotation for e in plans)

def test_zero_amplitudes_disable_rotation():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu")[0]; p = _params(component="cpu", yaw_deg=0.0, tilt_deg=0.0)
    assert all(e.rotation is None and e.start_pose[3:] == pytest.approx(G[3:]) for e in A.sample_excursions(G, geom, p, 50, seed=1))

def test_perturb_orientation_is_about_tool_axes():
    yawed = A.perturb_orientation(G, 90.0, 0.0, 0.0); assert yawed[:3] == G[:3]
    Rg, Ry = pose6_to_matrix(G)[:3, :3], pose6_to_matrix(yawed)[:3, :3]
    assert np.allclose(Ry[:, 2], Rg[:, 2], atol=1e-9) and np.allclose(Ry[:, 0], Rg[:, 1], atol=1e-9)
    assert math.degrees(rotation_geodesic_rad(Rg, pose6_to_matrix(A.perturb_orientation(G, 0.0, 5.0, 0.0))[:3, :3])) == pytest.approx(5.0, abs=1e-6)

def test_run_seed_changes_with_run_id():
    assert A.run_seed("config_001", "cpu_fan", "r1") != A.run_seed("config_001", "cpu_fan", "r2")

WS = WorkspaceBounds.from_dict({"low": [-1, -1, -0.5], "high": [1, 1, 1]})
def _plan(**over):
    cfg = B.load_config(EXAMPLE); comp = over.pop("component", "cpu_fan"); geom = B.component_geometry(cfg, comp)[0]; p = _params(component=comp)
    return dataclasses.replace(A.sample_excursions(G, geom, p, 1, seed=11)[0], **over), geom, p

def test_script_order_heights_and_orientations_for_a_preinsert_component():
    plan, geom, p = _plan(component="ram"); p = dataclasses.replace(p, preinsert_mm=15.0)  # the shipped config has no pre-insert; the machinery stays
    steps = A.excursion_script(G, plan, G, geom, p)
    assert [(s.kind, s.phase, s.role) for s in steps] == [("hold", A.PHASE_HOLD_GOAL, "pre"), ("move", A.PHASE_SETUP, None), ("hold", A.PHASE_HOLD_START, "start"),
        ("move", A.PHASE_APPROACH, None), ("hold", A.PHASE_HOLD_PREINSERT, "preinsert"), ("move", A.PHASE_APPROACH, None), ("hold", A.PHASE_HOLD_GOAL, "post")]
    setup, approach, insert = steps[1].legs, steps[3].legs, steps[5].legs
    assert [n for n, _ in setup] == ["setup_rise", "setup_lateral"] and steps[1].control_source == A.SOURCE_SETUP and steps[3].control_source == A.SOURCE_APPROACH
    rise, lateral = setup[0][1], setup[1][1]
    assert rise[:2] == pytest.approx(G[:2]) and rise[2] == pytest.approx(G[2] + plan.start_offset_mm["z"] / 1000) and rise[3:] == pytest.approx(G[3:])
    assert list(lateral) == pytest.approx(plan.start_pose)
    assert lateral[:2] == pytest.approx(A.offset_pose(G, {"x": plan.goal_offset_mm["x"] + plan.start_offset_mm["x"], "y": plan.goal_offset_mm["y"] + plan.start_offset_mm["y"], "z": 0.0})[:2])
    names = [n for n, _ in approach]
    assert names[-2:] == ["approach_lateral", "descend_to_preinsert"] and (names[0] == "approach_vertical") == (plan.approach_height_mm != plan.start_offset_mm["z"])
    lat = dict(approach)["approach_lateral"]; pre = dict(approach)["descend_to_preinsert"]
    assert lat[:2] == pytest.approx(plan.goal_pose[:2]) and lat[2] == pytest.approx(G[2] + plan.approach_height_mm / 1000) and lat[3:] == pytest.approx(G[3:])
    assert pre[:2] == pytest.approx(plan.goal_pose[:2]) and pre[2] == pytest.approx(plan.goal_pose[2] + 0.015)
    assert insert[0][0] == "insert" and list(insert[0][1]) == pytest.approx(plan.goal_pose)
    assert [s.seconds for s in steps if s.kind == "hold"] == [0.2, 0.2, 0.5, 0.5]  # pre, start (hold_start_s 0.2), pre-insert 0.5, post (hold_goal_s 0.5)
    assert A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p) == []

def test_lateral_height_uses_z_ref_above_the_highest_goal():
    plan, geom, p = _plan(component="graphic_card")
    steps = A.excursion_script(G, plan, G, geom, p)
    assert dict(steps[3].legs)["approach_lateral"][2] >= G[2] + 0.008 + 0.012 - 1e-12 and A.z_ref(G, geom) == pytest.approx(G[2] + 0.008)
    assert [n for n, _ in steps[3].legs][-1] == "approach_descend" and len(steps) == 5

def test_opening_rise_is_the_only_leg_allowed_below_clearance():
    plan, geom, p = _plan(component="cpu")
    steps = A.opening_script(G, plan, G, geom, p)
    assert steps[0].legs[0][0] == "opening_rise" and steps[0].legs[0][1][:2] == pytest.approx(G[:2])
    assert A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p) == []
    low = dataclasses.replace(plan, start_offset_mm={**plan.start_offset_mm, "z": 1.0})
    assert any("clearance" in m for m in A.admit_script(A.excursion_script(G, low, G, geom, p), workspace=WS, G_pose6=G, geom=geom, params=p))

def test_nothing_is_ever_below_G_and_the_workspace_is_checked():
    plan, geom, p = _plan(); steps = A.excursion_script(G, plan, G, geom, p)
    assert all(wp[2] >= G[2] - 1e-12 for s in steps for _, wp in s.legs)
    tiny = WorkspaceBounds.from_dict({"low": [G[0] - 0.001, -1, -0.5], "high": [G[0] + 0.001, 1, 1]})
    assert any("workspace" in m for m in A.admit_script(steps, workspace=tiny, G_pose6=G, geom=geom, params=p))

def test_admission_flags_below_G_wrong_preinsert_and_uneven_lateral_legs():
    plan, geom, p = _plan(component="ram"); p = dataclasses.replace(p, preinsert_mm=15.0); steps = A.excursion_script(G, plan, G, geom, p)
    def bump(i, leg, dz):
        s = steps[i]; moved = dataclasses.replace(s, legs=tuple((n, (*wp[:2], wp[2] + dz, *wp[3:]) if n == leg else wp) for n, wp in s.legs))
        return A.admit_script(steps[:i] + [moved] + steps[i + 1:], workspace=WS, G_pose6=G, geom=geom, params=p)
    assert len(m := bump(3, "descend_to_preinsert", 0.002)) == 1 and "preinsert" in m[0]
    assert len(m := bump(3, "approach_lateral", 0.002)) == 1 and "lateral" in m[0]
    assert any("below the region's bottom" in m for m in bump(5, "insert", -0.001))

def test_shell_offsets_are_outside_the_region_but_inside_the_shell():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu_fan")[0]
    pts = A.sample_shell_offsets_mm(geom, 10.0, (8.0, 8.0), 200, seed=2)
    assert len(pts) == 200 and all(not (-5 <= o["x"] <= 5 and -8 <= o["y"] <= 8) and -15 <= o["x"] <= 15 and -18 <= o["y"] <= 18 and o["z"] == 8.0 for o in pts)

def test_shell_starts_lie_in_the_ring_below_the_clearance():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu_fan")[0]; p = _params(); b = B.geometry_bounds_mm(geom)
    plans = A.sample_excursions(G, geom, p, 50, seed=4, shell=(6.0, (3.0, 8.0)))
    assert len(plans) == 50
    for e in plans:
        s = e.start_offset_mm
        assert e.start_in_shell and not e.start_in_outer and e.approach_height_mm == p.clearance_mm
        assert not (b["x"][0] <= s["x"] <= b["x"][1] and b["y"][0] <= s["y"] <= b["y"][1])
        assert b["x"][0] - 6 <= s["x"] <= b["x"][1] + 6 and b["y"][0] - 6 <= s["y"] <= b["y"][1] + 6 and 3 <= s["z"] <= 8
    near = [e for e in plans if math.hypot(e.start_offset_mm["x"] - e.goal_offset_mm["x"], e.start_offset_mm["y"] - e.goal_offset_mm["y"]) < p.rotation_min_lateral_mm]
    assert near and all(e.rotation is None for e in near)  # the rotation gate is measured from the goal, not from G

def test_shell_excursion_script_descends_to_the_start_and_needs_the_shell_floor():
    cfg = B.load_config(EXAMPLE); geom = B.component_geometry(cfg, "cpu_fan")[0]; p = _params()
    plan = A.sample_excursions(G, geom, p, 1, seed=11, shell=(6.0, (3.0, 8.0)))[0]
    steps = A.excursion_script(G, plan, G, geom, p)
    assert [n for n, _ in steps[1].legs] == ["setup_rise", "setup_lateral", "setup_descend"] and steps[3].legs[0][0] == "approach_vertical"
    assert list(steps[1].legs[2][1]) == pytest.approx(plan.start_pose)
    assert A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p, shell_floor_m=G[2] + 0.003) == []
    assert any(m.startswith("setup_descend") and "clearance" in m for m in A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p))
    plain, _, _ = _plan()
    assert "setup_descend" not in [n for s in A.excursion_script(G, plain, G, geom, p) for n, _ in s.legs]

def test_auto_remove_params_use_the_60_mm_hemisphere_and_300_excursions_manual_unchanged():
    cfg = B.load_config(EXAMPLE)
    assert cfg["approach"]["auto_remove"] == {"start_radius_mm": 60.0, "excursions_per_cell": 300}
    for comp in B.COMPONENTS:
        manual, pr = A.approach_params(cfg, comp); assert pr == []
        auto, pr = A.approach_params(cfg, comp, auto=True); assert pr == []
        clear = cfg["components"][comp]["approach_clearance_mm"]
        assert (manual.start_box_xy_mm, manual.start_z_mm, manual.excursions_per_cell) == (40.0, (clear, 40.0), 150)
        assert (auto.start_box_xy_mm, auto.start_z_mm, auto.excursions_per_cell) == (60.0, (clear, 60.0), 300)
        assert dataclasses.replace(auto, start_box_xy_mm=40.0, start_z_mm=(clear, 40.0), excursions_per_cell=150) == manual  # nothing else changes
        shell, pr = A.approach_params(cfg, comp, shell=True, auto=True); assert pr == [] and shell.shell_excursions_per_cell == 20
    live = B.load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment_b.json")
    assert live["approach"]["auto_remove"] == cfg["approach"]["auto_remove"] and live["removal"] == cfg["removal"] == {"graphic_card_direct_csv": "configs/skills/graphic_card_direct.csv", "move_speed": 0.15}


# ---- starts straight above the goal, the floor at the region's bottom, RAM as a taught box ----

def _taught(comp="connector"):
    """The example config with a region as the frontier session teaches it (asymmetric, reaching below G) and the above values."""
    cfg = json.loads(EXAMPLE.read_text())
    cfg["components"][comp]["intervals_mm"] = {"x": [-0.6, 1.6], "y": [-2.6, 5.4], "z": [-4.3, 1.3]}
    cfg["approach"]["above_mm"] = [1.0, 20.0]; cfg["approach"]["budget"]["above_excursions_per_cell"] = 50
    return cfg

def test_above_values_are_read_only_for_above_runs_and_need_no_preinsert_height():
    cfg = _taught()
    p, pr = A.approach_params(cfg, "connector"); assert pr == [] and p.above_mm is None and p.above_excursions_per_cell is None
    p, pr = A.approach_params(cfg, "connector", above=True); assert pr == [] and p.above_mm == (1.0, 20.0) and p.above_excursions_per_cell == 50
    old = A.approach_params(json.loads(EXAMPLE.read_text()), "connector", above=True)[1]  # a config written before the above run
    assert any("approach.above_mm" in m for m in old) and any("approach.budget.above_excursions_per_cell" in m for m in old)
    for bad in ([0.0, 20.0], [5.0, 2.0], "UNBOUND", [1.0]):
        c = _taught(); c["approach"]["above_mm"] = bad
        assert any("approach.above_mm" in m for m in A.approach_params(c, "connector", above=True)[1]), bad
    c = _taught(); c["components"]["connector"]["preinsert_height_mm"] = 5
    assert any("preinsert_height_mm must be null" in m for m in A.approach_params(c, "connector", above=True)[1]) and A.approach_params(c, "connector")[1] == []

def test_above_starts_sit_straight_above_their_goal_over_the_regions_top_unrotated():
    cfg = _taught(); geom = B.component_geometry(cfg, "connector")[0]; p, _ = A.approach_params(cfg, "connector", above=True)
    plans = A.sample_excursions(G, geom, p, 200, seed=5, above=p.above_mm)
    assert plans == A.sample_excursions(G, geom, p, 200, seed=5, above=p.above_mm)
    top = G[2] + 0.0013
    for e in plans:
        assert e.start_above and not e.start_in_shell and not e.start_in_outer and e.rotation is None
        assert e.start_offset_mm["x"] == 0.0 == e.start_offset_mm["y"] and 1.0 <= e.start_offset_mm["z"] <= 20.0
        assert e.start_pose[:2] == pytest.approx(e.goal_pose[:2], abs=1e-12) and e.start_pose[3:] == pytest.approx(G[3:])
        assert e.start_pose[2] == pytest.approx(top + e.start_offset_mm["z"] / 1000) and e.start_pose[2] > e.goal_pose[2]
        assert e.approach_height_mm == max(p.clearance_mm, e.start_offset_mm["z"])
        assert -4.3 <= e.goal_offset_mm["z"] <= 1.3 and -0.6 <= e.goal_offset_mm["x"] <= 1.6 and -2.6 <= e.goal_offset_mm["y"] <= 5.4
    assert any(e.goal_offset_mm["z"] < 0 for e in plans)  # goals below G, inside the taught region
    assert any(e.start_offset_mm["z"] < p.clearance_mm for e in plans) and any(e.start_offset_mm["z"] > p.clearance_mm for e in plans)
    assert not any(e.start_above for e in A.sample_excursions(G, geom, p, 20, seed=5)) and not any(e.start_above for e in A.sample_excursions(G, geom, p, 20, seed=5, shell=(6.0, (3.0, 8.0))))
    gate0 = dataclasses.replace(p, rotation_min_lateral_mm=0.0)  # with the gate open every other start is rotated; an above start is not
    assert all(e.rotation is not None for e in A.sample_excursions(G, geom, gate0, 20, seed=5)) and all(e.rotation is None for e in A.sample_excursions(G, geom, gate0, 20, seed=5, above=p.above_mm))

def test_above_excursion_travels_at_height_comes_down_over_the_goal_and_approaches_in_one_vertical_leg():
    cfg = _taught(); geom = B.component_geometry(cfg, "connector")[0]; p, _ = A.approach_params(cfg, "connector", above=True)
    plans = A.sample_excursions(G, geom, p, 200, seed=5, above=p.above_mm)
    low = next(e for e in plans if e.start_offset_mm["z"] < p.clearance_mm); high = next(e for e in plans if e.start_offset_mm["z"] > p.clearance_mm)
    g_a = A.offset_pose(G, {"x": 1.0, "y": -2.0, "z": -3.0})  # the goal the arm is on: another point of the region
    floor = A.z_ref(G, geom) + 0.001
    for plan, names in ((low, ["setup_rise", "setup_lateral", "setup_descend"]), (high, ["setup_rise", "setup_lateral"])):
        steps = A.excursion_script(g_a, plan, G, geom, p)
        assert [(s.kind, s.phase, s.role) for s in steps] == [("hold", A.PHASE_HOLD_GOAL, "pre"), ("move", A.PHASE_SETUP, None), ("hold", A.PHASE_HOLD_START, "start"),
                                                              ("move", A.PHASE_APPROACH, None), ("hold", A.PHASE_HOLD_GOAL, "post")]
        setup, h = steps[1].legs, A.z_ref(G, geom) + plan.approach_height_mm / 1000
        assert [n for n, _ in setup] == names and h >= A.z_ref(G, geom) + p.clearance_mm / 1000 - 1e-12
        assert setup[0][1][:2] == pytest.approx(g_a[:2]) and setup[0][1][2] == pytest.approx(h)
        assert setup[1][1][:2] == pytest.approx(plan.start_pose[:2]) and setup[1][1][2] == pytest.approx(h) and list(setup[-1][1]) == pytest.approx(plan.start_pose)
        assert [n for n, _ in steps[3].legs] == ["approach_descend"] and list(steps[3].legs[0][1]) == pytest.approx(plan.goal_pose)
        assert A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p, shell_floor_m=floor) == []
    steps = A.excursion_script(g_a, low, G, geom, p)
    assert any(m.startswith("setup_descend") and "clearance" in m for m in A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p))  # only with the floor of an above run
    assert any(m.startswith("setup_descend") for m in A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p, shell_floor_m=low.start_pose[2] + 0.001))

def test_the_floor_is_the_regions_bottom_and_a_descent_must_be_vertical():
    cfg = _taught(); geom = B.component_geometry(cfg, "connector")[0]; p, _ = A.approach_params(cfg, "connector")
    deep = next(e for e in A.sample_excursions(G, geom, p, 100, seed=9) if e.goal_offset_mm["z"] < -2.0)  # a goal below G, inside the taught region
    steps = A.excursion_script(G, deep, G, geom, p)
    assert steps[3].legs[-1][0] == "approach_descend" and steps[3].legs[-1][1][2] < G[2] - 0.002
    assert A.admit_script(steps, workspace=WS, G_pose6=G, geom=geom, params=p) == []
    def moved(dx=0.0, dz=0.0):
        s = steps[3]; legs = tuple((n, (wp[0] + dx, wp[1], wp[2] + dz, *wp[3:]) if n == "approach_descend" else wp) for n, wp in s.legs)
        return A.admit_script(steps[:3] + [dataclasses.replace(s, legs=legs)] + steps[4:], workspace=WS, G_pose6=G, geom=geom, params=p)
    under = moved(dz=-(deep.goal_offset_mm["z"] + 4.3) / 1000 - 0.0005)  # half a millimetre under the region's bottom
    assert len(under) == 1 and "below the region's bottom" in under[0]
    slanted = moved(dx=0.001)
    assert len(slanted) == 1 and "not vertical" in slanted[0]
    pa, _ = A.approach_params(cfg, "connector", above=True)  # the setup's descent to a low start must be vertical too
    low = next(e for e in A.sample_excursions(G, geom, pa, 200, seed=5, above=pa.above_mm) if e.start_offset_mm["z"] < pa.clearance_mm)
    st = A.excursion_script(G, low, G, geom, pa); s1 = st[1]
    legs = tuple((n, (wp[0] + 0.02, *wp[1:]) if n == "setup_lateral" else wp) for n, wp in s1.legs)  # the travel ends 20 mm beside the start
    msgs = A.admit_script([st[0], dataclasses.replace(s1, legs=legs), *st[2:]], workspace=WS, G_pose6=G, geom=geom, params=pa, shell_floor_m=A.z_ref(G, geom) + 0.001)
    assert len(msgs) == 1 and msgs[0].startswith("descent leg setup_descend is not vertical")

def test_ram_with_taught_intervals_is_a_box_and_the_strip_stays_for_a_config_without_them():
    cfg = json.loads(EXAMPLE.read_text())
    assert B.component_geometry(cfg, "ram")[0]["kind"] == "strip"
    ram = cfg["components"]["ram"]; ram.pop("strip"); ram["intervals_mm"] = {"x": [-1.2, 2.0], "y": [-31.3, 24.2], "z": [-5.7, 6.0]}
    geom, pr = B.component_geometry(cfg, "ram")
    assert pr == [] and geom == {"kind": "box", "axis_frame": "tool", "intervals_mm": {"x": (-1.2, 2.0), "y": (-31.3, 24.2), "z": (-5.7, 6.0)}} and A.goal_z_ref_offset_mm(geom) == 6.0
    ram["intervals_mm"]["x"] = [0.5, 2.0]
    assert any("does not contain the taught reference" in m for m in B.component_geometry(cfg, "ram")[1])
    both = json.loads(EXAMPLE.read_text()); both["components"]["ram"]["intervals_mm"] = {"x": [-6, 6], "y": [-6, 6], "z": [-1, 1]}  # a strip that is there decides
    assert B.component_geometry(both, "ram")[0]["kind"] == "strip"
