"""Robot-BASE frame geometry: sampling, scoring and the rotated-reference regression.

The x/y/z are base-frame EEF translation axes. Test-only widths below are
synthetic fixtures and never appear in a live config.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from frontier_disassembly import geometry as G

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CELL = REPO / "configs" / "cell.example.json"
EXAMPLE_COLLECTION = REPO / "configs" / "collection.example.json"


def rotated_reference(deg_about_base_z: float = 90.0, position=(0.1, -0.5, 0.3)) -> list[float]:
    """Pose6 of a G whose orientation is rotated about BASE Z (tool pointing down, 180 deg about x)."""
    R = G.rotation_about_axis([0, 0, 1], math.radians(deg_about_base_z)) @ G.rotation_about_axis([1, 0, 0], math.pi)
    return [float(v) for v in np.concatenate([position, G.matrix_to_rotvec(R)])]


def sampling(scale=None, allowed=None, rotation="UNBOUND"):
    scale = scale if scale is not None else {"x": 5.0, "y": 5.0, "z": 5.0}
    return G.BaseSampling.from_dict(
        "cpu_fan",
        {
            "frame": "robot_base",
            "csv_axis_map": {"offset_axis_1_scaled": "x", "offset_axis_2_scaled": "y", "offset_approach_away_scaled": "+z"},
            "scale_mm": {**{"x": "UNBOUND", "y": "UNBOUND", "z": "UNBOUND"}, **scale},
            "allowed_mm": allowed or {"x": "UNBOUND", "y": "UNBOUND", "z": "UNBOUND"},
            "rotation": {"policy": rotation},
        },
    )


def row(a1=0.0, a2=0.0, away=0.0, rot=0.0, pid="r0", comp="cpu_fan") -> G.PlannedOffset:
    return G.PlannedOffset(pid, comp, "train_session", a1, a2, away, rot)


def region(**tau):
    return G.BaseRegionSpec(tau_mm={"x": tau.get("x"), "y": tau.get("y"), "z": tau.get("z")}, tau_rot_rad=tau.get("rot"), floor_margin_m=tau.get("floor"))


# ---------------------------------------------------------------------------
# bind_base_target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deg", [0.0, 90.0, -90.0, 37.0])
def test_requested_base_x_offset_is_not_rotated_by_the_reference(deg):
    ref = rotated_reference(deg)
    t = G.bind_base_target(row(a1=1.0), sampling(), ref)
    assert t.ok and t.offsets_base_mm == {"x": 5.0, "y": 0.0, "z": 0.0}
    assert np.allclose(np.array(t.target_pose6[:3]) - np.array(ref[:3]), [0.005, 0.0, 0.0], atol=1e-12)
    assert t.target_pose6[3:] == ref[3:]  # G's orientation, exactly


def test_legacy_goal_frame_binding_does_rotate_the_offset_and_is_kept_distinct():
    """v1 semantics preserved: the same request through the goal-frame binding lands on base Y when G is rotated 90 deg."""
    ref = rotated_reference(90.0)
    amap = G.ComponentAxisMap("+x", "+y", "-z")
    binding = G.ComponentBinding("cpu_fan", amap, "long", "short", {"long": 5.0, "short": 5.0, "approach_away": 5.0}, {"long": (-50, 50), "short": (-50, 50), "approach_away": (0, 50)}, "approach_away", (-35.0, 35.0), 0.03)
    v1 = G.bind_static_target_goal_frame_v1(row(a1=1.0), binding, ref)
    assert v1.ok
    d = np.array(v1.target_pose6[:3]) - np.array(ref[:3])
    assert abs(d[0]) < 1e-9 and abs(abs(d[1]) - 0.005) < 1e-9  # rotated onto base Y
    assert G.pose_error_goal_frame_v1 is G.pose_error and G.bind_static_target_goal_frame_v1 is G.bind_static_target


def test_upward_intent_is_base_plus_z_even_for_rotated_g():
    ref = rotated_reference(90.0)
    t = G.bind_base_target(row(away=2.0), sampling(), ref)
    assert t.ok and t.offsets_base_mm["z"] == 10.0
    assert np.allclose(np.array(t.target_pose6[:3]) - np.array(ref[:3]), [0, 0, 0.010], atol=1e-12)


def test_negative_approach_away_means_below_g_and_is_refused():
    t = G.bind_base_target(row(away=-0.5), sampling(), rotated_reference())
    assert not t.ok and any(v.startswith("approach_toward_contact") for v in t.violations)


def test_unbound_scale_on_nonzero_axis_is_a_violation_but_zero_offsets_are_fine():
    s = sampling(scale={"x": 5.0})  # y, z UNBOUND (like every live component except the fan's x)
    ok = G.bind_base_target(row(a1=1.0), s, rotated_reference())
    assert ok.ok
    bad = G.bind_base_target(row(a1=1.0, a2=0.5), s, rotated_reference())
    assert not bad.ok and bad.only_unbound and bad.target_pose6 is None
    assert any(v.startswith("unbound_scale:y") for v in bad.violations) and bad.offsets_base_mm["y"] is None
    bad_z = G.bind_base_target(row(away=0.5), s, rotated_reference())
    assert bad_z.only_unbound and any(v.startswith("unbound_scale:z") for v in bad_z.violations)


def test_nonzero_planned_rotation_is_refused_never_improvised():
    t = G.bind_base_target(row(a1=1.0, rot=20.0), sampling(), rotated_reference())
    assert not t.ok and t.only_unbound and any(v.startswith("rotation_policy_unbound") for v in t.violations)
    assert t.target_pose6 is not None  # position is known; the row is still not executable
    assert G.bind_base_target(row(a1=1.0, rot=0.0), sampling(), rotated_reference()).ok
    other = G.bind_base_target(row(rot=5.0), sampling(rotation="about_base_axis"), rotated_reference())
    assert any(v.startswith("rotation_policy_unsupported") for v in other.violations)


def test_bound_allowed_corridor_and_workspace_are_checked_unbound_ones_are_not():
    s = sampling(allowed={"x": [-8.0, 8.0], "y": "UNBOUND", "z": "UNBOUND"})
    assert G.bind_base_target(row(a1=1.0), s, rotated_reference()).ok
    far = G.bind_base_target(row(a1=2.0), s, rotated_reference())
    assert any(v.startswith("offset_out_of_range:x") for v in far.violations)
    ws = G.WorkspaceBounds((0.0, -1.0, 0.0), (0.2, 0.0, 1.0))
    edge = G.bind_base_target(row(a1=-30.0), sampling(), rotated_reference(position=(0.01, -0.5, 0.3)), ws)
    assert "target_outside_workspace_bounds" in edge.violations


def test_sampling_contract_rejects_malformed_bindings():
    base = {"frame": "robot_base", "csv_axis_map": {"offset_axis_1_scaled": "x", "offset_axis_2_scaled": "y", "offset_approach_away_scaled": "+z"}, "scale_mm": {}, "allowed_mm": {}}
    with pytest.raises(G.GeometryError):
        G.BaseSampling.from_dict("cpu_fan", {**base, "frame": "goal"})
    with pytest.raises(G.GeometryError):
        G.BaseSampling.from_dict("cpu_fan", {**base, "csv_axis_map": {**base["csv_axis_map"], "offset_approach_away_scaled": "-z"}})
    with pytest.raises(G.GeometryError):
        G.BaseSampling.from_dict("cpu_fan", {**base, "csv_axis_map": {**base["csv_axis_map"], "offset_axis_2_scaled": "x"}})
    with pytest.raises(G.GeometryError):
        G.BaseSampling.from_dict("cpu_fan", {**base, "scale_mm": {"x": -1.0}})
    with pytest.raises(G.GeometryError):
        G.BaseSampling.from_dict("cpu_fan", None)


# ---------------------------------------------------------------------------
# base_frame_error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deg", [0.0, 90.0, -90.0])
def test_measured_base_x_error_stays_base_x_for_rotated_reference(deg):
    ref = rotated_reference(deg)
    meas = list(np.array(ref) + np.array([0.004, 0, 0, 0, 0, 0]))
    out = G.base_frame_error(meas, ref, region(x=5.0, y=50.0, z=50.0, floor=0.005, rot=0.35))
    assert out["frame"] == "robot_base"
    assert np.allclose(out["error_base_m"], [0.004, 0, 0], atol=1e-12)
    assert out["axes"]["x"]["normalized"] == pytest.approx(0.8)
    assert out["axes"]["y"]["normalized"] == pytest.approx(0.0)
    assert out["readiness"]["d_shape"] == pytest.approx(0.8)
    # the same vector in the goal frame is clearly named and DIFFERENT for rotated G (not used for scoring)
    goal = np.array(out["legacy_goal_frame"]["error_goal_m"])
    if abs(deg) == 90.0:
        assert abs(goal[0]) < 1e-9 and abs(abs(goal[1]) - 0.004) < 1e-9
    else:
        assert abs(abs(goal[0]) - 0.004) < 1e-9


def test_fan_plus_minus_5mm_on_base_x_is_inside_and_y_wider_does_not_matter_for_x():
    ref = rotated_reference(90.0)
    reg = region(x=5.0, y=15.0, z=15.0, floor=0.005, rot=0.35)  # synthetic widths: only x=5 is a given number
    at_edge = G.base_frame_error(list(np.array(ref) + [0.0049, 0, 0, 0, 0, 0]), ref, reg)  # just inside +-5 mm (float-exact 5.000 is not asserted)
    assert at_edge["axes"]["x"]["normalized"] == pytest.approx(0.98) and at_edge["readiness"]["inside_region"] is True
    assert at_edge["readiness"]["translation_bin"] == 2
    out = G.base_frame_error(list(np.array(ref) + [0.0, 0.005, 0, 0, 0, 0]), ref, reg)  # same 5 mm along base Y is well inside
    assert out["axes"]["y"]["normalized"] == pytest.approx(1 / 3) and out["readiness"]["inside_region"] is True
    past = G.base_frame_error(list(np.array(ref) + [0.0052, 0, 0, 0, 0, 0]), ref, reg)
    assert past["readiness"]["inside_region"] is False and past["readiness"]["translation_bin"] == 3


def test_unbound_axes_are_masked_and_overall_readiness_is_none():
    ref = rotated_reference(90.0)
    meas = list(np.array(ref) + [0.003, 0.004, 0.0, 0, 0, 0])
    out = G.base_frame_error(meas, ref, region(x=5.0, floor=0.005))  # live-like: only fan x bound
    assert out["axes"]["x"]["normalized"] == pytest.approx(0.6)
    assert out["axes"]["y"]["normalized"] is None and out["axes"]["z"]["normalized"] is None
    assert out["unbound_axes"] == ["y", "z"]
    r = out["readiness"]
    assert r["d_shape"] is None and r["position_eligibility"] is None and r["translation_bin"] is None and r["inside_region"] is None
    assert r["rotation_bin"] is None and r["rotation_normalized"] is None  # tau_rot unbound: masked, not defaulted
    assert any(m.startswith("d_shape") for m in out["masked"]) and any(m.startswith("rotation") for m in out["masked"])
    assert np.allclose(out["error_base_m"], [0.003, 0.004, 0.0])  # raw base error is always stored


def test_independent_base_z_floor_is_separate_from_axis_tolerances():
    ref = rotated_reference(90.0)
    reg = region(x=5.0, y=50.0, z=50.0, floor=0.005, rot=0.35)
    below = G.base_frame_error(list(np.array(ref) + [0, 0, -0.010, 0, 0, 0]), ref, reg)
    assert below["axes"]["z"]["normalized"] == pytest.approx(0.2)  # inside the (huge) z tau ...
    assert below["floor_ok"] is False and below["readiness"]["position_eligibility"] == pytest.approx(2.0)  # ... but the floor dominates
    assert below["readiness"]["inside_region"] is False
    up = G.base_frame_error(list(np.array(ref) + [0, 0, 0.010, 0, 0, 0]), ref, reg)
    assert up["floor_ok"] is True and up["error_base_m"][2] == pytest.approx(0.010)
    no_floor = G.base_frame_error(list(np.array(ref) + [0, 0, -0.010, 0, 0, 0]), ref, region(x=5.0, y=50.0, z=50.0))
    assert no_floor["floor_ok"] is None and no_floor["readiness"]["position_eligibility"] is None


def test_rotation_error_is_measured_and_scored_only_with_a_bound_tolerance():
    ref = rotated_reference(0.0)
    R = G.pose6_to_matrix(ref)[:3, :3] @ G.rotation_about_axis([0, 0, 1], math.radians(10))
    meas = list(ref[:3]) + list(G.matrix_to_rotvec(R))
    bound = G.base_frame_error(meas, ref, region(x=5.0, y=5.0, z=5.0, floor=0.005, rot=0.35))
    assert bound["rotation_error_rad"] == pytest.approx(math.radians(10))
    assert bound["readiness"]["rotation_normalized"] == pytest.approx(math.radians(10) / 0.35)
    unb = G.base_frame_error(meas, ref, region(x=5.0, y=5.0, z=5.0, floor=0.005))
    assert unb["rotation_error_rad"] == pytest.approx(math.radians(10)) and unb["readiness"]["rotation_bin"] is None


def test_base_region_parsing_distinguishes_unbound_from_malformed():
    r = G.BaseRegionSpec.from_dict({"frame": "robot_base", "shape": "box", "tau_mm": {"x": 5.0, "y": "UNBOUND", "z": "UNBOUND"}, "tau_rot_rad": "UNBOUND"})
    assert r.unbound_axes == ["y", "z"] and r.tau_rot_rad is None and r.floor_margin_m is None
    with pytest.raises(G.GeometryError):
        G.BaseRegionSpec.from_dict({"frame": "robot_base", "tau_mm": {"x": -5.0}})
    with pytest.raises(G.GeometryError):
        G.BaseRegionSpec.from_dict({"frame": "goal", "tau_mm": {}})
    with pytest.raises(G.GeometryError):
        G.BaseRegionSpec.from_dict({"frame": "robot_base", "shape": "strip"})


# ---------------------------------------------------------------------------
# shipped example configs encode exactly the given facts
# ---------------------------------------------------------------------------


def test_example_configs_bind_only_what_the_operator_gave():
    cell = json.loads(EXAMPLE_CELL.read_text())
    col = json.loads(EXAMPLE_COLLECTION.read_text())
    for comp in G.COMPONENTS:
        br = G.BaseRegionSpec.from_dict(cell["components"][comp]["base_region"])
        s = G.BaseSampling.from_dict(comp, col["components"][comp]["base_sampling"])
        if comp == "cpu_fan":
            assert br.tau_mm == {"x": 5.0, "y": None, "z": None} and s.scale_mm == {"x": 5.0, "y": None, "z": None}
        else:
            assert br.tau_mm == {"x": None, "y": None, "z": None} and s.scale_mm == {"x": None, "y": None, "z": None}
        assert br.tau_rot_rad is None and s.rotation_policy == "UNBOUND"
        assert s.csv_axes["offset_approach_away_scaled"] == ("z", 1)
        pc = cell["components"][comp]["path_constraints"]
        assert pc["low_zone"]["height_axis"] == {"frame": "base", "token": "+z", "source": pc["low_zone"]["height_axis"]["source"]}
        for key in ("approach_direction", "escape_direction"):
            assert G.resolve_direction(pc[key])[0] is None  # per-component routes are NOT supplied
        assert pc["low_zone"]["height_mm"] == "UNBOUND" and pc["transfer_clearance_m"] == "UNBOUND"
        assert all(l["free_halfwidth_mm"] == "UNBOUND" for l in pc["low_zone"]["lateral_limits"])
        assert pc["numeric_profile_enabled"] is False
        assert pc["operator_axis_words"]["x"] == {"frame": "base", "token": "+x"}
    assert cell["components"]["cpu_fan"]["path_constraints"]["operator_qualitative_anisotropy_base"] == {"wider_than_x": "y"}
    assert cell["components"]["graphic_card"]["path_constraints"]["operator_qualitative_anisotropy_base"] == {"wider": ["x", "z"], "tighter": ["y"]}
    # legacy v1 goal-frame bindings are untouched
    assert col["components"]["cpu_fan"]["plan_binding"]["axis_1_component_axis"] == "long"
    assert col["session_split_map"] == {"train_session": "train", "calibration_session": "calib", "source_holdout_session": "test"}


# ---------------------------------------------------------------------------
# endpoint envelope in base tokens
# ---------------------------------------------------------------------------


def _pc(bound=True):
    lim = lambda tok, hw: {"frame": "base", "token": tok, "free_halfwidth_mm": hw}
    return {
        "low_zone": {
            "height_axis": {"frame": "base", "token": "+z"},
            "height_mm": 20.0 if bound else "UNBOUND",
            "lateral_limits": [lim("+x", 15.0 if bound else "UNBOUND"), lim("+y", 30.0)],
        }
    }


def test_endpoint_envelope_unassessed_until_every_binding_exists():
    ref = rotated_reference(90.0)
    tgt = list(np.array(ref) + [0.025, 0, 0, 0, 0, 0])
    a = G.assess_static_endpoint(tgt, ref, _pc(bound=False))
    assert a["status"] == "endpoint_envelope_unassessed" and any("height_mm" in m for m in a["missing"]) and any("free_halfwidth_mm" in m for m in a["missing"])
    assert G.assess_static_endpoint(tgt, ref, {})["status"] == "endpoint_envelope_unassessed"


def test_low_and_laterally_outside_is_flagged_in_base_axes_regardless_of_g_rotation():
    ref = rotated_reference(90.0)
    low_out = G.assess_static_endpoint(list(np.array(ref) + [0.025, 0, 0.005, 0, 0, 0]), ref, _pc())
    assert low_out["status"] == "low_lateral_endpoint_interference_risk" and low_out["lateral_outside_free_halfwidth"] == ["base:+x"]
    # 25 mm along base Y is inside the (synthetic) 30 mm y half-width: the same G rotation does not move it onto x
    low_y = G.assess_static_endpoint(list(np.array(ref) + [0.0, 0.025, 0.005, 0, 0, 0]), ref, _pc())
    assert low_y["status"] == "within_bound_envelope"
    high_out = G.assess_static_endpoint(list(np.array(ref) + [0.025, 0, 0.025, 0, 0, 0]), ref, _pc())
    assert high_out["status"] == "within_bound_envelope" and high_out["below_low_zone"] is False
