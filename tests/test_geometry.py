"""Geometry unit tests: frames, FK, errors, regions, plan binding, waypoints."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from frontier_disassembly import geometry as G


def _ref_pose(z_axis_up: bool = True) -> list[float]:
    # Tool pointing down (tool +z = base -z): rotvec [0, pi, 0] flips z.
    return [0.30, -0.20, 0.10, 0.0, math.pi, 0.0]


def _axis_map() -> G.ComponentAxisMap:
    # long = tool +x, short = tool +y, approach_away = tool -z (tool z points into the board)
    return G.ComponentAxisMap(long="+x", short="+y", approach_away="-z")


def _region(shape: str = "strip", tau: float = 10.0) -> G.RegionSpec:
    return G.RegionSpec(shape=shape, tau_long_mm=tau, tau_short_mm=tau, tau_approach_mm=tau, tau_rot_rad=0.35)


def test_pose_roundtrips_and_quaternion_order():
    pose = [0.1, -0.2, 0.3, 0.2, -0.4, 1.1]
    T = G.pose6_to_matrix(pose)
    assert np.allclose(G.matrix_to_pose6(T), pose)
    eq = G.pose6_to_ee_pos_quat(pose)
    # scipy scalar-last order: last element is w
    assert np.isclose(eq[6], Rotation.from_rotvec(pose[3:]).as_quat()[3])
    assert np.allclose(G.ee_pos_quat_to_pose6(eq), pose)


def test_fk_flange_zero_pose_matches_ur5e_published_geometry():
    T = G.fk_flange([0.0] * 6)
    assert np.allclose(T[:3, 3], [-0.8172, -0.2329, 0.0628], atol=1e-4)


def test_fk_tcp_identity_transform_equals_flange():
    q = [0.1, -1.2, 1.0, -1.5, 1.6, 0.3]
    X = G.FixedTcpTransform("identity", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert np.allclose(G.fk_tcp_pose6(q, X), G.matrix_to_pose6(G.fk_flange(q)))
    with pytest.raises(G.GeometryError):
        G.FixedTcpTransform.from_dict({"transform_id": "UNBOUND", "translation_m": [0, 0, 0], "rotvec_rad": [0, 0, 0]})


def test_axis_map_rejects_duplicate_axes_and_bad_tokens():
    with pytest.raises(G.GeometryError):
        G.ComponentAxisMap(long="+x", short="-x", approach_away="+z")
    with pytest.raises(G.GeometryError):
        G.ComponentAxisMap(long="x", short="+y", approach_away="+z")
    with pytest.raises(G.GeometryError):
        G.ComponentAxisMap.from_dict({"long": "+x", "short": "UNBOUND", "approach_away": "+z"})


def test_pose_error_along_long_axis_and_correction_sign():
    ref = _ref_pose()
    am = _axis_map()
    Tr = G.pose6_to_matrix(ref)
    meas = Tr.copy()
    meas[:3, 3] += Tr[:3, :3] @ (am.axis("long") * 0.008)  # 8 mm along long axis
    err = G.pose_error(G.matrix_to_pose6(meas), ref, am, _region("strip"))
    assert np.isclose(err.translation_error_m, 0.008)
    assert np.allclose(err.error_component_mm, [8.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(err.normalized_error, 0.8)
    assert err.translation_bin in (1, 2)  # 0.8 up to float rounding sits on the (0.5,0.8]/(0.8,1.0] edge
    assert err.rotation_bin == 0
    assert err.inside_region is True
    assert err.scorer_schema == "position_floor_rotation_right_closed.v1"
    # correction, in the current tool frame, points back along -long by 8 mm
    assert np.allclose(err.correction_tool_m, -am.axis("long") * 0.008, atol=1e-9)


def test_floor_is_base_frame_z_test():
    ref = _ref_pose()
    am = _axis_map()
    low = list(ref)
    low[2] -= 0.008  # 8 mm below reference in base z
    err = G.pose_error(low, ref, am, _region("strip"))
    assert err.floor_ok is False
    assert err.inside_region is False
    # the floor term enters the position bin: 8 mm below a 5 mm margin -> ratio 1.6 -> (1.3, 2.0]
    assert np.isclose(err.position_eligibility, 1.6) and err.translation_bin == 4
    assert np.isclose(err.normalized_error, 0.8)  # shape-only value preserved
    ok = list(ref)
    ok[2] -= 0.004
    assert G.pose_error(ok, ref, am, _region("strip")).floor_ok is True


def test_shared_scorer_boundaries_are_right_closed_and_floor_inclusive():
    """Exact-arithmetic boundary cases: identity-rotation reference at the origin,
    axis map on base axes, so 10 mm is exactly 10.0 mm after projection."""
    ref = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    am = G.ComponentAxisMap(long="+x", short="+y", approach_away="+z")
    region = _region("strip")  # tau 10 mm, tau_rot 0.35, floor margin 5 mm

    on_edge = G.pose_error([0.01, 0.0, 0.0, 0.0, 0.0, 0.0], ref, am, region)
    assert on_edge.normalized_error == 1.0 and on_edge.position_eligibility == 1.0
    assert on_edge.inside_region is True and on_edge.translation_bin == 2  # (0.8, 1.0]
    just_out = G.pose_error([0.0100001, 0.0, 0.0, 0.0, 0.0, 0.0], ref, am, region)
    assert just_out.inside_region is False and just_out.translation_bin == 3
    at_floor = G.pose_error([0.0, 0.0, -0.005, 0.0, 0.0, 0.0], ref, am, region)
    assert at_floor.floor_ok is True and at_floor.inside_region is True and at_floor.position_eligibility == 1.0
    assert at_floor.normalized_error == 0.5  # shape-only term unaffected by the floor
    below_floor = G.pose_error([0.0, 0.0, -0.0050001, 0.0, 0.0, 0.0], ref, am, region)
    assert below_floor.floor_ok is False and below_floor.inside_region is False and below_floor.translation_bin == 3
    above = G.pose_error([0.0, 0.0, 0.005, 0.0, 0.0, 0.0], ref, am, region)
    assert above.floor_ok is True and above.position_eligibility == 0.5  # upward never counts as floor
    rot_in = G.pose_error([0.0, 0.0, 0.0, 0.0, 0.0, 0.35 - 1e-9], ref, am, region)
    assert rot_in.inside_region is True and rot_in.rotation_bin == 1
    rot_out = G.pose_error([0.0, 0.0, 0.0, 0.0, 0.0, 0.3501], ref, am, region)
    assert rot_out.inside_region is False and rot_out.rotation_bin == 2
    # exact rotation equality is inside in the pure shared scorer
    from frontier_disassembly import label_rules

    assert label_rules.inside(0.0, 0.35, 0.35, 0.0, 0.005) is True
    assert label_rules.inside(0.0, 0.35000001, 0.35, 0.0, 0.005) is False
    assert G.bin_index(0.8, G.DEFAULT_TRANSLATION_BIN_EDGES) == 1
    assert G.bin_index(1.0, G.DEFAULT_TRANSLATION_BIN_EDGES) == 2


def test_strip_vs_sphere_disagree_in_the_corner():
    ref = _ref_pose()
    am = _axis_map()
    Tr = G.pose6_to_matrix(ref)
    meas = Tr.copy()
    meas[:3, 3] += Tr[:3, :3] @ (am.axis("long") * 0.008 + am.axis("short") * 0.007)
    p = G.matrix_to_pose6(meas)
    strip = G.pose_error(p, ref, am, _region("strip"))
    sphere = G.pose_error(p, ref, am, _region("sphere"))
    ellipsoid = G.pose_error(p, ref, am, _region("ellipsoid"))
    assert np.isclose(strip.normalized_error, 0.8)
    assert np.isclose(sphere.normalized_error, math.hypot(8, 7) / 10)
    assert np.isclose(ellipsoid.normalized_error, sphere.normalized_error)
    assert strip.inside_region is True and sphere.inside_region is False


def test_rotation_error_and_bins():
    ref = _ref_pose()
    am = _axis_map()
    Tr = G.pose6_to_matrix(ref)
    rot = Tr.copy()
    rot[:3, :3] = Tr[:3, :3] @ G.rotation_about_axis(am.axis("approach_away"), math.radians(25))
    err = G.pose_error(G.matrix_to_pose6(rot), ref, am, _region("strip"))
    assert np.isclose(err.rotation_error_rad, math.radians(25), atol=1e-6)
    assert err.rotation_bin == 2  # 25deg/0.35rad = 1.247 -> (1.0, 1.5]
    assert err.inside_region is False
    assert G.bin_index(0.49, G.DEFAULT_TRANSLATION_BIN_EDGES) == 0
    assert G.bin_index(2.0, G.DEFAULT_TRANSLATION_BIN_EDGES) == 4  # right-closed edge
    assert G.bin_index(2.01, G.DEFAULT_TRANSLATION_BIN_EDGES) == 5


def _binding(component: str = "ram", scale: float = 10.0) -> G.ComponentBinding:
    return G.ComponentBinding(
        component=component,
        axis_map=_axis_map(),
        axis_1_component_axis="long",
        axis_2_component_axis="short",
        scale_mm={"long": scale, "short": scale, "approach_away": scale},
        allowed_mm={"long": (-25, 25), "short": (-25, 25), "approach_away": (0, 15)},
        rotation_axis="approach_away",
        rotation_deg_range=(-35, 35),
        clearance_m=0.03,
    )


def test_bind_static_target_scales_offsets_and_applies_rotation():
    ref = _ref_pose()
    row = G.PlannedOffset("ram_static_0001", "ram", "train_session", 0.8, -0.5, 0.5, 20.0)
    bt = G.bind_static_target(row, _binding(), ref)
    assert bt.ok, bt.violations
    assert bt.offsets_mm == {"long": 8.0, "short": -5.0, "approach_away": 5.0}
    err = G.pose_error(bt.target_pose6, ref, _axis_map(), _region("strip"))
    assert np.allclose(err.error_component_mm, [8.0, -5.0, 5.0], atol=1e-6)
    assert np.isclose(err.rotation_error_rad, math.radians(20), atol=1e-6)
    # approach_away is tool -z, the tool z points down, so moving away raises base z
    assert bt.target_pose6[2] > ref[2]


def test_bind_rejects_toward_contact_out_of_range_and_workspace():
    ref = _ref_pose()
    b = _binding()
    toward = G.bind_static_target(G.PlannedOffset("p", "ram", "s", 0.0, 0.0, -0.3, 0.0), b, ref)
    assert not toward.ok and any(v.startswith("approach_toward_contact") or v.startswith("offset_out_of_range") for v in toward.violations)
    far = G.bind_static_target(G.PlannedOffset("p", "ram", "s", 3.0, 0.0, 0.0, 0.0), b, ref)
    assert any(v.startswith("offset_out_of_range:long") for v in far.violations)
    spin = G.bind_static_target(G.PlannedOffset("p", "ram", "s", 0.0, 0.0, 0.0, 90.0), b, ref)
    assert any(v.startswith("rotation_out_of_range") for v in spin.violations)
    ws = G.WorkspaceBounds(low=(0.0, -0.1, 0.0), high=(0.2, 0.1, 0.5))
    out = G.bind_static_target(G.PlannedOffset("p", "ram", "s", 0.0, 0.0, 0.0, 0.0), b, ref, ws)
    assert "target_outside_workspace_bounds" in out.violations
    wrong = G.bind_static_target(G.PlannedOffset("p", "cpu", "s", 0.0, 0.0, 0.0, 0.0), b, ref)
    assert any(v.startswith("component_mismatch") for v in wrong.violations)


def test_binding_validation_rules():
    with pytest.raises(G.GeometryError):
        G.ComponentBinding("ram", _axis_map(), "long", "long", {"long": 10, "short": 10, "approach_away": 10}, {"long": (-1, 1), "short": (-1, 1), "approach_away": (0, 1)}, "approach_away", (-1, 1), 0.03)
    with pytest.raises(G.GeometryError):
        G.ComponentBinding("ram", _axis_map(), "long", "approach_away", {"long": 10, "short": 10, "approach_away": 10}, {"long": (-1, 1), "short": (-1, 1), "approach_away": (0, 1)}, "approach_away", (-1, 1), 0.03)
    with pytest.raises(G.GeometryError):
        G.ComponentBinding("ram", _axis_map(), "long", "short", {"long": 10, "short": 10, "approach_away": 10}, {"long": (-1, 1), "short": (-1, 1), "approach_away": (-5, 1)}, "approach_away", (-1, 1), 0.03)


@pytest.mark.parametrize("component", G.COMPONENTS)
def test_every_component_binds_with_its_own_binding(component):
    scale = 5.0 if component == "cpu" else 10.0
    row = G.PlannedOffset(f"{component}_static_0000", component, "train_session", 0.5, 0.5, 0.5, 10.0)
    bt = G.bind_static_target(row, _binding(component, scale), _ref_pose())
    assert bt.ok
    assert bt.offsets_mm["long"] == pytest.approx(0.5 * scale)


def test_waypoints_lift_first_then_lateral_then_descend():
    ref = _ref_pose()
    am = _axis_map()
    a = G.approach_away_vector_base(ref, am)
    assert np.allclose(a, [0, 0, 1], atol=1e-9)  # tool -z is base +z for this reference
    current = [0.25, -0.25, 0.12, 0.0, math.pi, 0.0]
    target = [0.31, -0.19, 0.105, 0.0, math.pi, 0.1]
    legs = G.waypoints_lift_lateral_descend(current, target, a, 0.03)
    names = [n for n, _ in legs]
    assert names == ["lift", "lateral", "descend"]
    lift, lateral, descend = (np.array(p) for _, p in legs)
    assert np.allclose(lift[:3], np.array(current[:3]) + [0, 0, 0.03]) and np.allclose(lift[3:], current[3:])
    assert np.allclose(lateral[:3], np.array(target[:3]) + [0, 0, 0.03]) and np.allclose(lateral[3:], target[3:])
    assert np.allclose(descend, target)


def test_settle_detection():
    still = [[0, 0, 0, 0, 0, 0]] * 4
    assert G.is_settled(still, 1e-3, 3)
    moving = [[0, 0, 0, 0, 0, 0], [0.01, 0, 0, 0, 0, 0], [0.02, 0, 0, 0, 0, 0], [0.03, 0, 0, 0, 0, 0]]
    assert not G.is_settled(moving, 1e-3, 3)
    assert not G.is_settled(still[:2], 1e-3, 3)
    assert G.joint_step_norms(moving) == pytest.approx([0.01, 0.01, 0.01])


def test_region_spec_rejects_bad_values():
    with pytest.raises(G.GeometryError):
        G.RegionSpec("cube", 10, 10, 10, 0.35)
    with pytest.raises(G.GeometryError):
        G.RegionSpec("strip", 0, 10, 10, 0.35)
    with pytest.raises(G.GeometryError):
        G.RegionSpec.from_dict({"shape": "strip", "tau_long_mm": "UNBOUND", "tau_short_mm": 10, "tau_approach_mm": 10, "tau_rot_rad": 0.35})
