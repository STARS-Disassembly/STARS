"""geometry.pose_after_joint_change against joints and TCP poses the robot itself reported (first and last frame of four excursions of
one collection, one placement; values rounded to a micrometre / microradian)."""
import math

import numpy as np
import pytest

from frontier_disassembly.geometry import fk_flange, pose6_to_matrix, pose_after_joint_change, rotation_geodesic_rad

RECORDED = [  # joints, TCP pose at them, later joints, TCP pose at those
    ([-1.257628, -1.745303, -2.105387, -0.863661, 1.564703, 3.454773], [0.017281, -0.489393, 0.01715, 3.141518, -9.3e-05, -0.007861],
     [-1.253184, -1.741685, -2.112977, -0.859761, 1.564719, 3.459203], [0.018664, -0.486882, 0.016227, 3.141569, -6.8e-05, -0.007875]),  # connector, above start
    ([-1.405066, -1.648848, -2.231448, -0.833355, 1.564472, 3.307423], [-0.062777, -0.439125, 0.013689, 3.141517, -4.9e-05, -0.008029],
     [-1.403803, -1.646464, -2.236291, -0.830905, 1.564559, 3.308693], [-0.062473, -0.437558, 0.013053, 3.141535, -5.8e-05, -0.007899]),  # cpu
    ([-1.740174, -1.889121, -1.663547, -1.165188, 1.568614, 4.54424], [-0.230938, -0.560125, 0.100595, -2.217567, 2.220239, 0.00559],
     [-1.74488, -1.866016, -1.6968, -1.155066, 1.568586, 4.539557], [-0.231658, -0.548213, 0.099919, -2.217555, 2.220222, 0.005623]),  # graphics card (tool turned a quarter)
    ([-1.310805, -1.556801, -2.262289, -0.895067, 1.564695, 3.401888], [-0.02714, -0.420206, 0.033138, 3.141574, -6.3e-05, -0.007904],
     [-1.302647, -1.535115, -2.286072, -0.892964, 1.564684, 3.410078], [-0.026289, -0.411026, 0.03227, 3.141521, -6.7e-05, -0.007936]),  # ram, ring start
]


@pytest.mark.parametrize("q0,tcp0,q1,tcp1", RECORDED)
def test_the_predicted_pose_is_the_pose_the_robot_reported(q0, tcp0, q1, tcp1):
    moved = np.linalg.norm(np.subtract(tcp1[:3], tcp0[:3])) * 1000
    assert moved > 1.5  # a real move
    for a, pa, b, pb in ((q0, tcp0, q1, tcp1), (q1, tcp1, q0, tcp0)):  # and back
        pred = pose_after_joint_change(pa, a, b)
        assert np.linalg.norm(np.subtract(pred[:3], pb[:3])) * 1000 < 0.3
        assert math.degrees(rotation_geodesic_rad(pose6_to_matrix(pred)[:3, :3], pose6_to_matrix(pb)[:3, :3])) < 0.05
    # the nominal model is not the measured TCP (no tool offset, no calibration): only its motion between two joint vectors is used
    assert np.linalg.norm(fk_flange(q0)[:3, 3] - np.asarray(tcp0[:3])) > 0.1


def test_no_joint_change_is_no_move_and_a_base_turn_turns_about_the_base_axis():
    q, tcp = RECORDED[0][0], RECORDED[0][1]
    assert pose_after_joint_change(tcp, q, q) == pytest.approx(tcp, abs=1e-12)
    turned = pose_after_joint_change(tcp, q, [q[0] + 0.01, *q[1:]])
    r = math.hypot(tcp[0], tcp[1])
    assert turned[2] == pytest.approx(tcp[2], abs=1e-12) and math.hypot(turned[0], turned[1]) == pytest.approx(r, abs=1e-12)
    assert math.hypot(turned[0] - tcp[0], turned[1] - tcp[1]) == pytest.approx(2 * r * math.sin(0.005), abs=1e-9)
