import numpy as np

POST_TRIAL_LIFT_Z_M = 0.10
HOME_JOINT_TOL_RAD, HOME_GRIPPER_TOL = 0.02, 12
TELEOP_GRIPPER_SPEED = 80


class LiveCollector:
    def _full_stop(self):
        for name in ("speed_stop", "stop_linear", "stop_joints"):
            try:
                getattr(self.robot, name)()
            except Exception:
                pass

    def _release_servo_mode_for_handoff(self):
        self.robot.servo_stop()

    def _passive_policy_stop_settle(self):
        pass

    def _stop_after_model_rollout(self, stop_source):
        self._release_servo_mode_for_handoff()


def _move_home_with_event(obj):
    home = [float(x) for x in obj.home_joints]
    obs = obj.obs_client.get_observations()
    err = max(abs(float(a) - b) for a, b in zip(obs["joint_positions"][:6], home))
    grip = round(float(obs["gripper_position"][0]) * 255)
    if err <= HOME_JOINT_TOL_RAD and abs(grip - int(obj.home_gripper)) <= HOME_GRIPPER_TOL:
        return {"event_type": "already there"}
    pose = np.array(obj.robot.get_tcp_pose_raw(), dtype=float)
    pose[2] += POST_TRIAL_LIFT_Z_M
    obj.robot.move_linear(pose, asynchronous=False, speed=0.05, accel=0.1)
    obj.robot.move_joints(home, speed=0.5, accel=0.3)
    obj.robot.set_gripper(int(obj.home_gripper))
    return None
