from dataclasses import asdict, dataclass


@dataclass
class RolloutEvalConfig:
    server_host: str
    model_type: str
    openpi_base: str
    unnorm_key: str
    fps: int
    max_steps: int
    open_loop_horizon: int
    image_size: int
    inference_obs_mode: str
    inference_obs_max_wait_ms: float
    gripper_cap_enabled: bool
    gripper_cap_value_norm: float
    gripper_cap_components: tuple
    disable_safety: bool
    binary_feedback: bool
    joint_execution_mode: str = "paper"

    def to_dict(self):
        d = asdict(self)
        d["gripper_cap_components"] = list(self.gripper_cap_components)
        return d
