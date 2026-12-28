from dataclasses import asdict, dataclass


@dataclass
class ModelSpec:
    model_id: str
    checkpoint_path: str
    server_host: str
    server_port: int
    notes: str = ""
    model_type: str = ""
    unnorm_key: str = ""
    openpi_base: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EvalTrialSpec:
    component: str
    component_index: int
    trial_index: int
    global_index: int
    config_id: str
    model_id: str
    run_id: str

    @property
    def eval_trial_id(self):
        number = format(self.trial_index, "03d")
        return "__".join([self.run_id, self.model_id, self.config_id, self.component, number])


class EvalProgressTracker:
    def __init__(self, path):
        self.path = path
