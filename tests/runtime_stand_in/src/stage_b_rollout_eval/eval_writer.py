import json
from pathlib import Path


class RolloutEvalWriter:
    def __init__(self, output_root, run_id):
        folder = run_id if run_id.startswith("run_") else "run_" + run_id
        self.run_dir, self.run_id = Path(output_root, folder), run_id
        self.run_dir.mkdir(exist_ok=True, parents=True)

    def model_dir(self, model_id):
        return self.run_dir / model_id

    def trial_dir(self, trial):
        number = format(trial.trial_index, "03d")
        return self.model_dir(trial.model_id).joinpath(trial.config_id, trial.component, "trial_" + number)

    def progress_path(self):
        return self.run_dir / "progress.json"

    def save_models_registry(self, models):
        (self.run_dir / "models.json").write_text(json.dumps([m.to_dict() for m in models]))
