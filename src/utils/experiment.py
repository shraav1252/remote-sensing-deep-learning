from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def create_experiment(config):

    model_name = config["model"]["name"]

    experiment_dir = EXPERIMENTS_DIR / model_name

    checkpoints_dir = experiment_dir / "checkpoints"
    outputs_dir = experiment_dir / "outputs"

    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    return {
        "root": experiment_dir,
        "checkpoints": checkpoints_dir,
        "outputs": outputs_dir,
    }