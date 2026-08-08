from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(filename):
    with open(CONFIG_DIR / filename, "r") as f:
        config = yaml.safe_load(f)

    return config